"""Framework-neutral execution of sequential and parallel speculative drafts."""

from __future__ import annotations

from array import array
from collections.abc import Hashable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock, RLock
from typing import Generic, Protocol, TypeVar, cast, final, overload

import numpy as np
from numpy.typing import NDArray
from typing_extensions import override

import furiosa_opt_engine as engine
from furiosa_opt_engine.batch import Call, Row, chunks, operand

SequenceId = TypeVar("SequenceId", bound=Hashable)

__all__ = [
    "DraftRequest",
    "DraftJob",
    "DraftSession",
    "SequenceId",
    "TokenSource",
    "cache_blocks_for_memory",
    "cache_memory_budget",
    "draft_blocks_for_shared_budget",
    "validate_draft_decoder",
    "validate_draft_vocabulary",
    "validate_mask_token",
    "same_tokenizer_vocabulary",
]


class TokenSource(Protocol):
    """An indexable token sequence, stable during one proposal; may expose CPU storage lazily."""

    def __len__(self) -> int: ...

    def __getitem__(self, position: int, /) -> int: ...


@dataclass(frozen=True, slots=True)
class _TokenAppend:
    prefix: TokenSource
    prefix_length: int
    suffix: tuple[int, ...]

    def __len__(self) -> int:
        return self.prefix_length + len(self.suffix)

    def __getitem__(self, position: int, /) -> int:
        size = len(self)
        index = position + size if position < 0 else position
        if not 0 <= index < size:
            raise IndexError("token position out of range")
        prefix_size = self.prefix_length
        return self.prefix[index] if index < prefix_size else self.suffix[index - prefix_size]


@dataclass(frozen=True, slots=True)
class DraftRequest(Generic[SequenceId]):
    """Known tokens, reusable prefix, cache blocks and draft count for one sequence.

    Token histories and block-table prefixes for a sequence ID only grow within one history. The
    adapter invalidates a rewritten token history or retires the ID before replacing its blocks.
    Block tables are copied when this request is built; token sources must remain stable until the
    session snapshots them.
    """

    sequence: SequenceId
    tokens: TokenSource
    reusable: int
    blocks: Sequence[Sequence[int]]
    drafts: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(tuple(table) for table in self.blocks))
        if type(self.drafts) is not int or self.drafts < 0:
            raise ValueError("draft count must be a nonnegative integer")
        end = len(self.tokens)
        if end < 1:
            raise ValueError("a draft request must contain at least one known token")
        if type(self.reusable) is not int or not 0 <= self.reusable <= end:
            raise ValueError("reusable prefix length must lie within the known tokens")

    def with_accepted(self, tokens: Sequence[int]) -> DraftRequest[SequenceId]:
        """Append accepted tokens to a fully reusable known prefix without copying it."""
        prefix_length = len(self.tokens)
        if self.reusable != prefix_length - 1:
            raise ValueError("accepted target tokens require the full known prefix to be reusable")
        appended = _TokenAppend(self.tokens, prefix_length, tuple(int(token) for token in tokens))
        return DraftRequest(
            self.sequence,
            appended,
            len(appended) - 1,
            self.blocks,
            self.drafts,
        )


@dataclass(frozen=True, slots=True)
class _Plan(Generic[SequenceId]):
    request: DraftRequest[SequenceId]
    start: int
    count: int

    @property
    def end(self) -> int:
        return len(self.request.tokens)


@dataclass(frozen=True, slots=True)
class _Held:
    """A sequence prefix written into the blocks its framework still retains."""

    positions: int


@dataclass(frozen=True, slots=True)
class _CacheGroupLayout:
    layers: tuple[int, ...]
    window: int | None
    tokens_per_block: int
    page_bytes: int


@dataclass(frozen=True, slots=True)
class _CacheLayout:
    kv_cache_dtype: str
    groups: tuple[_CacheGroupLayout, ...]


@dataclass(frozen=True, slots=True)
class _OutputRow:
    output: engine.HbmTensor
    row: int


@dataclass(frozen=True, slots=True)
class _IntPrefix(Sequence[int]):
    """A fixed-length view into an append-only session-owned integer buffer."""

    values: array[int]
    end: int

    @override
    def __len__(self) -> int:
        return self.end

    @overload
    def __getitem__(self, position: int, /) -> int: ...

    @overload
    def __getitem__(self, position: slice, /) -> Sequence[int]: ...

    @override
    def __getitem__(self, position: int | slice, /) -> int | Sequence[int]:
        if isinstance(position, slice):
            return self.values[: self.end][position]
        index = position + self.end if position < 0 else position
        if not 0 <= index < self.end:
            raise IndexError("token position out of range")
        return self.values[index]


@dataclass(frozen=True, slots=True)
class _Prefetched(Generic[SequenceId]):
    job: DraftJob[SequenceId]
    index: int


@final
class DraftJob(Generic[SequenceId]):
    """One asynchronous proposal batch, which preserves request order when collected."""

    def __init__(
        self,
        session: DraftSession[SequenceId],
        future: Future[tuple[tuple[int, ...], ...]],
        requests: tuple[DraftRequest[SequenceId], ...],
        generations: tuple[object, ...],
    ) -> None:
        self._session = session
        self._future = future
        self._requests = requests
        self._sequences = tuple(request.sequence for request in requests)
        self._indices = {request.sequence: index for index, request in enumerate(requests)}
        self._generations = generations

    def done(self) -> bool:
        """Whether all draft forwards and host collection have completed."""
        return self._future.done()

    def wait(self) -> None:
        """Wait for forwards and host collection without consuming results.

        Worker errors propagate and leave the job pending; call `result` or the session's
        `synchronize` before retrying shared-cache work.
        """
        _ = self._future.result()

    def result(self) -> tuple[tuple[int, ...], ...]:
        """Collect one result per submitted request; retired requests keep an empty slot."""
        try:
            proposals = self._future.result()
        except BaseException as error:
            if self._future.done():
                self._session._discard(self, error)  # pyright: ignore[reportPrivateUsage]
            raise
        return self._session._collect(self, proposals)  # pyright: ignore[reportPrivateUsage]

    def matches(self, request: DraftRequest[SequenceId]) -> bool:
        """Whether lifecycle generation and append-only token/page-table tails still match."""
        index = self._indices.get(request.sequence)
        if index is None:
            return False
        submitted = self._requests[index]
        return (
            self._session._generation.get(request.sequence) is self._generations[index]
            and submitted.reusable == request.reusable
            and self._same_block_table_shape_and_tail(request)
            and submitted.drafts == request.drafts
            and self._same_length_and_final_token(request)
        )

    def _same_block_table_shape_and_tail(self, request: DraftRequest[SequenceId]) -> bool:
        """Check table group, length and final page under the append-only table contract."""
        index = self._indices.get(request.sequence)
        if index is None:
            return False
        submitted = self._requests[index]
        return len(submitted.blocks) == len(request.blocks) and all(
            len(previous) == len(current) and (not previous or previous[-1] == current[-1])
            for previous, current in zip(submitted.blocks, request.blocks, strict=True)
        )

    def _same_length_and_final_token(self, request: DraftRequest[SequenceId]) -> bool:
        """Check O(1) token identity under the append-only history contract."""
        index = self._indices.get(request.sequence)
        if index is None:
            return False
        submitted = self._requests[index]
        return len(submitted.tokens) == len(request.tokens) and int(submitted.tokens[-1]) == int(
            request.tokens[len(request.tokens) - 1]
        )


@final
class DraftSession(Generic[SequenceId]):
    """A draft decoder cache and the known-token prefix each sequence has written into it.

    Adapters translate framework requests into `DraftRequest`, then retire sequence IDs when
    their blocks are released or before replacing a page-table entry. They call `invalidate_tokens`
    before rewriting tokens while retaining the same blocks. Token and block-table prefixes for an
    ID must otherwise only grow. Async matching checks request generations, token length and final
    token, and block-table shape and final page in O(1). Token snapshots copy each prefix once and
    append new tokens. The session requires paged attention cache groups; it does not manage
    recurrent-state snapshots across speculative acceptance and rejection. With no mask, each
    proposed token feeds the next decoder call; with a mask, proposals follow known tokens and masks
    in the same calls. `propose_async` runs ready draft batches on one session worker, allowing
    adapters to continue independent target calls. It snapshots draft tokens and drains cache writes
    before lifecycle changes can release their blocks.
    """

    def __init__(
        self,
        model: engine.Decoder,
        device: engine.Device,
        blocks: int,
        vocabulary: int,
        mask: int | None = None,
    ) -> None:
        """Build a session for `model` and its token-upload `device`.

        `device` must be where `model` runs; `vocabulary` must describe its token IDs.
        """
        mask = validate_mask_token(mask, vocabulary)
        _require_token_output(model, "draft session")
        self._block_sizes: tuple[int, ...] = _paged_cache_blocks(model, "draft session")
        self._cache_layout: _CacheLayout = _cache_layout(model)
        self._cache_spec: engine.decoder.CacheSpec = model.cache
        self._blocks = blocks
        self._model: engine.Decoder | None = model
        self._device = device
        self._vocabulary = vocabulary
        self._mask = mask
        self._cache: engine.decoder.Cache | None = engine.decoder.Cache(model.cache, blocks)
        self._held: dict[SequenceId, _Held] = {}
        # `_gate` orders submissions and lifecycle changes; `_state` protects the cache and prefix
        # index while the draft worker executes.
        self._gate = RLock()
        self._state = Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._pending: dict[DraftJob[SequenceId], None] = {}
        # Identity tokens invalidate prefetched results when a request's cache history changes.
        self._generation: dict[SequenceId, object] = {}
        self._token_history: dict[SequenceId, array[int]] = {}
        self._block_history: dict[SequenceId, tuple[array[int], ...]] = {}
        self._prefetched: dict[SequenceId, _Prefetched[SequenceId]] = {}
        self._closed = False

    @property
    def weights_loaded(self) -> bool:
        """Whether this session currently retains its draft model."""
        with self._gate:
            return self._model is not None

    def release_weights(self) -> None:
        """Drop the draft model while retaining cache state for a weights-only sleep."""
        with self._gate:
            failures = self._drain_locked()
            self._invalidate_prefetched_locked()
            with self._state:
                self._model = None
        _raise_drain_failures(failures)

    def restore_weights(self, model: engine.Decoder) -> None:
        """Restore a compatible draft model after a weights-only sleep.

        The caller must preserve the original device and token vocabulary. If cache storage remains
        awake, the restored model must also preserve its cache layout.
        """
        _require_token_output(model, "draft session")
        block_sizes = _paged_cache_blocks(model, "draft session")
        if block_sizes != self._block_sizes:
            raise ValueError(
                f"draft cache block sizes changed from {self._block_sizes} to {block_sizes}"
            )
        with self._gate:
            _raise_drain_failures(self._drain_locked())
            self._require_open()
            with self._state:
                if self._cache is not None and _cache_layout(model) != self._cache_layout:
                    raise ValueError(
                        "draft cache layout changed while its KV storage remains awake"
                    )
                self._cache_layout = _cache_layout(model)
                self._cache_spec = model.cache
                self._model = model

    def release_cache(self) -> None:
        """Drop draft cache storage and its prefix index for a KV-cache sleep."""
        with self._gate:
            failures = self._drain_locked()
            self._invalidate_prefetched_locked()
            with self._state:
                self._cache = None
                self._held.clear()
            self._generation.clear()
            self._token_history.clear()
            self._block_history.clear()
        _raise_drain_failures(failures)

    def restore_cache(self) -> None:
        """Allocate empty draft cache storage after a KV-cache sleep."""
        with self._gate:
            _raise_drain_failures(self._drain_locked())
            with self._state:
                self._require_open()
                if self._cache is None:
                    self._cache = engine.decoder.Cache(self._cache_spec, self._blocks)

    def retire(self, sequence: SequenceId) -> None:
        """Forget a prefix before its request identity, tokens or block mapping are reused."""
        with self._gate:
            self._retire_locked(sequence)

    def invalidate_tokens(self, sequence: SequenceId) -> None:
        """Invalidate a rewritten token snapshot while keeping its block-backed draft prefix.

        The next request's reusable target prefix limits which cached draft rows can be retained.
        """
        with self._gate:
            failures = self._drain_locked()
            _ = self._generation.pop(sequence, None)
            _ = self._token_history.pop(sequence, None)
            _ = self._prefetched.pop(sequence, None)
        _raise_drain_failures(failures)

    def retain(self, sequences: Iterable[SequenceId]) -> None:
        """Keep prefixes only for sequence IDs the framework still owns."""
        active = set(sequences)
        with self._gate:
            failures = self._drain_locked()
            inactive = self._known_sequences_locked() - active
            for sequence in inactive:
                _ = self._generation.pop(sequence, None)
                _ = self._token_history.pop(sequence, None)
                _ = self._block_history.pop(sequence, None)
                _ = self._prefetched.pop(sequence, None)
            with self._state:
                self._held = {
                    sequence: held for sequence, held in self._held.items() if sequence in active
                }
        _raise_drain_failures(failures)

    def reset(self) -> None:
        """Forget all cached prefixes after the framework clears its cache pool."""
        with self._gate:
            failures = self._drain_locked()
            self._invalidate_prefetched_locked()
            with self._state:
                self._held.clear()
            self._token_history.clear()
            self._block_history.clear()
            self._generation.clear()
        _raise_drain_failures(failures)

    def close(self) -> None:
        """Drain in-flight writes and shut down this session's lazy draft worker."""
        with self._gate:
            failures = self._drain_locked()
            self._invalidate_prefetched_locked()
            self._closed = True
            executor = self._executor
            self._executor = None
            with self._state:
                self._cache = None
                self._held.clear()
            self._token_history.clear()
            self._block_history.clear()
            self._generation.clear()
        if executor is not None:
            executor.shutdown(wait=True)
        _raise_drain_failures(failures)

    def synchronize(self) -> None:
        """Wait for draft forwards already submitted by an overlap operation."""
        with self._gate:
            _raise_drain_failures(self._drain_locked())

    def propose(self, requests: Sequence[DraftRequest[SequenceId]]) -> tuple[tuple[int, ...], ...]:
        """Return each request's drafts in input order, bounded by cache and row capacity."""
        with self._gate:
            self._require_open()
            _require_unique_sequences(requests)
            requests = tuple(self._snapshot_block_request(request) for request in requests)
            if requests and not self._pending and not self._prefetched:
                return self._propose_serialized(requests)
            result: list[tuple[int, ...] | None] = [None] * len(requests)
            collected: dict[DraftJob[SequenceId], tuple[tuple[int, ...], ...]] = {}
            pending: list[tuple[int, DraftRequest[SequenceId]]] = []
            prefetched = tuple(self._prefetched.get(request.sequence) for request in requests)
            for index, request in enumerate(requests):
                entry = prefetched[index]
                if entry is None or not entry.job.matches(request):
                    if entry is not None:
                        if entry.job._same_length_and_final_token(request):  # pyright: ignore[reportPrivateUsage]
                            _ = self._prefetched.pop(request.sequence, None)
                        else:
                            self._retire_locked(request.sequence)
                            request = DraftRequest(
                                request.sequence, request.tokens, 0, request.blocks, request.drafts
                            )
                    pending.append((index, request))
                    continue
                proposals = collected.get(entry.job)
                if proposals is None:
                    proposals = entry.job.result()
                    collected[entry.job] = proposals
                result[index] = proposals[entry.index]
            if pending:
                self._raise_drain_error_locked()
                proposals = self._propose_serialized(tuple(request for _, request in pending))
                for (index, _), proposal in zip(pending, proposals, strict=True):
                    result[index] = proposal
            if any(proposal is None for proposal in result):
                raise RuntimeError("draft batch did not produce a result for every request")
            return tuple(proposal for proposal in result if proposal is not None)

    def propose_async(self, requests: Sequence[DraftRequest[SequenceId]]) -> DraftJob[SequenceId]:
        """Submit proposals without waiting for their decoder calls or host collection.

        Keep outstanding jobs bounded to one scheduled step: collect each returned job or drain
        pending jobs with `synchronize` before the step ends.
        """
        with self._gate:
            self._require_open()
            _require_unique_sequences(requests)
            snapshots = tuple(self._snapshot_request(request) for request in requests)
            job = self._submit_locked(snapshots)
            for index, request in enumerate(snapshots):
                self._prefetched[request.sequence] = _Prefetched(job, index)
            return job

    def _snapshot_request(self, request: DraftRequest[SequenceId]) -> DraftRequest[SequenceId]:
        """Snapshot tokens and block tables by copying once and extending only new suffixes."""
        length = len(request.tokens)
        tokens = self._token_history.get(request.sequence)
        if (
            tokens is None
            or len(tokens) > length
            or int(tokens[-1]) != int(request.tokens[len(tokens) - 1])
        ):
            tokens = array("i", (int(request.tokens[position]) for position in range(length)))
            self._token_history[request.sequence] = tokens
        else:
            tokens.extend(int(request.tokens[position]) for position in range(len(tokens), length))
        snapshot = _IntPrefix(tokens, len(tokens))
        return DraftRequest(
            request.sequence,
            snapshot,
            request.reusable,
            self._snapshot_block_tables(request.sequence, request.blocks),
            request.drafts,
        )

    def _snapshot_block_request(
        self, request: DraftRequest[SequenceId]
    ) -> DraftRequest[SequenceId]:
        return DraftRequest(
            request.sequence,
            request.tokens,
            request.reusable,
            self._snapshot_block_tables(request.sequence, request.blocks),
            request.drafts,
        )

    def _snapshot_block_tables(
        self, sequence: SequenceId, blocks: Sequence[Sequence[int]]
    ) -> tuple[_IntPrefix, ...]:
        history = self._block_history.get(sequence)
        changed = history is None or len(history) != len(blocks)
        if not changed:
            assert history is not None
            changed = any(
                len(previous) > len(current)
                or (len(previous) > 0 and int(previous[-1]) != int(current[len(previous) - 1]))
                for previous, current in zip(history, blocks, strict=True)
            )
        if changed:
            history = tuple(array("i", (int(block) for block in table)) for table in blocks)
            self._block_history[sequence] = history
        else:
            assert history is not None
            for stored, current in zip(history, blocks, strict=True):
                stored.extend(
                    int(current[position]) for position in range(len(stored), len(current))
                )
        assert history is not None
        return tuple(_IntPrefix(stored, len(stored)) for stored in history)

    def _submit_locked(
        self, requests: tuple[DraftRequest[SequenceId], ...]
    ) -> DraftJob[SequenceId]:
        self._require_open()
        executor = self._executor
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="furiosa-draft")
            self._executor = executor
        for request in requests:
            _ = self._generation.setdefault(request.sequence, object())
        generations = tuple(self._generation[request.sequence] for request in requests)
        future = executor.submit(self._propose_serialized, requests)
        job = DraftJob(self, future, requests, generations)
        self._pending[job] = None
        return job

    def _collect(
        self,
        job: DraftJob[SequenceId],
        proposals: tuple[tuple[int, ...], ...],
    ) -> tuple[tuple[int, ...], ...]:
        """Filter completed proposals for requests retired since submission."""
        if not job.done():
            raise RuntimeError("cannot collect an unfinished draft job")
        with self._gate:
            self._forget_job_locked(job)
            self._remove_job_locked(job)
            filtered = tuple(
                () if self._generation.get(sequence) is not generation else proposal
                for sequence, generation, proposal in zip(
                    job._sequences,  # pyright: ignore[reportPrivateUsage]
                    job._generations,  # pyright: ignore[reportPrivateUsage]
                    proposals,
                    strict=True,
                )
            )
            for sequence, generation in zip(
                job._sequences,  # pyright: ignore[reportPrivateUsage]
                job._generations,  # pyright: ignore[reportPrivateUsage]
                strict=True,
            ):
                if self._generation.get(sequence) is generation and not self._sequence_active(
                    sequence
                ):
                    _ = self._generation.pop(sequence, None)
                    _ = self._token_history.pop(sequence, None)
                    _ = self._block_history.pop(sequence, None)
            return filtered

    def _discard(self, job: DraftJob[SequenceId], failure: BaseException) -> None:
        """Remove a completed failed job after its worker has stopped writing the cache."""
        if not job.done():
            raise RuntimeError("cannot discard an unfinished draft job")
        with self._gate:
            if job in self._pending:
                try:
                    self._device.synchronize()
                except BaseException as sync_error:
                    raise BaseExceptionGroup(
                        "draft forward and device synchronization failed", [failure, sync_error]
                    ) from sync_error
            self._forget_job_locked(job)
            self._remove_job_locked(job)

    def _forget_job_locked(self, job: DraftJob[SequenceId]) -> None:
        for sequence in job._sequences:  # pyright: ignore[reportPrivateUsage]
            entry = self._prefetched.get(sequence)
            if entry is not None and entry.job is job:
                _ = self._prefetched.pop(sequence, None)

    def _remove_job_locked(self, job: DraftJob[SequenceId]) -> None:
        _ = self._pending.pop(job, None)

    def _propose_serialized(
        self, requests: Sequence[DraftRequest[SequenceId]]
    ) -> tuple[tuple[int, ...], ...]:
        with self._state:
            return self._propose(requests)

    def _propose(self, requests: Sequence[DraftRequest[SequenceId]]) -> tuple[tuple[int, ...], ...]:
        model, cache = self._ready()
        plans = self._plan(requests, model)
        # A failed decoder call may leave partial writes; retries must rebuild the prefix.
        for plan in plans.values():
            _ = self._held.pop(plan.request.sequence, None)
        drafted = self._append(plans, model, cache)
        if self._mask is None:
            self._draft_sequential(plans, drafted, model, cache)
        return self._read_and_remember(requests, plans, drafted)

    def _drain_locked(self) -> tuple[BaseException, ...]:
        failures: list[BaseException] = []
        failed_jobs: set[DraftJob[SequenceId]] = set()
        jobs = tuple(self._pending)
        for job in jobs:
            try:
                job.wait()
            except BaseException as error:
                if not job.done():
                    raise
                failures.append(error)
                failed_jobs.add(job)
        if failures:
            try:
                self._device.synchronize()
            except BaseException as error:
                raise BaseExceptionGroup(
                    "draft jobs failed and device synchronization failed", [*failures, error]
                ) from error
        for job in jobs:
            if job.done():
                if job in failed_jobs:
                    self._forget_job_locked(job)
                self._remove_job_locked(job)
        return tuple(failures)

    def _raise_drain_error_locked(self) -> None:
        _raise_drain_failures(self._drain_locked())

    def _retire_locked(self, sequence: SequenceId) -> None:
        failures = self._drain_locked()
        _ = self._generation.pop(sequence, None)
        _ = self._token_history.pop(sequence, None)
        _ = self._block_history.pop(sequence, None)
        _ = self._prefetched.pop(sequence, None)
        with self._state:
            _ = self._held.pop(sequence, None)
        _raise_drain_failures(failures)

    def _invalidate_prefetched_locked(self) -> None:
        for sequence in self._prefetched:
            self._generation[sequence] = object()
        self._prefetched.clear()

    def _known_sequences_locked(self) -> set[SequenceId]:
        with self._state:
            return (
                set(self._generation)
                | set(self._held)
                | set(self._prefetched)
                | set(self._token_history)
                | set(self._block_history)
            )

    def _sequence_active(self, sequence: SequenceId) -> bool:
        with self._state:
            return sequence in self._held or sequence in self._prefetched

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("draft session is closed")

    def _ready(self) -> tuple[engine.Decoder, engine.decoder.Cache]:
        model, cache = self._model, self._cache
        if model is None or cache is None:
            raise RuntimeError("draft weights and KV cache must be awake before drafting")
        return model, cache

    def _plan(
        self, requests: Sequence[DraftRequest[SequenceId]], model: engine.Decoder
    ) -> dict[int, _Plan[SequenceId]]:
        groups = model.cache.groups
        if not groups:
            raise ValueError("a draft model must have at least one cache group")
        plans: dict[int, _Plan[SequenceId]] = {}
        for index, request in enumerate(requests):
            if not request.drafts:
                continue
            if len(request.blocks) != len(groups):
                tables, group_count = len(request.blocks), len(groups)
                raise ValueError(
                    f"got {tables} request tables for {group_count} draft cache groups"
                )
            capacities = tuple(
                len(table) * model.cache.pools[group.pool].block
                for table, group in zip(request.blocks, groups, strict=True)
            )
            capacity = min(model.window, *capacities)
            # The last known row yields draft 1 without another cache slot. If `end == capacity`,
            # it still fits. Recompute that row because rejection may replace its previous draft.
            available = max(0, capacity - len(request.tokens) + 1)
            count = min(request.drafts, available)
            if not count:
                continue
            held = self._held.get(request.sequence)
            # Framework cache state bounds reuse but does not populate this session's draft cache.
            start = 0
            if held is not None:
                start = min(held.positions, request.reusable, len(request.tokens) - 1)
            plans[index] = _Plan(request, start, count)
        return plans

    def _append(
        self,
        plans: dict[int, _Plan[SequenceId]],
        model: engine.Decoder,
        cache: engine.decoder.Cache,
    ) -> dict[int, list[_OutputRow]]:
        drafted: dict[int, list[_OutputRow]] = {index: [] for index in plans}
        sequences = tuple(plans)
        lengths = tuple(
            plan.end - plan.start + (plan.count - 1 if self._mask is not None else 0)
            for plan in plans.values()
        )
        for batch in chunks(lengths, model.rows):
            rows: list[Row[int]] = []
            for chunk in batch:
                index = sequences[chunk.sequence]
                plan = plans[index]
                rows.extend(
                    Row(index, position, position + 1 >= plan.end)
                    for position in range(
                        plan.start + chunk.start,
                        plan.start + chunk.start + chunk.length,
                    )
                )
            call = Call[int].plan(rows, every=False)
            ids = [
                int(plans[row.sequence].request.tokens[row.position])
                if self._mask is None or row.position < plans[row.sequence].end
                else self._mask
                for row in rows
            ]
            tokens = engine.HostTensor.from_dlpack(operand(ids, self._vocabulary)).to_hbm(
                self._device
            )
            kept_rows = [sum(rows[row].complete for row in run.rows) for run in call.requests]
            output = model.forward(
                [
                    engine.decoder.Request(
                        plans[run.sequence].request.blocks,
                        run.cached,
                        tokens[run.rows[0] : run.rows[-1] + 1],
                        range(len(run.rows) - kept, len(run.rows)),
                    )
                    for run, kept in zip(call.requests, kept_rows, strict=True)
                ],
                cache,
            )
            for output_row, row in enumerate(call.kept):
                drafted[rows[row].sequence].append(_OutputRow(output, output_row))
        return drafted

    def _draft_sequential(
        self,
        plans: dict[int, _Plan[SequenceId]],
        drafted: dict[int, list[_OutputRow]],
        model: engine.Decoder,
        cache: engine.decoder.Cache,
    ) -> None:
        widest = max((plan.count for plan in plans.values()), default=0)
        for step in range(1, widest):
            active = tuple(index for index, plan in plans.items() if plan.count > step)
            for batch in chunks((1,) * len(active), model.rows):
                indices = tuple(active[chunk.sequence] for chunk in batch)
                output = model.forward(
                    [
                        self._next_request(
                            plans[index], drafted[index], plans[index].end + step - 1
                        )
                        for index in indices
                    ],
                    cache,
                )
                for output_row, index in enumerate(indices):
                    drafted[index].append(_OutputRow(output, output_row))

    @staticmethod
    def _next_request(
        plan: _Plan[SequenceId], drafted: list[_OutputRow], cached: int
    ) -> engine.decoder.Request:
        previous = drafted[-1]
        return engine.decoder.Request(
            plan.request.blocks,
            cached,
            previous.output[previous.row : previous.row + 1],
            engine.decoder.Keep.LAST,
        )

    def _read_and_remember(
        self,
        requests: Sequence[DraftRequest[SequenceId]],
        plans: dict[int, _Plan[SequenceId]],
        drafted: dict[int, list[_OutputRow]],
    ) -> tuple[tuple[int, ...], ...]:
        # Kept rows from one call share its output tensor; transfer each output only once.
        outputs = {id(row.output): row.output for rows in drafted.values() for row in rows}
        hosts: dict[int, NDArray[np.int32]] = {
            identity: cast(NDArray[np.int32], output.to_host().numpy())
            for identity, output in outputs.items()
        }
        proposed = {
            index: tuple(int(cast(np.int32, hosts[id(row.output)][row.row])) for row in rows)
            for index, rows in drafted.items()
        }
        for index, plan in plans.items():
            if len(proposed[index]) != plan.count:
                raise RuntimeError(
                    f"draft decoder returned {len(proposed[index])} rows "
                    + f"for sequence {plan.request.sequence!r}; expected {plan.count}"
                )
        for plan in plans.values():
            # Mask rows occupy the speculative suffix; only known tokens survive the next step.
            positions = plan.end + plan.count - 1 if self._mask is None else plan.end
            self._held[plan.request.sequence] = _Held(positions)
        return tuple(proposed.get(index, ()) for index in range(len(requests)))


def same_tokenizer_vocabulary(target: Mapping[str, int], draft: Mapping[str, int]) -> bool:
    """Whether target and draft tokenizers map every token to the same ID."""
    return target == draft


def validate_draft_vocabulary(target: int, draft: int) -> None:
    """Refuse a draft whose token IDs cannot index the target's vocabulary."""
    if target != draft:
        raise ValueError(
            f"draft vocabulary size {draft} does not match target vocabulary size {target}"
        )


def _require_token_output(decoder: engine.Decoder, role: str) -> None:
    """Require a decoder whose calls return token IDs."""
    if decoder.output != engine.decoder.Output.TOKENS:
        raise ValueError(f"{role} decoder must return token IDs")


def _paged_cache_blocks(decoder: engine.Decoder, role: str) -> tuple[int, ...]:
    """The block size of each paged attention group, refusing another cache layout."""
    groups = decoder.cache.groups
    if not groups or any(not isinstance(group.kind, engine.decoder.Kind.Paged) for group in groups):
        raise ValueError(f"{role} decoder requires paged attention cache groups")
    return tuple(decoder.cache.pools[group.pool].block for group in groups)


def _cache_layout(decoder: engine.Decoder) -> _CacheLayout:
    """Cache dtype and ordered paged-group formats that existing storage must match."""
    return _CacheLayout(
        kv_cache_dtype=decoder.kv_cache,
        groups=tuple(
            _CacheGroupLayout(
                layers=tuple(group.layers),
                window=group.window,
                tokens_per_block=decoder.cache.pools[group.pool].block,
                page_bytes=decoder.cache.pools[group.pool].bytes,
            )
            for group in decoder.cache.groups
        ),
    )


def validate_draft_decoder(target: engine.Decoder, draft: engine.Decoder, context: int) -> None:
    """Require token output, matching paged-cache blocks and enough draft context."""
    _require_token_output(draft, "draft")
    if type(context) is not int or context < 1:
        raise ValueError("draft context must be a positive integer")
    target_blocks = _paged_cache_blocks(target, "target")
    draft_blocks = _paged_cache_blocks(draft, "draft")
    if draft_blocks != target_blocks:
        raise ValueError(
            "target and draft cache group block sizes differ "
            + f"(target {target_blocks}, draft {draft_blocks})"
        )
    if draft.window < context:
        raise ValueError(
            f"draft context window {draft.window} is shorter than required context {context}"
        )


def validate_mask_token(token: object | None, vocabulary: int) -> int | None:
    """Validate a mask ID shared by the draft and target token vocabularies."""
    if type(vocabulary) is not int or vocabulary < 1:
        raise ValueError("vocabulary size must be a positive integer")
    if token is None:
        return None
    if type(token) is not int or not 0 <= token < vocabulary:
        raise ValueError(
            f"mask token ID {token!r} must lie in the vocabulary of {vocabulary} tokens"
        )
    return token


def _cache_bytes_per_block(cache: engine.decoder.CacheSpec) -> int:
    """Bytes per shared request block across every cache group and layer."""
    groups = cache.groups
    if not groups:
        raise ValueError("cache must have at least one group")
    size = sum(cache.pools[group.pool].bytes * len(group.layers) for group in groups)
    if size <= 0:
        raise ValueError("cache bytes per block must be positive")
    return size


def _cache_max_blocks(cache: engine.decoder.CacheSpec) -> int:
    """Maximum block count before a cache layer's I32 byte offset overflows."""
    groups = cache.groups
    if not groups:
        raise ValueError("cache must have at least one group")
    pages = tuple(cache.pools[group.pool].bytes for group in groups)
    if any(page <= 0 for page in pages):
        raise ValueError("cache page bytes must be positive")
    return min((2**31) // page for page in pages)


def cache_blocks_for_memory(memory: int, *caches: engine.decoder.CacheSpec) -> int:
    """Blocks that fit `memory` when each cache uses the same request block IDs."""
    if type(memory) is not int:
        raise ValueError("cache memory must be an integer")
    if not caches:
        raise ValueError("at least one cache is required")
    bytes_per_block = sum(_cache_bytes_per_block(cache) for cache in caches)
    max_blocks = min(_cache_max_blocks(cache) for cache in caches)
    return min(max(0, memory) // bytes_per_block, max_blocks)


def draft_blocks_for_shared_budget(
    target_blocks: int, target_bytes_per_block: int, draft: engine.decoder.CacheSpec
) -> int:
    """Draft blocks beside a target within its already-resolved cache budget."""
    if (
        type(target_blocks) is not int
        or type(target_bytes_per_block) is not int
        or target_blocks < 0
        or target_bytes_per_block <= 0
    ):
        raise ValueError("target blocks must be nonnegative and block bytes must be positive")
    draft_bytes_per_block = _cache_bytes_per_block(draft)
    combined = target_bytes_per_block + draft_bytes_per_block
    return min(
        target_blocks * target_bytes_per_block // combined,
        _cache_max_blocks(draft),
    )


def cache_memory_budget(
    available: int, capacity: int, utilization: float, workspace: int = 0
) -> int:
    """Bytes left after configured headroom and any caller-reported workspace.

    Utilization leaves framework-configured headroom; it is not a measured peak scratch bound.
    """
    if not 0.0 <= utilization <= 1.0:
        raise ValueError(f"memory utilization must be in 0..1, not {utilization!r}")
    if available < 0 or capacity < 0 or workspace < 0:
        raise ValueError("available memory, device capacity and workspace must be nonnegative")
    headroom = capacity - int(capacity * utilization)
    return max(0, min(available, capacity) - workspace - headroom)
def _raise_drain_failures(failures: tuple[BaseException, ...]) -> None:
    if not failures:
        return
    if len(failures) == 1:
        raise failures[0]
    raise BaseExceptionGroup("multiple draft jobs failed", list(failures))


def _require_unique_sequences(requests: Sequence[DraftRequest[SequenceId]]) -> None:
    if len({request.sequence for request in requests}) != len(requests):
        raise ValueError("a drafting batch must contain each sequence at most once")
