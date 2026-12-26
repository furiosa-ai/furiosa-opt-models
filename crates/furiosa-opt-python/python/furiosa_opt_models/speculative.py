"""Framework-neutral execution of sequential and parallel speculative drafts."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, Protocol, TypeAlias, TypeVar, cast, final

import numpy as np
from numpy.typing import NDArray

import furiosa_opt_models as engine
from furiosa_opt_models.batch import Call, Row, operand

SequenceId = TypeVar("SequenceId", bound=Hashable)
_Decoder: TypeAlias = (
    engine.Decoder[engine.Storage] | engine.Decoder[engine.Host] | engine.Decoder[engine.Hbm]
)

__all__ = [
    "DraftRequest",
    "DraftSession",
    "SequenceId",
    "TokenSource",
    "cache_blocks_for_memory",
    "cache_memory_budget",
    "draft_blocks_for_shared_budget",
    "resolve_mask_token",
    "validate_draft_decoder",
    "validate_draft_vocabulary",
    "validate_mask_token",
]


class TokenSource(Protocol):
    """An indexable token sequence, stable during one proposal; may expose CPU storage lazily."""

    def __len__(self) -> int: ...

    def __getitem__(self, position: int, /) -> int: ...


@dataclass(frozen=True, slots=True)
class DraftRequest(Generic[SequenceId]):
    """One request's known tokens, maximum reusable prefix, cache tables and desired draft count."""

    sequence: SequenceId
    tokens: TokenSource
    reusable: int
    blocks: tuple[tuple[int, ...], ...]
    drafts: int

    def __post_init__(self) -> None:
        if type(self.drafts) is not int or self.drafts < 0:
            raise ValueError("draft count must be a nonnegative integer")
        end = len(self.tokens)
        if end < 1:
            raise ValueError("a draft request must contain at least one known token")
        if type(self.reusable) is not int or not 0 <= self.reusable <= end:
            raise ValueError("reusable prefix length must lie within the known tokens")


@dataclass(frozen=True, slots=True)
class _Plan(Generic[SequenceId]):
    request: DraftRequest[SequenceId]
    start: int
    count: int

    @property
    def end(self) -> int:
        return len(self.request.tokens)


@dataclass(frozen=True, slots=True)
class _Run:
    """Consecutive positions `start:start + length` of the plan at `index` in one call."""

    index: int
    start: int
    length: int


@dataclass(frozen=True, slots=True)
class _OutputRow:
    output: engine.Tensor[engine.Hbm]
    row: int


@final
class DraftSession(Generic[SequenceId]):
    """A draft cache that framework block tables address, and the known-token prefix each sequence
    has written into it.

    Adapters retire a sequence before replacing its tokens or blocks, and serialize proposals with
    lifecycle changes. Without a mask each draft feeds the next call; with one, the drafts after the
    first read the mask in the calls that append the known tokens.
    """

    def __init__(
        self,
        cache: engine.decoder.CacheSpec,
        device: engine.Device,
        blocks: int,
        vocabulary: int,
        mask: int | None = None,
    ) -> None:
        """A session of `blocks` blocks of `cache` for draft models on `device` whose token IDs
        index `vocabulary`."""
        _ = _paged_cache_blocks(cache, "draft session")
        self._layout = _cache_layout(cache)
        self._device = device
        self._vocabulary = vocabulary
        self._mask = validate_mask_token(mask, vocabulary)
        self._cache = engine.decoder.Cache(cache, device, blocks)
        self._held: dict[SequenceId, int] = {}

    def retire(self, sequence: SequenceId) -> None:
        """Forget a prefix before its request identity, tokens or block mapping are reused."""
        _ = self._held.pop(sequence, None)

    def retain(self, sequences: Sequence[SequenceId]) -> None:
        """Keep prefixes only for sequence IDs the framework still owns."""
        active = set(sequences)
        self._held = {sequence: held for sequence, held in self._held.items() if sequence in active}

    def reset(self) -> None:
        """Forget all cached prefixes after the framework clears its cache pool."""
        self._held.clear()

    def propose(
        self,
        model: engine.Decoder[engine.Hbm],
        requests: Sequence[DraftRequest[SequenceId]],
    ) -> tuple[tuple[int, ...], ...]:
        """Each request's drafts by `model` in input order, bounded by cache and window
        capacity."""
        _require_token_output(model, "draft session")
        if _cache_layout(model.cache) != self._layout:
            raise ValueError("the draft model's cache layout differs from the session's")
        plans = self._plan(requests, model)
        # A failed decoder call may leave partial writes; retries must rebuild the prefix.
        for plan in plans.values():
            _ = self._held.pop(plan.request.sequence, None)
        drafted = self._append(plans, model)
        if self._mask is None:
            self._draft_sequential(plans, drafted, model)
        return self._read_and_remember(requests, plans, drafted)

    def _plan(
        self, requests: Sequence[DraftRequest[SequenceId]], model: engine.Decoder[engine.Hbm]
    ) -> dict[int, _Plan[SequenceId]]:
        if len({request.sequence for request in requests}) != len(requests):
            raise ValueError("a drafting batch must contain each sequence at most once")
        groups = model.cache.groups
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
            # Framework cache state bounds reuse but does not populate this session's draft cache.
            held = self._held.get(request.sequence, 0)
            start = min(held, request.reusable, len(request.tokens) - 1)
            plans[index] = _Plan(request, start, count)
        return plans

    def _calls(
        self,
        plans: Mapping[int, _Plan[SequenceId]],
        runs: Sequence[_Run],
        model: engine.Decoder[engine.Hbm],
    ) -> Iterator[tuple[_Run, ...]]:
        """`runs` split into the calls `model` takes in order: within its rows and prompt slots,
        and each cache slot written once a call, as requests sharing a prefix block would not."""
        blocks = tuple(model.cache.pools[group.pool].block for group in model.cache.groups)
        pending = deque(runs)
        while pending:
            rows, prompts = model.rows, model.prompt_slots
            written: set[tuple[int, int]] = set()
            call: list[_Run] = []
            later: list[_Run] = []
            while pending and rows:
                run = pending.popleft()
                length = min(run.length, rows)
                if length > 1 and prompts == 0:
                    length = 1
                tables = plans[run.index].request.blocks
                slots = {
                    (group, table[position // block] * block + position % block)
                    for group, (table, block) in enumerate(zip(tables, blocks, strict=True))
                    for position in range(run.start, run.start + length)
                }
                if not written.isdisjoint(slots):
                    later.append(run)
                    continue
                written |= slots
                rows -= length
                if length > 1 and prompts is not None:
                    prompts -= 1
                call.append(_Run(run.index, run.start, length))
                if length < run.length:
                    later.append(_Run(run.index, run.start + length, run.length - length))
            pending.extendleft(reversed(later))
            yield tuple(call)

    def _append(
        self, plans: dict[int, _Plan[SequenceId]], model: engine.Decoder[engine.Hbm]
    ) -> dict[int, list[_OutputRow]]:
        drafted: dict[int, list[_OutputRow]] = {index: [] for index in plans}
        runs = tuple(
            _Run(
                index,
                plan.start,
                plan.end - plan.start + (plan.count - 1 if self._mask is not None else 0),
            )
            for index, plan in plans.items()
        )
        for call_runs in self._calls(plans, runs, model):
            rows = [
                Row(run.index, position, position + 1 >= plans[run.index].end)
                for run in call_runs
                for position in range(run.start, run.start + run.length)
            ]
            call = Call[int].plan(rows, every=False)
            ids = [
                int(plans[row.sequence].request.tokens[row.position])
                if self._mask is None or row.position < plans[row.sequence].end
                else self._mask
                for row in rows
            ]
            tokens = engine.Tensor.from_dlpack(operand(ids, self._vocabulary)).to_hbm(self._device)
            kept_rows = [sum(rows[row].complete for row in run.rows) for run in call.requests]
            sequences = [
                engine.decoder.Sequence(
                    len(run.rows),
                    engine.decoder.History(
                        run.cached,
                        [
                            engine.decoder.Slot.paged(group)
                            for group in plans[run.sequence].request.blocks
                        ],
                    ),
                    range(len(run.rows) - kept, len(run.rows)),
                )
                for run, kept in zip(call.requests, kept_rows, strict=True)
            ]
            output = model.forward(
                self._cache,
                engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences),
            )
            for output_row, row in enumerate(call.kept):
                drafted[rows[row].sequence].append(_OutputRow(output, output_row))
        return drafted

    def _draft_sequential(
        self,
        plans: dict[int, _Plan[SequenceId]],
        drafted: dict[int, list[_OutputRow]],
        model: engine.Decoder[engine.Hbm],
    ) -> None:
        widest = max((plan.count for plan in plans.values()), default=0)
        for step in range(1, widest):
            runs = tuple(
                _Run(index, plan.end + step - 1, 1)
                for index, plan in plans.items()
                if plan.count > step
            )
            for call_runs in self._calls(plans, runs, model):
                inputs = [drafted[run.index][-1] for run in call_runs]
                first = inputs[0]
                if all(
                    previous.output is first.output and previous.row == first.row + offset
                    for offset, previous in enumerate(inputs)
                ):
                    batch_input = engine.decoder.Input.ids(
                        first.output[first.row : first.row + len(inputs)]
                    )
                else:
                    base = engine.Tensor.from_buffer(
                        engine.HbmBuffer(self._device, len(inputs) * 4), [len(inputs)], "int32"
                    )
                    overrides = [
                        engine.decoder.Override(
                            offset, previous.output[previous.row : previous.row + 1]
                        )
                        for offset, previous in enumerate(inputs)
                    ]
                    batch_input = engine.decoder.Input.mixed(base, overrides)
                sequences = [
                    engine.decoder.Sequence(
                        1,
                        engine.decoder.History(
                            run.start,
                            [
                                engine.decoder.Slot.paged(group)
                                for group in plans[run.index].request.blocks
                            ],
                        ),
                        engine.decoder.Keep.LAST,
                    )
                    for run in call_runs
                ]
                output = model.forward(self._cache, engine.decoder.Batch(batch_input, sequences))
                for output_row, run in enumerate(call_runs):
                    drafted[run.index].append(_OutputRow(output, output_row))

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
            self._held[plan.request.sequence] = positions
        return tuple(proposed.get(index, ()) for index in range(len(requests)))


def validate_draft_vocabulary(target: int, draft: int) -> None:
    """Refuse a draft whose token IDs cannot index the target's vocabulary."""
    if target != draft:
        raise ValueError(
            f"draft vocabulary size {draft} does not match target vocabulary size {target}"
        )


def _require_token_output(decoder: _Decoder, role: str) -> None:
    """Require a decoder whose calls return token IDs."""
    if decoder.output != engine.decoder.Output.TOKENS:
        raise ValueError(f"{role} decoder must return token IDs")


def _paged_cache_blocks(cache: engine.decoder.CacheSpec, role: str) -> tuple[int, ...]:
    """The block size of each paged attention group, refusing another cache layout."""
    groups = cache.groups
    if not groups or any(not isinstance(group.kind, engine.decoder.Kind.Paged) for group in groups):
        raise ValueError(f"{role} decoder requires paged attention cache groups")
    return tuple(cache.pools[group.pool].block for group in groups)


def _cache_layout(cache: engine.decoder.CacheSpec) -> tuple[object, ...]:
    """Ordered paged-group formats that existing storage must match."""
    return tuple(
        (
            tuple(group.layers),
            group.window,
            cache.pools[group.pool].block,
            cache.pools[group.pool].bytes,
        )
        for group in cache.groups
    )


def validate_draft_decoder(target: _Decoder, draft: _Decoder, context: int) -> None:
    """Require token output, matching paged-cache blocks and enough draft context."""
    _require_token_output(draft, "draft")
    if type(context) is not int or context < 1:
        raise ValueError("draft context must be a positive integer")
    target_blocks = _paged_cache_blocks(target.cache, "target")
    draft_blocks = _paged_cache_blocks(draft.cache, "draft")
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


def resolve_mask_token(config: Mapping[str, object], vocabulary: int) -> int | None:
    """The mask token a parallel draft model's config names, read as vLLM's proposer reads it:
    `dflash_config.mask_token_id` if present, a set `mask_token_id`, else the first present of
    `dspark_noise_token_id`, `pard_token` and `ptd_token_id`; none if that names none, and refused
    unless in `vocabulary`."""
    dflash = config.get("dflash_config")
    if isinstance(dflash, Mapping) and "mask_token_id" in dflash:
        token = cast("Mapping[str, object]", dflash)["mask_token_id"]
    elif config.get("mask_token_id") is not None:
        token = config["mask_token_id"]
    else:
        names = ("dspark_noise_token_id", "pard_token", "ptd_token_id")
        token = next((config[name] for name in names if name in config), None)
    return validate_mask_token(token, vocabulary)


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
