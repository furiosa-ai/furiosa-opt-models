"""Run a causal draft model over the target's block tables, sequentially or with a mask token."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Protocol, TypeAlias, TypeVar, cast, final

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder import gather, upload
from furiosa_opt_sglang.speculative.compatibility import paged_blocks

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Model: TypeAlias = engine.CausalLM[engine.device.Dram]

SequenceId = TypeVar("SequenceId", bound=Hashable)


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
        if self.drafts < 0:
            raise ValueError("draft count must be nonnegative")
        if len(self.tokens) < 1:
            raise ValueError("a draft request must contain at least one known token")
        if not 0 <= self.reusable <= len(self.tokens):
            raise ValueError("reusable prefix length must lie within the known tokens")


@dataclass(frozen=True, slots=True)
class _Plan(Generic[SequenceId]):
    request: DraftRequest[SequenceId]
    start: int
    count: int

    @property
    def end(self) -> int:
        return len(self.request.tokens)

    def sequence(self, run: _Run, kept: int) -> engine.decoder.Sequence:
        """`run` of this plan in a call that returns its last `kept` rows."""
        slots = [engine.decoder.Slot.paged(table) for table in self.request.blocks]
        history = engine.decoder.History(run.start, slots)
        return engine.decoder.Sequence(run.length, history, range(run.length - kept, run.length))


@dataclass(frozen=True, slots=True)
class _Run:
    """Consecutive positions `start:start + length` of the plan at `index` in one call."""

    index: int
    start: int
    length: int


@dataclass(frozen=True, slots=True)
class _Row:
    """One drafted token: row `row` of a call's output on the device."""

    output: engine.Tensor[engine.device.Dram]
    row: int


@final
class DraftSession(Generic[SequenceId]):
    """A draft cache that framework block tables address, and the known-token prefix each sequence
    has written into it.

    Callers retire a sequence before replacing its tokens or blocks, and serialize proposals with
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
        _ = paged_blocks(cache, "draft session")
        self._device = device
        self._vocabulary = vocabulary
        self._mask = mask
        self._cache = engine.decoder.Cache(cache, device, blocks)
        self._held: dict[SequenceId, int] = {}

    def propose(
        self, model: Model, requests: Sequence[DraftRequest[SequenceId]]
    ) -> tuple[tuple[int, ...], ...]:
        """Each request's drafts by `model` in input order, bounded by cache and window
        capacity."""
        limits = model.spec.limits
        if limits.cache != self._cache.spec:
            raise ValueError("the draft model's cache layout differs from the session's")
        plans = self._plan(requests, limits)
        # A failed decoder call may leave partial writes; retries must rebuild the prefix.
        for plan in plans.values():
            self.retire(plan.request.sequence)
        drafted = self._append(plans, model, limits)
        if self._mask is None:
            self._draft_sequential(plans, drafted, model, limits)
        return self._read_and_remember(requests, plans, drafted)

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

    def _plan(
        self, requests: Sequence[DraftRequest[SequenceId]], limits: engine.decoder.Limits
    ) -> dict[int, _Plan[SequenceId]]:
        if len({request.sequence for request in requests}) != len(requests):
            raise ValueError("a drafting batch must contain each sequence at most once")
        sizes = paged_blocks(limits.cache, "draft session")
        plans: dict[int, _Plan[SequenceId]] = {}
        for index, request in enumerate(requests):
            if not request.drafts:
                continue
            if len(request.blocks) != len(sizes):
                raise ValueError(
                    f"got {len(request.blocks)} request tables for {len(sizes)} draft cache groups"
                )
            tables = zip(request.blocks, sizes, strict=True)
            capacity = min(limits.window, *(len(table) * size for table, size in tables))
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
        limits: engine.decoder.Limits,
    ) -> Iterator[tuple[_Run, ...]]:
        """`runs` split into the calls the model takes in order: within its rows and prompt slots,
        and each cache slot written once a call, as requests sharing a prefix block would not."""
        sizes = paged_blocks(limits.cache, "draft session")
        pending = deque(runs)
        while pending:
            rows, prompts = limits.rows, limits.prompt_slots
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
                    (group, table[position // size] * size + position % size)
                    for group, (table, size) in enumerate(zip(tables, sizes, strict=True))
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
        self,
        plans: Mapping[int, _Plan[SequenceId]],
        model: Model,
        limits: engine.decoder.Limits,
    ) -> dict[int, list[_Row]]:
        """Append each plan's unwritten tokens, then its masks, keeping the rows that draft."""
        drafted: dict[int, list[_Row]] = {index: [] for index in plans}
        runs = tuple(
            _Run(
                index,
                plan.start,
                plan.end - plan.start + (plan.count - 1 if self._mask is not None else 0),
            )
            for index, plan in plans.items()
        )
        for call in self._calls(plans, runs, limits):
            ids: list[int] = []
            sequences: list[engine.decoder.Sequence] = []
            owners: list[int] = []
            for run in call:
                plan = plans[run.index]
                stop = run.start + run.length
                ids.extend(
                    int(plan.request.tokens[position])
                    if self._mask is None or position < plan.end
                    else self._mask
                    for position in range(run.start, stop)
                )
                # The last known token and every mask after it draft one token each.
                kept = max(0, min(run.length, stop - plan.end + 1))
                sequences.append(plan.sequence(run, kept))
                owners.extend([run.index] * kept)
            tokens = upload(ids, self._vocabulary, self._device)
            self._forward(model, tokens, sequences, owners, drafted)
        return drafted

    def _draft_sequential(
        self,
        plans: Mapping[int, _Plan[SequenceId]],
        drafted: dict[int, list[_Row]],
        model: Model,
        limits: engine.decoder.Limits,
    ) -> None:
        """Feed each plan's last draft into its next call until every plan has its drafts."""
        widest = max((plan.count for plan in plans.values()), default=0)
        for step in range(1, widest):
            runs = tuple(
                _Run(index, plan.end + step - 1, 1)
                for index, plan in plans.items()
                if plan.count > step
            )
            for call in self._calls(plans, runs, limits):
                inputs = [drafted[run.index][-1] for run in call]
                first = inputs[0]
                if all(
                    previous.output is first.output and previous.row == first.row + offset
                    for offset, previous in enumerate(inputs)
                ):
                    tokens = first.output[first.row : first.row + len(inputs)]
                else:
                    tokens = gather(
                        [previous.output[previous.row : previous.row + 1] for previous in inputs],
                        self._device,
                    )
                sequences = [plans[run.index].sequence(run, 1) for run in call]
                self._forward(model, tokens, sequences, [run.index for run in call], drafted)

    def _forward(
        self,
        model: Model,
        tokens: engine.Tensor[engine.device.Dram],
        sequences: Sequence[engine.decoder.Sequence],
        owners: Sequence[int],
        drafted: Mapping[int, list[_Row]],
    ) -> None:
        """Submit one call and append its output rows to the drafts of the plans in `owners`."""
        batch = engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences)
        output = model.forward(self._device, self._cache, batch)
        for row, index in enumerate(owners):
            drafted[index].append(_Row(output, row))

    def _read_and_remember(
        self,
        requests: Sequence[DraftRequest[SequenceId]],
        plans: Mapping[int, _Plan[SequenceId]],
        drafted: Mapping[int, list[_Row]],
    ) -> tuple[tuple[int, ...], ...]:
        # Kept rows from one call share its output tensor; transfer each output only once.
        outputs = {id(row.output): row.output for rows in drafted.values() for row in rows}
        hosts = {
            identity: cast("NDArray[np.int32]", output.to_host(self._device).numpy())
            for identity, output in outputs.items()
        }
        for index, plan in plans.items():
            if len(drafted[index]) != plan.count:
                raise RuntimeError(
                    f"draft decoder returned {len(drafted[index])} rows "
                    f"for sequence {plan.request.sequence!r}; expected {plan.count}"
                )
        proposed = {
            index: tuple(int(hosts[id(row.output)][row.row]) for row in rows)
            for index, rows in drafted.items()
        }
        for plan in plans.values():
            # Mask rows occupy the speculative suffix; only known tokens survive the next step.
            positions = plan.end + plan.count - 1 if self._mask is None else plan.end
            self._held[plan.request.sequence] = positions
        return tuple(proposed.get(index, ()) for index in range(len(requests)))
