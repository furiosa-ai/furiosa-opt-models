"""Draft tokens with a causal language model whose caches the target's block tables address.

- `DraftSession` owns the draft caches, and the leading tokens of each request it holds there.
- Without a mask token the model drafts each position after the first from the draft before it. With
  one it reads the mask there instead, in the calls that append the known tokens, so that one
  step's drafts are the outputs of one forward of the known tokens and the masks.
- `draft_device` and the `validate_draft_*` functions refuse a draft model that cannot share the
  target's chips, token IDs or block tables.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.step import Token, gather, read, upload

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray


def draft_device(
    target: engine.Device, requested: engine.Placement | None, parallelism: int
) -> engine.Device:
    """The device of a draft model on `parallelism` chips: the target's, by default or for its own
    placement, or one opened on disjoint chips; partial overlap is refused."""
    if requested is None:
        return target
    if len(requested.chips) != parallelism:
        raise ValueError(
            f"draft placement must provide {parallelism} chips; got {len(requested.chips)}"
        )
    if requested == target.placement:
        return target
    if set(requested.chips) & set(target.placement.chips):
        raise ValueError(
            f"draft placement {requested!r} overlaps target placement {target.placement!r}"
        )
    return engine.Device(requested)


def paged_blocks(specs: Sequence[engine.decoder.cache.Spec], role: str) -> list[int]:
    """The block size of each paged cache, refusing any other kind of cache."""
    sizes = [spec.block_size for spec in specs if isinstance(spec, engine.decoder.cache.Spec.Paged)]
    if not sizes or len(sizes) != len(specs):
        raise ValueError(f"{role} decoder requires paged attention caches")
    return sizes


def validate_draft_decoder(
    target: engine.decoder.Spec,
    draft: engine.decoder.Spec,
    context: int,
) -> None:
    """Require paged caches of the same block sizes, whose block tables both can read, and a draft
    window of `context` positions."""
    wanted = paged_blocks(target.cache, "target")
    blocks = paged_blocks(draft.cache, "draft")
    if blocks != wanted:
        raise ValueError(
            f"target and draft cache block sizes differ (target {wanted}, draft {blocks})"
        )
    if draft.window < context:
        raise ValueError(
            f"draft context window {draft.window} is shorter than required context {context}"
        )


def validate_draft_vocabulary(target: int, draft: int) -> None:
    """Refuse a draft whose token IDs cannot index the target's vocabulary."""
    if target != draft:
        raise ValueError(
            f"draft vocabulary size {draft} does not match target vocabulary size {target}"
        )


@dataclass(frozen=True, slots=True)
class DraftRequest:
    """A request's known tokens, its block table of each cache, and how many drafts it asks for."""

    sequence: str
    # A view of the framework's tokens, which stay as they are during one proposal.
    tokens: Sequence[int] | NDArray[np.int32]
    blocks: tuple[tuple[int, ...], ...]
    drafts: int

    def __post_init__(self) -> None:
        if self.drafts < 0:
            raise ValueError("draft count must be nonnegative")
        if len(self.tokens) < 1:
            raise ValueError("a draft request must contain at least one known token")


@dataclass(frozen=True, slots=True)
class _Plan:
    """A request's `count` drafts, once its tokens from `start` on are in the caches."""

    request: DraftRequest
    start: int
    count: int

    @property
    def end(self) -> int:
        return len(self.request.tokens)

    def sequence(self, run: _Run, kept: int) -> engine.decoder.Sequence:
        """`run` of this plan in a call that returns its last `kept` rows."""
        tables = [engine.decoder.cache.Table.Paged(table) for table in self.request.blocks]
        keep = engine.decoder.Keep.Range(run.length - kept, run.length)
        return engine.decoder.Sequence(run.length, run.start, tables, keep=keep)


@dataclass(frozen=True, slots=True)
class _Run:
    """Consecutive positions `start:start + length` of the plan at `index` in one call."""

    index: int
    start: int
    length: int


@final
class DraftSession:
    """The draft caches, and the known-token prefix each request has written into them.

    A request retires before its tokens or blocks are replaced.
    """

    def __init__(
        self,
        specs: Sequence[engine.decoder.cache.Spec],
        device: engine.Device,
        blocks: int,
        vocabulary: int,
        mask: int | None = None,
    ) -> None:
        """A session of `blocks` blocks of a cache of each of `specs`, for draft models on `device`
        whose token IDs index `vocabulary`."""
        self._sizes = paged_blocks(specs, "draft")
        self._specs = list(specs)
        self._device = device
        self._vocabulary = vocabulary
        self._mask = mask
        self._caches = [engine.decoder.Cache(spec, device, blocks) for spec in specs]
        self._held: dict[str, int] = {}

    def propose(
        self, model: engine.CausalLM[engine.device.Dram], requests: Sequence[DraftRequest]
    ) -> list[list[int]]:
        """Each request's drafts by `model` in input order, bounded by its blocks and the model's
        window."""
        if model.spec.cache != self._specs:
            raise ValueError("the draft model's cache layout differs from the session's")
        plans = self._plan(requests, model.spec.window)
        # A failed call may leave partial writes, so a retry rebuilds the prefix.
        for plan in plans.values():
            self.retire(plan.request.sequence)
        drafted = self._append(plans, model)
        if self._mask is None:
            self._extend(plans, drafted, model)
        proposed = read(drafted, self._device)
        for plan in plans.values():
            # Mask rows fill the drafted positions, so only the known tokens outlive the step.
            held = plan.end + plan.count - 1 if self._mask is None else plan.end
            self._held[plan.request.sequence] = held
        return [proposed.get(index, []) for index in range(len(requests))]

    def retire(self, sequence: str) -> None:
        """Forget a prefix before its request ID, tokens or blocks are reused."""
        _ = self._held.pop(sequence, None)

    def retain(self, sequences: Sequence[str]) -> None:
        """Keep prefixes only for `sequences`; SGLang tells no proposer that a request finished."""
        active = set(sequences)
        self._held = {sequence: held for sequence, held in self._held.items() if sequence in active}

    def reset(self) -> None:
        """Forget every prefix, whose cache contents no longer count."""
        self._held.clear()

    def _plan(self, requests: Sequence[DraftRequest], window: int) -> dict[int, _Plan]:
        if len({request.sequence for request in requests}) != len(requests):
            raise ValueError("a drafting batch must contain each sequence at most once")
        plans: dict[int, _Plan] = {}
        for index, request in enumerate(requests):
            if len(request.blocks) != len(self._sizes):
                raise ValueError(
                    f"got {len(request.blocks)} request tables for {len(self._sizes)} draft caches"
                )
            tables = zip(request.blocks, self._sizes, strict=True)
            capacity = min(window, *(len(table) * size for table, size in tables))
            # The last known row yields the first draft without another cache slot. That row always
            # runs again, because rejection may have replaced the draft it held.
            count = min(request.drafts, capacity - len(request.tokens) + 1)
            if count > 0:
                start = min(self._held.get(request.sequence, 0), len(request.tokens) - 1)
                plans[index] = _Plan(request, start, count)
        return plans

    def _calls(
        self, plans: Mapping[int, _Plan], runs: Sequence[_Run], limits: engine.decoder.Spec
    ) -> Iterator[tuple[_Run, ...]]:
        """`runs` split into the calls that `limits` allows, in order: within its rows and prompt
        slots, and each cache slot written once a call, as requests sharing a prefix block would
        not."""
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
                    (cache, table[position // size] * size + position % size)
                    for cache, (table, size) in enumerate(zip(tables, self._sizes, strict=True))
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
        self, plans: Mapping[int, _Plan], model: engine.CausalLM[engine.device.Dram]
    ) -> dict[int, list[Token]]:
        """Write each plan's known tokens, and its masks after them, and return the drafts that
        those rows select."""
        drafted: dict[int, list[Token]] = {index: [] for index in plans}
        runs = [
            _Run(
                index,
                plan.start,
                plan.end - plan.start + (0 if self._mask is None else plan.count - 1),
            )
            for index, plan in plans.items()
        ]
        for call in self._calls(plans, runs, model.spec):
            ids: list[int] = []
            sequences: list[engine.decoder.Sequence] = []
            kept: list[int] = []
            for run in call:
                plan, stop = plans[run.index], run.start + run.length
                known = [int(token) for token in plan.request.tokens[run.start : stop]]
                ids += known
                if self._mask is not None:
                    ids += [self._mask] * (run.length - len(known))
                # The last known row selects the first draft, and each mask row one more.
                rows = max(0, stop - max(run.start, plan.end - 1))
                sequences.append(plan.sequence(run, rows))
                kept += [run.index] * rows
            tokens = upload(ids, self._vocabulary, self._device)
            self._forward(model, tokens, sequences, kept, drafted)
        return drafted

    def _extend(
        self,
        plans: Mapping[int, _Plan],
        drafted: Mapping[int, list[Token]],
        model: engine.CausalLM[engine.device.Dram],
    ) -> None:
        """Append each plan's further drafts to `drafted`, one a step, each from the one before."""
        for step in range(1, max((plan.count for plan in plans.values()), default=0)):
            runs = [
                _Run(index, plan.end + step - 1, 1)
                for index, plan in plans.items()
                if plan.count > step
            ]
            for call in self._calls(plans, runs, model.spec):
                tokens = gather([drafted[run.index][-1] for run in call], self._device)
                sequences = [plans[run.index].sequence(run, 1) for run in call]
                self._forward(model, tokens, sequences, [run.index for run in call], drafted)

    def _forward(
        self,
        model: engine.CausalLM[engine.device.Dram],
        tokens: engine.Tensor[engine.device.Dram],
        sequences: Sequence[engine.decoder.Sequence],
        kept: Sequence[int],
        drafted: Mapping[int, list[Token]],
    ) -> None:
        """Submit one call, whose output rows are the next drafts of the plans in `kept`."""
        metadata = model.metadata(sequences, self._caches).to_device(self._device)
        output = model.forward(
            self._device, engine.decoder.Input.ids(tokens), metadata, self._caches
        )
        for row, index in enumerate(kept):
            drafted[index].append(Token(output, row))
