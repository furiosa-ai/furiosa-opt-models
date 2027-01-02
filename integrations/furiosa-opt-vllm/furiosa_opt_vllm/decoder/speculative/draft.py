"""Draft tokens with a causal language model whose caches the target's block tables address.

Without a mask token the model drafts each position after the first from the draft before it. With
one it reads the mask there instead, in the calls that append the known tokens, so that one step's
drafts are the outputs of one forward of the known tokens and the masks.

Intentionally duplicated with `furiosa_opt_sglang.decoder.speculative.draft`: request prefix
tracking, block-table sharing and multi-step drafting are framework-side scheduling rather than
stateless `furiosa_opt_models` compute, and the two plugins ship as independent wheels without a
third shared package. Keep both copies in sync.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import furiosa_opt_models as engine
from furiosa_opt_models.decoder_calls import prepare_paged
from furiosa_opt_vllm.decoder.inputs import Token, gather, read, upload

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray


def paged_blocks(specs: Sequence[engine.decoder.cache.Spec], role: str) -> list[int]:
    """The block size of each paged cache, refusing any other kind of cache."""
    sizes = [spec.block_size for spec in specs if isinstance(spec, engine.decoder.cache.Spec.Paged)]
    if not sizes or len(sizes) != len(specs):
        raise ValueError(f"{role} decoder requires paged attention caches")
    return sizes


def _pages_through(
    tables: Sequence[Sequence[int]], sizes: Sequence[int], end: int
) -> list[Sequence[int]]:
    """Each block table through the last position a call appends."""
    return [table[: -(-end // size)] for table, size in zip(tables, sizes, strict=True)]


@dataclass(frozen=True, slots=True)
class DraftRequest:
    """A request's known tokens, its block table of each cache, and how many drafts it asks for."""

    sequence: str
    # A view of the framework's tokens, which stay as they are during one proposal.
    tokens: Sequence[int] | NDArray[np.int32]
    blocks: tuple[tuple[int, ...], ...]
    drafts: int


@dataclass(frozen=True, slots=True)
class _Plan:
    """A request's `count` drafts, once its tokens from `start` on are in the caches."""

    request: DraftRequest
    start: int
    count: int

    @property
    def end(self) -> int:
        return len(self.request.tokens)


@dataclass(frozen=True, slots=True)
class _Run:
    """Consecutive positions `start:stop` of the plan at `index` in one call, whose last `kept`
    rows each select a draft."""

    index: int
    start: int
    stop: int
    kept: int

    def split(self, at: int) -> tuple[_Run, _Run]:
        """The positions before `at` and those from it, each with its own kept rows."""
        kept = min(self.kept, self.stop - at)
        return (
            _Run(self.index, self.start, at, self.kept - kept),
            _Run(self.index, at, self.stop, kept),
        )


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
        plans = {
            index: plan
            for index, request in enumerate(requests)
            if (plan := self._plan(request, model.spec.window)).count > 0
        }
        # A failed call may leave partial writes, so a retry rebuilds the prefix.
        for plan in plans.values():
            self.retire(plan.request.sequence)
        drafted: dict[int, list[Token]] = {index: [] for index in plans}
        self._append(model, plans, drafted)
        if self._mask is None:
            self._extend(model, plans, drafted)
        proposed = read(drafted, self._device)
        for plan in plans.values():
            # Mask rows fill the drafted positions, so only the known tokens outlive the step.
            held = plan.end + plan.count - 1 if self._mask is None else plan.end
            self._held[plan.request.sequence] = held
        return [proposed.get(index, []) for index in range(len(requests))]

    def retire(self, sequence: str) -> None:
        """Forget a prefix before its request ID, tokens or blocks are reused."""
        _ = self._held.pop(sequence, None)

    def reset(self) -> None:
        """Forget every prefix, whose cache contents no longer count."""
        self._held.clear()

    def _plan(self, request: DraftRequest, window: int) -> _Plan:
        known = len(request.tokens)
        tables = zip(request.blocks, self._sizes, strict=True)
        capacity = min(window, *(len(table) * size for table, size in tables))
        # The last known row yields the first draft without another cache slot. That row always
        # runs again, because rejection may have replaced the draft it held.
        count = min(request.drafts, capacity - known + 1)
        return _Plan(request, min(self._held.get(request.sequence, 0), known - 1), count)

    def _append(
        self,
        model: engine.CausalLM[engine.device.Dram],
        plans: Mapping[int, _Plan],
        drafted: Mapping[int, list[Token]],
    ) -> None:
        """Write each plan's known tokens, and its masks after them, and add to `drafted` what the
        last known row and each mask row select."""
        masks = {
            index: 0 if self._mask is None else plan.count - 1 for index, plan in plans.items()
        }
        runs = [
            _Run(index, plan.start, plan.end + masks[index], masks[index] + 1)
            for index, plan in plans.items()
        ]
        for call in self._calls(plans, runs, model.spec):
            ids: list[int] = []
            for run in call:
                known = [
                    int(token) for token in plans[run.index].request.tokens[run.start : run.stop]
                ]
                ids += known
                if self._mask is not None:
                    ids += [self._mask] * (run.stop - run.start - len(known))
            tokens = upload(ids, self._vocabulary, self._device)
            self._forward(model, tokens, call, plans, drafted)

    def _extend(
        self,
        model: engine.CausalLM[engine.device.Dram],
        plans: Mapping[int, _Plan],
        drafted: Mapping[int, list[Token]],
    ) -> None:
        """Append each plan's further drafts to `drafted`, one a step, each from the one before."""
        for step in range(max((plan.count for plan in plans.values()), default=0) - 1):
            runs = [
                _Run(index, plan.end + step, plan.end + step + 1, 1)
                for index, plan in plans.items()
                if plan.count > step + 1
            ]
            for call in self._calls(plans, runs, model.spec):
                tokens = gather([drafted[run.index][-1] for run in call], self._device)
                self._forward(model, tokens, call, plans, drafted)

    def _calls(
        self, plans: Mapping[int, _Plan], runs: Sequence[_Run], limits: engine.decoder.Spec
    ) -> Iterator[list[_Run]]:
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
                head, rest = run.split(min(run.stop, run.start + (1 if prompts == 0 else rows)))
                slots = self._slots(plans[run.index].request, head)
                if not written.isdisjoint(slots):
                    later.append(run)
                    continue
                written |= slots
                rows -= head.stop - head.start
                if prompts is not None and head.stop - head.start > 1:
                    prompts -= 1
                call.append(head)
                if rest.start < rest.stop:
                    later.append(rest)
            pending.extendleft(reversed(later))
            yield call

    def _slots(self, request: DraftRequest, run: _Run) -> set[tuple[int, int]]:
        """The position of each cache, counted across its blocks, that `run` writes."""
        return {
            (cache, table[position // size] * size + position % size)
            for cache, (table, size) in enumerate(zip(request.blocks, self._sizes, strict=True))
            for position in range(run.start, run.stop)
        }

    def _forward(
        self,
        model: engine.CausalLM[engine.device.Dram],
        tokens: engine.Tensor[engine.device.Dram],
        call: Sequence[_Run],
        plans: Mapping[int, _Plan],
        drafted: Mapping[int, list[Token]],
    ) -> None:
        """Submit `call`, whose output rows are the next drafts of its plans."""
        sequences = []
        for run in call:
            length = run.stop - run.start
            keep = engine.decoder.Keep.Range(length - run.kept, length)
            pages = _pages_through(plans[run.index].request.blocks, self._sizes, run.stop)
            sequences.append((length, run.start, pages, keep, None))
        metadata = prepare_paged(model, self._device, sequences, self._caches)
        output = model.forward(
            self._device, engine.decoder.Input.ids(tokens), metadata, self._caches
        )
        selecting = (run.index for run in call for _ in range(run.kept))
        for row, index in enumerate(selecting):
            drafted[index].append(Token(output, row))
