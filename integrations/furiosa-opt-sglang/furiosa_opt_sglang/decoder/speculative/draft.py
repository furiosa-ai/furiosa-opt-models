"""Draft tokens with a causal language model whose caches the target's block tables address.

- `DraftSession` owns the draft caches, and the leading tokens of each request it holds there.
- Without a mask token the model drafts each position after the first from the draft before it. With
  one it reads the mask there instead, in the calls that append the known tokens, so that one
  step's drafts are the outputs of one forward of the known tokens and the masks.
- `draft_placement` and the `validate_draft_*` functions refuse a draft model that cannot share the
  target's chips, token IDs or block tables.

Intentionally duplicated with `furiosa_opt_vllm.decoder.speculative.draft`: request prefix
tracking, block-table sharing and multi-step drafting are framework-side scheduling rather than
stateless `furiosa_opt_models` compute, and the two plugins ship as independent wheels without a
third shared package. Keep both copies in sync.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, final

import furiosa_opt_models as engine
from furiosa_opt_models.decoder_calls import prepare_paged
from furiosa_opt_sglang.decoder.inputs import Token, gather, read, upload

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence


def draft_placement(
    target: engine.Placement, requested: engine.Placement | None, parallelism: int
) -> engine.Placement:
    """Where a draft model on `parallelism` chips runs: on the target's chips, by default or for
    its own placement, or on disjoint ones; partial overlap is refused."""
    if requested is None or requested == target:
        return target
    if len(requested.chips) != parallelism:
        raise ValueError(
            f"draft placement must provide {parallelism} chips; got {len(requested.chips)}"
        )
    if set(requested.chips) & set(target.chips):
        raise ValueError(f"draft placement {requested!r} overlaps target placement {target!r}")
    return requested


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
    tokens: Sequence[int]
    blocks: tuple[tuple[int, ...], ...]
    drafts: int

    def __post_init__(self) -> None:
        if self.drafts < 0:
            raise ValueError("draft count must be nonnegative")
        if len(self.tokens) < 1:
            raise ValueError("a draft request must contain at least one known token")


@dataclass(frozen=True, slots=True)
class _Plan:
    """The `count` drafts of the request at `index`, once its tokens from `start` on are cached."""

    index: int
    request: DraftRequest
    start: int
    count: int

    @property
    def end(self) -> int:
        return len(self.request.tokens)


@dataclass(frozen=True, slots=True)
class _Run:
    """The positions `start:stop` of `plan` in one call."""

    plan: _Plan
    start: int
    stop: int

    def slots(self, sizes: Sequence[int]) -> set[tuple[int, int]]:
        """The slots this run writes in each cache, whose blocks hold `sizes` positions."""
        return {
            (cache, table[position // size] * size + position % size)
            for cache, (table, size) in enumerate(zip(self.plan.request.blocks, sizes, strict=True))
            for position in range(self.start, self.stop)
        }


def _calls(
    runs: Sequence[_Run], sizes: Sequence[int], limits: engine.decoder.Spec
) -> Iterator[list[_Run]]:
    """`runs` split into the calls that `limits` allows, in order: within its rows and prompt
    slots, and each cache slot written once a call, as requests sharing a prefix block would not."""
    pending = deque(runs)
    while pending:
        rows, prompts = limits.rows, limits.prompt_slots
        written: set[tuple[int, int]] = set()
        call: list[_Run] = []
        later: list[_Run] = []
        while pending and rows:
            run = pending.popleft()
            stop = min(run.stop, run.start + (1 if prompts == 0 else rows))
            fitting = replace(run, stop=stop)
            if not written.isdisjoint(slots := fitting.slots(sizes)):
                later.append(run)
                continue
            written |= slots
            length = stop - run.start
            rows -= length
            if length > 1 and prompts is not None:
                prompts -= 1
            call.append(fitting)
            if stop < run.stop:
                later.append(replace(run, start=stop))
        pending.extendleft(reversed(later))
        yield call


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
        for plan in plans:
            self.retire(plan.request.sequence)
        drafted: dict[int, list[Token]] = {plan.index: [] for plan in plans}
        self._append(plans, model, drafted)
        if self._mask is None:
            self._extend(plans, model, drafted)
        proposed = read(drafted, self._device)
        # Mask rows fill the drafted positions, so only the known tokens outlive their step.
        self._held |= {
            plan.request.sequence: plan.end + (plan.count - 1 if self._mask is None else 0)
            for plan in plans
        }
        return [proposed.get(index, []) for index in range(len(requests))]

    def retire(self, sequence: str) -> None:
        """Forget a prefix before its request ID, tokens or blocks are reused."""
        _ = self._held.pop(sequence, None)

    def retain(self, sequences: Sequence[str]) -> None:
        """Keep prefixes only for `sequences`; SGLang tells no proposer that a request finished."""
        self._held = {key: self._held[key] for key in sequences if key in self._held}

    def reset(self) -> None:
        """Forget every prefix, whose cache contents no longer count."""
        self._held.clear()

    def _plan(self, requests: Sequence[DraftRequest], window: int) -> list[_Plan]:
        if len({request.sequence for request in requests}) != len(requests):
            raise ValueError("a drafting batch must contain each sequence at most once")
        plans: list[_Plan] = []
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
                plans.append(_Plan(index, request, start, count))
        return plans

    def _append(
        self,
        plans: Sequence[_Plan],
        model: engine.CausalLM[engine.device.Dram],
        drafted: Mapping[int, list[Token]],
    ) -> None:
        """Write each plan's known tokens, and its masks after them, and add the drafts that those
        rows select to `drafted`."""
        runs = [
            _Run(plan, plan.start, plan.end + (0 if self._mask is None else plan.count - 1))
            for plan in plans
        ]
        for call in _calls(runs, self._sizes, model.spec):
            ids: list[int] = []
            kept: list[tuple[_Run, int]] = []
            for run in call:
                ids += map(int, run.plan.request.tokens[run.start : run.stop])
                if self._mask is not None:
                    ids += [self._mask] * (run.stop - max(run.start, run.plan.end))
                # The last known row selects the first draft, and each mask row one more.
                kept.append((run, max(0, run.stop - max(run.start, run.plan.end - 1))))
            self._forward(model, upload(ids, self._vocabulary, self._device), kept, drafted)

    def _extend(
        self,
        plans: Sequence[_Plan],
        model: engine.CausalLM[engine.device.Dram],
        drafted: Mapping[int, list[Token]],
    ) -> None:
        """Append each plan's further drafts to `drafted`, one a step, each from the one before."""
        for step in range(1, max((plan.count for plan in plans), default=0)):
            runs = [
                _Run(plan, plan.end + step - 1, plan.end + step)
                for plan in plans
                if plan.count > step
            ]
            for call in _calls(runs, self._sizes, model.spec):
                tokens = gather([drafted[run.plan.index][-1] for run in call], self._device)
                self._forward(model, tokens, [(run, 1) for run in call], drafted)

    def _forward(
        self,
        model: engine.CausalLM[engine.device.Dram],
        tokens: engine.Tensor[engine.device.Dram],
        kept: Sequence[tuple[_Run, int]],
        drafted: Mapping[int, list[Token]],
    ) -> None:
        """Submit one call of the runs in `kept`, whose last rows are their plans' next drafts."""
        sequences = []
        for run, kept_rows in kept:
            length = run.stop - run.start
            keep = engine.decoder.Keep.Range(length - kept_rows, length)
            pages = _pages_through(run.plan.request.blocks, self._sizes, run.stop)
            sequences.append((length, run.start, pages, keep, None))
        metadata = prepare_paged(model, self._device, sequences, self._caches)
        output = model.forward(
            self._device, engine.decoder.Input.ids(tokens), metadata, self._caches
        )
        selected = (run.plan.index for run, rows in kept for _ in range(rows))
        for row, index in enumerate(selected):
            drafted[index].append(Token(output, row))
