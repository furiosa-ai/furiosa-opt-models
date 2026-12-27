"""Greedy drafts of a causal model on a cache of its own, which vLLM's block tables address.

- `DraftSession` owns that cache and the leading tokens of each request it holds there.
- Without a mask token each draft is the input of the next call; with one, the drafts after the
  first read the mask in the calls that append the known tokens.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import furiosa_opt_models as engine
from furiosa_opt_vllm.device import gather, read, upload

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray

    from furiosa_opt_vllm.decoder import Root
    from furiosa_opt_vllm.device import Token


@dataclass(frozen=True, slots=True, eq=False)
class DraftRequest:
    """A request's known tokens, at least one, its block table of each cache group, and how many
    drafts it asks for."""

    sequence: str
    tokens: NDArray[np.int32]
    blocks: tuple[tuple[int, ...], ...]
    drafts: int


@dataclass(frozen=True, slots=True, eq=False)
class _Plan:
    """A request's `count` drafts, once its tokens from `start` on are in the cache."""

    request: DraftRequest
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


@final
class DraftSession:
    """A draft cache, and the known-token prefix each request has written into it.

    A request retires before its tokens or blocks are replaced.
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
        _ = _block_sizes(cache, "draft")
        self._spec = cache
        self._device = device
        self._vocabulary = vocabulary
        self._mask = mask
        self._cache = engine.decoder.Cache(cache, device, blocks)
        self._held: dict[str, int] = {}

    def retire(self, sequence: str) -> None:
        """Forget a prefix before its request ID, tokens or blocks are reused."""
        _ = self._held.pop(sequence, None)

    def reset(self) -> None:
        """Forget every prefix, whose cache contents no longer count."""
        self._held.clear()

    def propose(
        self, model: engine.CausalLM[engine.device.Dram], requests: Sequence[DraftRequest]
    ) -> list[list[int]]:
        """Each request's drafts by `model` in input order, bounded by its blocks and the model's
        window."""
        if model.spec.limits.cache != self._spec:
            raise ValueError("the draft model's cache differs from the session's")
        plans = self._plan(requests, model.spec.limits.window)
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

    def _plan(self, requests: Sequence[DraftRequest], window: int) -> dict[int, _Plan]:
        plans: dict[int, _Plan] = {}
        for index, request in enumerate(requests):
            capacity = min(
                window,
                *(
                    len(table) * self._spec.pools[group.pool].block
                    for table, group in zip(request.blocks, self._spec.groups, strict=True)
                ),
            )
            # The last known row yields the first draft without another cache slot. That row always
            # runs again, because rejection may have replaced the draft it held.
            count = min(request.drafts, capacity - len(request.tokens) + 1)
            if count > 0:
                start = min(self._held.get(request.sequence, 0), len(request.tokens) - 1)
                plans[index] = _Plan(request, start, count)
        return plans

    def _calls(
        self, plans: Mapping[int, _Plan], runs: Sequence[_Run], limits: engine.decoder.Limits
    ) -> Iterator[tuple[_Run, ...]]:
        """`runs` split into the calls that `limits` allows, in order: within its rows and prompt
        slots, and each cache slot written once a call, as requests sharing a prefix block would
        not."""
        blocks = [self._spec.pools[group.pool].block for group in self._spec.groups]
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
        for call in self._calls(plans, runs, model.spec.limits):
            ids: list[int] = []
            sequences: list[engine.decoder.Sequence] = []
            kept: list[int] = []
            for run in call:
                plan, stop = plans[run.index], run.start + run.length
                known = plan.request.tokens[run.start : stop].tolist()
                ids += known
                if self._mask is not None:
                    ids += [self._mask] * (run.length - len(known))
                # The last known row selects the first draft, and each mask row one more.
                rows = max(0, stop - max(run.start, plan.end - 1))
                sequences.append(_sequence(plan, run, range(run.length - rows, run.length)))
                kept += [run.index] * rows
            tokens = upload(ids, self._vocabulary, self._device)
            batch = engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences)
            output = model.forward(self._device, self._cache, batch)
            for row, index in enumerate(kept):
                drafted[index].append((output, row))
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
            for call in self._calls(plans, runs, model.spec.limits):
                tokens = gather([drafted[run.index][-1] for run in call], self._device)
                sequences = [
                    _sequence(plans[run.index], run, engine.decoder.Keep.LAST) for run in call
                ]
                batch = engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences)
                output = model.forward(self._device, self._cache, batch)
                for row, run in enumerate(call):
                    drafted[run.index].append((output, row))


def _sequence(plan: _Plan, run: _Run, keep: engine.decoder.Keep | range) -> engine.decoder.Sequence:
    slots = [engine.decoder.Slot.paged(table) for table in plan.request.blocks]
    return engine.decoder.Sequence(run.length, engine.decoder.History(run.start, slots), keep)


def _block_sizes(cache: engine.decoder.CacheSpec, role: str) -> list[int]:
    """The block size of each attention group, refusing any other kind of cache."""
    groups = cache.groups
    if not groups or any(not isinstance(group.kind, engine.decoder.Kind.Paged) for group in groups):
        raise ValueError(f"{role} decoder requires paged attention cache groups")
    return [cache.pools[group.pool].block for group in groups]


def validate_draft_decoder(
    target: Root[engine.host.Storage], draft: engine.CausalLM[engine.host.Storage], context: int
) -> None:
    """Require paged caches of the same block sizes, whose block tables both can read, and a draft
    window of `context` positions."""
    wanted = _block_sizes(target.spec.limits.cache, "target")
    blocks = _block_sizes(draft.spec.limits.cache, "draft")
    if blocks != wanted:
        raise ValueError(
            f"target and draft cache group block sizes differ (target {wanted}, draft {blocks})"
        )
    window = draft.spec.limits.window
    if window < context:
        raise ValueError(
            f"draft context window {window} is shorter than required context {context}"
        )
