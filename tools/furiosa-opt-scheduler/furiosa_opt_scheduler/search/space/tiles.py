from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import TYPE_CHECKING

from ...cost.fabric import simulate_fluid
from ...cost.visa_fold import MAX_REPLAY_EVENTS
from ...ir import mapping as mp
from ...ir import work
from ...ir.plan import Decided, Layout, Loop, Plan, PlanError, Tensor, Undecided
from ...ir.work import Engine, MemorySpace
from ...machine import Duration, Interval, Machine
from ...result import Err
from .choices import Choices
from .domain import Timing, ticks
from .legality import Limits, Placement
from .period import replay
from .pipeline import Pipeline
from .projection import project
from .resources import Candidate, Demand, Resources

if TYPE_CHECKING:
    from .sequence import Frontier

__all__ = ["Block", "blocks", "Table"]


@dataclass(frozen=True, slots=True)
class Block:
    loop: Loop[Decided]
    rows: tuple[Candidate, ...]
    tensors: dict[str, Tensor[Decided]]
    timing: Timing
    resources: Resources

    @property
    def cost(self) -> int:
        return ticks(self.timing.us)

    @property
    def bound(self) -> int:
        return int(max(*self.resources[:6], self.resources.ve) * 1e6)


@dataclass(frozen=True, slots=True)
class Table:
    groups: tuple[tuple[Block, ...], ...]
    bindings: tuple[tuple[dict[str, int], ...], ...]

    @classmethod
    def of(cls, source: Plan[Undecided]) -> Table:
        limits = Limits(Machine(chips=source.chips))
        groups = tuple(tuple(blocks(source, loop, limits)) for loop in source.loops)
        for loop, group in zip(source.loops, groups, strict=True):
            if not group:
                raise PlanError(f"{loop.id}: no legal tiled assignment")
        shared = {t.id for t in source.tensors if sum(t.id in g[0].tensors for g in groups) > 1}
        labels: dict[str, dict[Layout, int]] = {}

        def bind(block: Block) -> dict[str, int]:
            result: dict[str, int] = {}
            for name in sorted(shared.intersection(block.tensors)):
                options = labels.setdefault(name, {})
                space = block.tensors[name].space
                assert space is not None
                result[name] = options.setdefault(space, len(options))
            return result

        return cls(groups, tuple(tuple(map(bind, group)) for group in groups))


def blocks(
    source: Plan[Undecided],
    loop: Loop[Undecided],
    limits: Limits,
    combine: Frontier | None = None,
    ceiling: Callable[[], int] | None = None,
) -> Iterator[Block]:
    ops = [op for op in source.ops if op.loop == loop.id]
    stages = {op.stage or loop.id for op in ops}
    if len(stages) != 1:
        raise PlanError(f"{loop.id}: loop must belong to one stage")
    (stage,) = stages
    names = {name for op in ops for name in (*op.inputs, *op.outputs)}
    tensors = [t for t in source.tensors if t.id in names]
    shared = names & {n for o in source.ops if o.loop != loop.id for n in (*o.inputs, *o.outputs)}
    extents: dict[str, int] = {}
    for tensor in tensors:
        for axis, size in tensor.axes.items():
            if axis in loop.sizes and extents.setdefault(axis, size) != size:
                raise PlanError(f"{loop.id}: inconsistent extent for {axis}")
    if extents.keys() != loop.sizes.keys():
        raise PlanError(f"{loop.id}: unbound tile axis")
    domains = [((fixed,) if (fixed := loop.tile[a]) else sizes) for a, sizes in loop.sizes.items()]
    incumbent = 1 << 60

    def cutoff() -> int:
        return min(incumbent, ceiling()) if ceiling else incumbent

    for sizes in product(*domains):
        tile = dict(zip(loop.sizes, sizes, strict=True))
        counts = {a: (n + tile[a] - 1) // tile[a] for a, n in extents.items()}
        outer = prod(c for a, c in counts.items() if a != loop.axis and a not in loop.pack)
        if loop.pack:
            volume = prod(extents[a] for a in loop.pack)
            unit = prod(tile[a] for a in loop.pack)
            outer *= (volume + unit - 1) // unit
        places: dict[str, tuple[Placement, ...]] = {}
        full: dict[tuple[str, Layout], Layout] = {}
        window = {n for op in ops if op.phase == "window" for n in (*op.inputs, *op.outputs)}
        batch = 1
        for axis, size in loop.step.items():
            n = tile.get(axis) or next((t.axes[axis] for t in tensors if axis in t.axes), 0)
            if not n:
                raise PlanError(f"{loop.id}: unknown step axis {axis}")
            if n % size:
                batch = 0
                break
            batch *= n // size
        if not batch:
            continue
        for t in tensors:
            shape = tile if t.id in window else tile | loop.step
            axes = {a: shape.get(a, n) for a, n in t.axes.items()}
            local = t.model_copy(update={"axes": axes})
            if t.id in shared and t.memory != MemorySpace.HBM:
                raise PlanError(f"{t.id}: loop boundaries require HBM storage")
            if t.memory == MemorySpace.HBM:
                projected: list[Placement] = []
                for p in limits.options(t):
                    if placement := project(p, local, limits):
                        full[t.id, placement.space] = p.space
                        projected.append(placement)
                places[t.id] = tuple(projected)
            else:
                places[t.id] = limits.options(local)
            if not places[t.id]:
                break
        if len(places) != len(tensors) or not all(places.values()):
            continue
        groups: list[tuple[Candidate, ...]] = []
        for i, op in enumerate(ops):
            if not (group := tuple(Choices(limits, op, i).generate(places, combine is None))):
                break
            groups.append(group)
        if len(groups) != len(ops):
            continue
        modes = (
            (loop.boundary,)
            if loop.boundary
            else ("Drain", "Pipeline")
            if outer > 1
            else ("Drain",)
        )
        variants = [
            Loop[Decided].model_validate(loop.model_dump() | {"tile": tile, "boundary": mode})
            for mode in modes
        ]
        prices: dict[
            tuple[work.Memory, tuple[tuple[mp.Mapping | None, tuple[work.Item, ...]], ...]],
            list[tuple[Timing, Resources]],
        ] = {}
        demand = Demand(
            {r.items: r.service(limits.machine) for group in groups for r in group}
            if ceiling
            else {},
            counts[loop.axis] * loop.repeat,
            outer,
            loop.boundary,
        )
        if ceiling and combine and demand.bound(groups) >= ceiling():
            combine.counts["bounded"] += 1
            continue
        tiles = counts[loop.axis] if loop.repeat > 1 else 1
        trips = demand.trips * batch
        base = Pipeline(tuple(g[0] for g in groups), trips, limits, batch, tiles=tiles)
        scheduled = (
            combine.schedules(base, groups, demand, cutoff)
            if combine and not loop.clock
            else replay(base, groups, loop.clock)
        )
        for pipeline, memory in scheduled:
            key = memory, tuple((r.op.sequence, r.items) for r in pipeline.rows)
            if not combine and key in prices:
                costs = prices[key]
            else:
                costs = Replay(pipeline, memory, outer, stage, variants).costs()
                if not combine:
                    prices[key] = costs
            layout = {p.tensor.id: p for row in pipeline.rows for p in (*row.inputs, *row.outputs)}
            decided = {
                t.id: Tensor[Decided](
                    id=t.id,
                    axes=t.axes,
                    dtype=t.dtype,
                    memory=layout[t.id].memory,
                    space=full.get((t.id, layout[t.id].space), layout[t.id].space),
                )
                for t in tensors
            }
            for variant, (timing, resources) in zip(variants, costs, strict=True):
                chosen = variant.model_copy(update={"clock": pipeline.clock})
                block = Block(chosen, pipeline.rows, decided, timing, resources)
                if combine and not shared:
                    incumbent = min(incumbent, block.cost)
                yield block


@dataclass(frozen=True, slots=True)
class Replay:
    pipeline: Pipeline
    memory: work.Memory
    outer: int
    stage: str
    variants: list[Loop[Decided]]

    def costs(self) -> list[tuple[Timing, Resources]]:
        return [self.price(v) for v in self.variants]

    def price(self, loop: Loop[Decided]) -> tuple[Timing, Resources]:
        limits = self.pipeline.limits
        groups = self.outer if loop.boundary == "Pipeline" else 1
        sample = min(groups, 4)
        while True:
            graph, priorities = self.pipeline.graph(self.memory, sample)
            result = simulate_fluid(graph, limits.machine, priorities)
            if isinstance(result, Err):
                raise PlanError(result.error.reason)
            spans, total = result.value
            size = len(spans) // sample
            if sample == groups or not size:
                break

            # Only fold interior groups whose entire start/end traces translate at both rates.
            middle = (sample - 2) * size
            a, b = spans[middle - size].start, spans[middle].start
            lo = b.lower.microseconds - a.lower.microseconds
            hi = b.upper.microseconds - a.upper.microseconds
            if min(lo, hi) >= 0 and all(
                ticks(y.lower.microseconds - x.lower.microseconds - lo) == 0
                and ticks(y.upper.microseconds - x.upper.microseconds - hi) == 0
                for left, right in zip(
                    spans[middle - size : middle], spans[middle : middle + size], strict=True
                )
                for x, y in ((left.start, right.start), (left.end, right.end))
            ):
                fast = total.lower + Duration(lo) * (groups - sample)
                slow = total.upper + Duration(hi) * (groups - sample)
                total = Interval(min(fast, slow), max(fast, slow))
                break
            # Past the folding budget, replay the finite launch once instead of sampling again.
            sample = groups if 2 * sample * size > MAX_REPLAY_EVENTS else min(groups, 2 * sample)
        total *= self.outer // groups
        busy = dict.fromkeys(Engine, 0.0)
        for span in spans:
            busy[span.engine] += (span.end.midpoint - span.start.midpoint).microseconds
        mem = self.memory
        ppn = max(limits.pages(mem.dm), limits.pages(mem.slice_dm * limits.machine.chip.slices))
        timing = Timing(
            us=total.midpoint.microseconds,
            fast_us=total.lower.microseconds,
            slow_us=total.upper.microseconds,
            peak_dm=mem.dm,
            vrf_per_slice=mem.vrf,
            peak_ppn=ppn,
            bottleneck=max(busy, key=busy.__getitem__),
            stages={self.stage: total.midpoint.microseconds},
            events=size * self.outer,
        )
        items = tuple(e.item for e in graph.events[:size])
        return timing, Resources.measure(items, limits.machine, self.memory.dm).repeat(self.outer)
