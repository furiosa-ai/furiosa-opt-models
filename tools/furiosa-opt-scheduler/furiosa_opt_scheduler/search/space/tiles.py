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
from ...ir.plan import Decided, Layout, Loop, Op, Plan, PlanError, Tensor, Undecided
from ...ir.work import Engine, MemorySpace
from ...machine import Duration, Interval, Machine
from ...result import Err
from .choices import Choices
from .domain import Timing, ticks
from .legality import Limits, Placement
from .period import price_batches, schedules
from .pipeline import Pipeline
from .projection import project
from .resources import Candidate, Demand, Resources

if TYPE_CHECKING:
    from .sequence import Frontier, Rows

__all__ = ["Block", "blocks", "Table"]

# Worker processes must resolve the specialized classes by name when unpickling a replay.
ReplayTypes = (Op[Decided], Loop[Decided], Tensor[Undecided])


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
        return int(max(*self.resources[:6], self.resources.ve, self.resources.switch) * 1e6)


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
    def compatible(groups: list[Rows], assigned: dict[str, Placement]) -> Iterator[Rows]:
        if not groups:
            yield ()
            return
        for row in groups[0]:
            chosen = assigned.copy()
            if all(chosen.setdefault(p.tensor.id, p) == p for p in (*row.inputs, *row.outputs)):
                for rest in compatible(groups[1:], chosen):
                    yield (row, *rest)

    ops = [op for op in source.ops if op.loop == loop.id]
    stages = {op.stage or loop.id for op in ops}
    if len(stages) != 1:
        raise PlanError(f"{loop.id}: loop must belong to one stage")
    stage = next(iter(stages))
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
        if not all(places.values()):
            continue
        groups = [
            tuple(Choices(limits, op, i).generate(places, combine is None))
            for i, op in enumerate(ops)
        ]
        if not all(groups):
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
        )
        if ceiling and demand.bound(groups) >= ceiling():
            continue
        tiles = counts[loop.axis] if loop.repeat > 1 else 1
        trips = demand.trips * batch
        base = Pipeline(tuple(g[0] for g in groups), trips, limits, batch, tiles=tiles)
        if combine and base.uniform(groups) and base.memory() is None:
            continue
        choices = combine.sequences(groups) if combine else compatible(groups, {})
        pipes = (Pipeline(rows, trips, limits, batch, tiles=tiles) for rows in choices)
        scheduled = schedules(pipes, loop.clock, combine, demand, ceiling)
        runs = (Replay(p, m, outer, stage, variants) for p, m in scheduled)
        for run, costs in price_batches(runs, combine, prices):
            pipeline = run.pipeline
            rows = pipeline.rows
            layout = {p.tensor.id: p for row in rows for p in (*row.inputs, *row.outputs)}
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
            for fixed, (timing, resources) in zip(variants, costs, strict=True):
                chosen = fixed.model_copy(update={"clock": pipeline.clock})
                yield Block(chosen, rows, decided, timing, resources)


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
            if sample >= MAX_REPLAY_EVENTS // size:
                raise PlanError(f"{loop.id}: boundary did not stabilize within replay budget")
            sample = min(groups, 2 * sample, MAX_REPLAY_EVENTS // size)
        total *= self.outer // groups
        busy = dict.fromkeys(Engine, 0.0)
        for span in spans:
            busy[span.engine] += (span.end.midpoint - span.start.midpoint).microseconds
        timing = Timing(
            us=total.midpoint.microseconds,
            fast_us=total.lower.microseconds,
            slow_us=total.upper.microseconds,
            peak_dm=self.memory.dm,
            vrf_per_slice=self.memory.vrf,
            peak_ppn=max(
                limits.pages(self.memory.dm),
                limits.pages(self.memory.slice_dm * limits.machine.chip.slices),
            ),
            bottleneck=max(busy, key=busy.__getitem__),
            stages={self.stage: total.midpoint.microseconds},
            events=size * self.outer,
        )
        items = tuple(e.item for e in graph.events[:size])
        return timing, Resources.measure(items, limits.machine, self.memory.dm).repeat(self.outer)
