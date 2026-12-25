from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import prod

from ...cost.fabric import simulate_fluid
from ...ir import mapping as mp
from ...ir import work
from ...ir.plan import Decided, Layout, Loop, Plan, PlanError, Tensor, Undecided
from ...ir.work import Engine, MemorySpace
from ...machine import Machine
from ...result import Err
from .choices import Choices
from .domain import Timing, ticks
from .legality import Limits, Placement
from .pipeline import Pipeline
from .resources import Candidate, Resources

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


def blocks(source: Plan[Undecided], loop: Loop[Undecided], limits: Limits) -> Iterator[Block]:
    def compatible(
        groups: list[tuple[Candidate, ...]], assigned: dict[str, Placement]
    ) -> Iterator[tuple[Candidate, ...]]:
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
        fixed = Loop[Decided].model_validate(loop.model_copy(update={"tile": tile}).model_dump())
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
                    space = p.space
                    for a, n in axes.items():
                        if n != t.axes[a]:
                            space = Layout.model_validate(
                                {
                                    k: getattr(space, k).rescale(a, t.axes[a], n)
                                    for k in Layout.model_fields
                                }
                            )
                    placement = Placement(local, p.memory, space)
                    if limits.is_legal(placement):
                        full[t.id, space] = p.space
                        projected.append(placement)
                places[t.id] = tuple(projected)
            else:
                places[t.id] = limits.options(local)
        if not all(places.values()):
            continue
        groups = [tuple(Choices(limits, op, i).generate(places)) for i, op in enumerate(ops)]
        if not all(groups):
            continue
        prices: dict[
            tuple[work.Memory, tuple[tuple[mp.Mapping | None, tuple[work.Item, ...]], ...]],
            tuple[Timing, Resources],
        ] = {}
        for rows in compatible(groups, {}):
            pipeline = Pipeline(rows, counts[loop.axis] * batch, limits, batch)
            memory = pipeline.memory()
            if memory is None:
                continue
            key = memory, tuple((r.op.sequence, r.items) for r in rows)
            if key in prices:
                timing, resources = prices[key]
            else:
                graph, priorities = pipeline.graph(memory)
                result = simulate_fluid(graph, limits.machine, priorities)
                if isinstance(result, Err):
                    raise PlanError(result.error.reason)
                spans, interval = result.value
                total = interval * outer
                busy = dict.fromkeys(Engine, 0.0)
                for span in spans:
                    busy[span.engine] += (span.end.midpoint - span.start.midpoint).microseconds
                timing = Timing(
                    us=total.midpoint.microseconds,
                    fast_us=total.lower.microseconds,
                    slow_us=total.upper.microseconds,
                    peak_dm=graph.memory.dm,
                    peak_ppn=max(
                        limits.pages(graph.memory.dm),
                        limits.pages(graph.memory.slice_dm * limits.machine.chip.slices),
                    ),
                    bottleneck=max(busy, key=busy.__getitem__),
                    stages={stage: total.midpoint.microseconds},
                    events=len(spans) * outer,
                )
                items = tuple(e.item for e in graph.events)
                resources = Resources.measure(items, limits.machine, graph.memory.dm).repeat(outer)
                prices[key] = timing, resources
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
            yield Block(fixed, rows, decided, timing, resources)
