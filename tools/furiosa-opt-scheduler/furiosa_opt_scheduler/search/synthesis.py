from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, prod

from ..cost.logical import Floor
from ..ir.fusion import variants
from ..ir.graph import Graph, Order
from ..ir.plan import Decided, Factors, Kind, Partition, Plan, Tensor, Undecided
from ..ir.work import MemorySpace as Mem
from ..machine import Machine
from ..optimization.csp.benders import SearchError
from .certificate import Certificate, serial
from .space.legality import DM_ALIGNMENT_BYTES, Limits
from .space.projection import Projection, splits
from .space.sequence import Frontier
from .space.tiles import Block, blocks
from .space.topology import Region
from .space.transitions import Boundary, Path

__all__ = ["synthesize", "Memo", "cuts"]
Key = tuple[str, ...]
Memo = dict[tuple[Key, str, tuple[int, ...], int], Block | int]


def cuts(graph: Graph, order: Order) -> list[frozenset[str]]:
    writer = {n: o.id for o in order for n in o.outputs}
    states: set[frozenset[str]] = {frozenset()}
    for op in order:
        deps = {writer[n] for n in op.inputs if n in writer}
        states.update([s | {op.id} for s in states if deps <= s])
    for axis, updates in graph.carries.items():
        group = Region.members(order, axis, updates)
        states = {s for s in states if not s & group or group <= s}
    return sorted(states, key=lambda s: (len(s), sorted(s)))


@dataclass(frozen=True, slots=True)
class Search:
    graph: Graph
    point: Factors
    limits: Limits
    split: Factors
    memo: Memo = field(default_factory=dict)
    frontier: Frontier = field(default_factory=Frontier)

    def price(self, region: Region, budget: int) -> Block | None:
        best: Block | None = None
        chip = self.limits.machine.chip
        floor = Floor.of(region.plan)
        tensors = {t.id: t for t in region.plan.tensors}
        fp8 = all(
            tensors[o.inputs[0]].dtype.bits <= 8 for o in region.plan.ops if o.kind == Kind.CONTRACT
        )
        tu = chip.cluster.pe.tu
        names = tuple(o.id for o in region.plan.ops)
        reusable = (
            bool(self.point)
            and self.graph.chips == 1
            and self.point.keys() <= region.common
            and all(
                not t.space and (t.memory != Mem.HBM or t.volume % DM_ALIGNMENT_BYTES == 0)
                for t in region.plan.tensors
            )
        )

        def ceiling() -> int:
            return best.cost if best else budget

        for loop in region.tiles(self.graph.extents, next(iter(self.split), None)):
            dims = {a: n for t in region.plan.tensors for a, n in t.axes.items()}
            counts = {a: ceil(dims[a] / n) for a, n in loop.tile.items() if n}
            signature = (
                names,
                loop.axis,
                tuple(n for n in loop.tile.values() if n),
                prod(counts.values()),
            )
            if reusable and signature in self.memo:
                cached = self.memo[signature]
                if isinstance(cached, Block):
                    if cached.cost < ceiling():
                        best = cached
                    continue
                if cached >= ceiling():
                    continue
            trips = counts[loop.axis]
            outer = prod(counts.values()) // trips
            traffic = 0.0
            for t in tensors.values():
                if t.memory != Mem.HBM or not any(
                    o.kind != Kind.TRANSFER
                    and t.id in (*o.inputs, *o.outputs)
                    and not (o.kind == Kind.GATHER and t.id == o.inputs[0])
                    for o in region.plan.ops
                ):
                    continue
                size = t.dtype.byte_size(prod(loop.tile.get(a) or n for a, n in t.axes.items()))
                repeat = outer * (trips if loop.axis in t.axes or loop.repeat > 1 else 1)
                traffic += repeat * (
                    chip.dma.launch.interval.lower.microseconds
                    + size * 1e6 / (chip.hbm.peak * self.graph.chips)
                )
            padded = prod(
                n * counts[a] / dims[a] for a, n in loop.tile.items() if n and a in region.common
            )
            array = floor.array_us * padded * (1 + 1 / (1 - chip.clock_tolerance)) / 2
            vector = floor.vector_us * padded
            for op in region.plan.ops:
                repeat = outer * (
                    trips if any(loop.axis in tensors[n].axes for n in op.inputs) else 1
                )
                if op.kind == Kind.CONTRACT:
                    array += repeat * tu.dpe.launch.interval.lower.microseconds
                elif op.kind not in (Kind.VIEW, Kind.TRANSFER, Kind.GATHER):
                    vector += repeat * tu.ve.reduction_latency.interval.lower.microseconds
            bound = max(
                traffic,
                array + vector if fp8 else max(array, vector),
            )
            if int(bound * loop.repeat * 1e6) >= ceiling():
                self.frontier.counts["bounded"] += 1
                continue
            seen: set[str] = set()
            initial = best
            for plan in (
                p
                for stage in region.stages(loop)
                for p in Projection(stage, self.limits, region.common, self.split).layouts()
            ):
                key = plan.model_dump_json()
                if key in seen:
                    continue
                seen.add(key)
                for b in blocks(plan, loop, self.limits, self.frontier, ceiling):
                    self.frontier.counts["replayed"] += 1
                    if b.cost < ceiling():
                        best = b
                        if region.scan:
                            return best
            if reusable:
                self.memo[signature] = best if best and best is not initial else ceiling()
        return best

    def winner(self, incumbent: int) -> list[Block]:
        source = self.graph.bind(self.point)
        if self.graph.scan:
            region = Region.cut(self.graph, source.ops, self.limits, self.point)
            if region and (block := self.price(region, incumbent)):
                return [block]
            return []
        ordered = cuts(self.graph, source.ops)
        empty, full = ordered[0], ordered[-1]
        future = {s: {n for o in source.ops if o.id not in s for n in o.inputs} for s in ordered}
        tensors = {t.id: t for t in source.tensors}

        def compulsory(done: frozenset[str]) -> int:
            ops = tuple(o for o in source.ops if o.id not in done)
            floor = Floor.of(source.model_copy(update={"ops": ops}))
            if any(o.kind == Kind.CONTRACT and tensors[o.inputs[0]].dtype.bits > 8 for o in ops):
                return int(floor.us * 1e6)
            clock = self.limits.machine.chip.clock_tolerance
            array = floor.array_us * (1 + 1 / (1 - clock)) / 2
            return int(max(floor.hbm_us, array + floor.vector_us) * 1e6)

        lower = {s: compulsory(s) for s in ordered}
        states: dict[frozenset[str], dict[Boundary, Path]] = {s: {} for s in ordered}
        states[empty][frozenset()] = Path(0, [], {})
        prices: dict[Key, dict[str | None, Block | int]] = {}
        for start in ordered:
            if not states[start]:
                continue
            prefix = min(p.cost for p in states[start].values())
            for end in reversed(ordered):
                if not start < end:
                    continue
                budget = incumbent - prefix - lower[end]
                if states[end] and self.graph.chips == 1:
                    budget = min(budget, min(p.cost for p in states[end].values()) - prefix)
                names = end - start
                members = tuple(o for o in source.ops if o.id in names)
                if int(Floor.of(source.model_copy(update={"ops": members})).us * 1e6) >= budget:
                    self.frontier.counts["cut_bound"] += 1
                    continue
                region = Region.cut(self.graph, members, self.limits, self.point)
                if not region:
                    continue
                floor = int(Floor.of(region.plan).us * 1e6)
                cache = prices.setdefault(tuple(o.id for o in members), {})
                for split in splits(self.graph, self.point, region.plan):
                    axis = next(iter(split), None)
                    budget = min(budget, incumbent - prefix - lower[end])
                    cached = cache.get(axis, 0)
                    if floor >= budget or isinstance(cached, int) and cached >= budget:
                        self.frontier.counts["cut_bound"] += 1
                        continue
                    if isinstance(cached, Block):
                        block = cached
                    else:
                        block = replace(self, split=split).price(region, budget)
                        cache[axis] = block or budget
                        if not block:
                            continue
                    bound = {
                        n: t.space
                        for n, t in block.tensors.items()
                        if t.memory == Mem.HBM and t.space
                    }
                    for live, path in states[start].items():
                        current = dict(live) | bound
                        at = frozenset((n, v) for n, v in current.items() if n in future[end])
                        previous = states[end].get(at)
                        limit = incumbent - lower[end]
                        if previous:
                            limit = min(limit, previous.cost)
                        if path.cost + block.cost >= limit:
                            self.frontier.counts["cut_dominated"] += 1
                            continue
                        step = path.connect(live, block, self.limits)
                        if step and step.cost < limit:
                            states[end][at] = step
                            if end == full:
                                incumbent = step.cost
        return states[full][frozenset()].blocks if states[full] else []


def synthesize(graph: Graph, point: Factors, memo: Memo | None = None) -> Certificate:
    limits = Limits(Machine(chips=graph.chips))
    frontier = Frontier()
    selected: list[Block] = []
    winner = graph
    for candidate in variants(graph):
        frontier.counts["variants"] += 1
        cache = memo if candidate is graph and memo is not None else {}
        for split in splits(candidate, point) if candidate.scan else ({},):
            search = Search(candidate, point, limits, split, cache, frontier)
            if path := search.winner(sum(b.cost for b in selected) or 1 << 60):
                selected, winner = path, candidate
    if not selected:
        raise SearchError("no feasible graph partition")
    tensors: dict[str, Tensor[Decided]] = {}
    for b in selected:
        for name, t in b.tensors.items():
            if any(t.axes[a] != point[a] for a in t.axes.keys() & point.keys()):
                axes = {a: point.get(a, n) for a, n in t.axes.items()}
                space = limits.partition(axes, Partition()) if t.memory == Mem.HBM else t.space
                t = t.model_copy(update={"axes": axes, "space": space})
            if tensors.setdefault(name, t) != t:
                raise SearchError(f"{name}: inconsistent boundary layout")
    plan = Plan[Decided](
        chips=graph.chips,
        tensors=tuple(tensors.values()),
        ops=tuple(r.op for b in selected for r in b.rows),
        loops=tuple(b.loop for b in selected),
    )
    fixed = Plan[Undecided].model_validate_json(plan.model_dump_json())
    floor = Floor.of(winner.bind(point), graph.scan.count if graph.scan else 1)
    result = serial(fixed, (0,) * len(selected), floor)
    if result.proof.upper_us != sum(b.cost for b in selected) / 1e6:
        raise SearchError("selected price differs from fixed replay")
    return result.model_copy(update={"counts": dict(frontier.counts)})
