from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, prod
from typing import assert_never

from ..cost.logical import Floor, compulsory
from ..ir.fusion import variants
from ..ir.graph import Graph
from ..ir.plan import Decided, Factors, Kind, Partition, Plan, Tensor, Undecided
from ..ir.work import MemorySpace as Mem
from ..machine import Machine
from ..optimization.csp.benders import SearchError
from .certificate import Certificate, serial
from .partitions import Partitions, cuts
from .space.geometry import Geometry
from .space.legality import DM_ALIGNMENT_BYTES, Limits
from .space.projection import Projection, splits
from .space.sequence import Frontier, Policy
from .space.tiles import Block, blocks
from .space.topology import Region

__all__ = ["synthesize", "Memo", "cuts"]
# Later tiles of a fused region repeat the layout conflict that rejected this many.
ATTEMPTS = 32
Key = tuple[str, ...]
Memo = dict[tuple[Key, str, tuple[int, ...], int], Block | int]


@dataclass(frozen=True, slots=True)
class Search:
    graph: Graph
    point: Factors
    limits: Limits
    split: Factors
    memo: Memo = field(default_factory=dict)
    frontier: Frontier = field(default_factory=Frontier)

    def price(self, region: Region, budget: int) -> Block | None:
        match self.frontier.policy:
            case Policy.CANONICAL:
                return self.canonical(region, budget)
            case Policy.JOINT | Policy.EARLIEST:
                return self.enumerate_tiles(region, budget)
        assert_never(self.frontier.policy)

    def canonical(self, region: Region, budget: int) -> Block | None:
        best: Block | None = None

        def ceiling() -> int:
            return best.cost if best else budget

        geometry = Geometry(region, self.graph.extents, next(iter(self.split), None))
        whole = len(region.plan.ops) == len(self.graph.expand()[1])
        limit = ceiling if not region.carries else None
        shortest: dict[str, int] = {}
        misses = 0
        for estimate in geometry.estimates():
            if estimate.lower >= ceiling():
                self.frontier.counts["bounded"] += 1
                continue
            loop = estimate.loop
            count = ceil(self.graph.extents[loop.axis] / (loop.tile[loop.axis] or 1))
            if (not whole or region.carries) and count >= shortest.get(loop.axis, count + 1):
                continue
            settled = tried = bounded = False
            seen: set[str] = set()
            for stage in filter(geometry.fits, region.stages(loop)):
                if region.carries and geometry.array_bound(stage) >= ceiling():
                    self.frontier.counts["bounded"] += 1
                    continue
                carried = any(o.carry for o in stage.ops)
                policy = Policy.CANONICAL if carried or whole else Policy.EARLIEST
                frontier = replace(self.frontier, policy=policy)
                priced = False
                bounded_before = self.frontier.counts["bounded"]
                for plan in Projection(stage, self.limits, region.common, self.split).layouts():
                    if not geometry.fits(plan):
                        continue
                    key = plan.model_dump_json()
                    if key in seen:
                        continue
                    seen.add(key)
                    tried = True
                    for block in blocks(plan, loop, self.limits, frontier, limit):
                        self.frontier.counts["replayed"] += 1
                        priced = True
                        if block.cost < ceiling():
                            best = block
                if priced:
                    shortest[loop.axis] = count
                    settled |= not carried and not whole
                    misses = 0
                    if region.carries:
                        break
                bounded |= self.frontier.counts["bounded"] > bounded_before
            if bounded and not shortest.get(loop.axis):
                shortest[loop.axis] = count
            misses += tried and not whole and (not shortest or estimate.deferred)
            if settled or misses == ATTEMPTS:
                return best
        return best

    def enumerate_tiles(self, region: Region, budget: int) -> Block | None:
        best: Block | None = None

        def ceiling() -> int:
            return best.cost if best else budget

        chip = self.limits.machine.chip
        floor = Floor.of(region.plan)
        accesses = compulsory(region.plan)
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
            for t in accesses.values():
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
                elif not op.windows and op.kind not in (Kind.VIEW, Kind.TRANSFER, Kind.GATHER):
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
                if all(
                    t.axes[a] == self.point[a]
                    for t in stage.tensors
                    for a in t.axes.keys() & self.point.keys()
                )
                for p in Projection(stage, self.limits, region.common, self.split).layouts()
            ):
                key = plan.model_dump_json()
                if key in seen:
                    continue
                seen.add(key)
                frontier = self.frontier
                if region.scan:
                    frontier = replace(frontier, policy=Policy.CANONICAL)
                for b in blocks(plan, loop, self.limits, frontier, ceiling):
                    self.frontier.counts["replayed"] += 1
                    if b.cost < ceiling():
                        best = b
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

        partitions = Partitions(self.graph, self.point, self.limits, self.frontier)
        if not self.point and any(o.kind == Kind.CONTRACT for o in source.ops):
            search = replace(self, frontier=replace(self.frontier, policy=Policy.CANONICAL))
            result = partitions.best(source, incumbent, search.transition)
            if result or incumbent < 1 << 60:
                return result
        return partitions.best(source, incumbent, self.transition)

    def transition(self, region: Region, split: Factors, budget: int) -> Block | None:
        return replace(self, split=split).price(region, budget)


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
        raise SearchError("no witness found in searched domain")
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
    if result.proof.lower_us > result.proof.upper_us:
        raise SearchError("replayed cost below compulsory work")
    if result.proof.upper_us != sum(b.cost for b in selected) / 1e6:
        raise SearchError("selected price differs from fixed replay")
    if graph.scan or graph.runtime:
        result.verify(graph)
    return result.model_copy(update={"counts": dict(frontier.counts)})
