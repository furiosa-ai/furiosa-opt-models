from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, prod
from typing import assert_never

from ..cost.logical import Floor, compulsory, dequant_us
from ..ir.fusion import variants
from ..ir.graph import Graph
from ..ir.plan import Decided, Factors, Kind, Plan, Tensor, Undecided
from ..ir.work import MemorySpace as Mem
from ..machine import Machine
from ..optimization.csp.benders import SearchError
from .certificate import Certificate, serial
from .partitions import Partitions, cuts
from .space.cache import ChoiceKey, PlanKey, Prepared, rebind_plan, rebind_tensors, tile_plans
from .space.geometry import Geometry
from .space.legality import DM_ALIGNMENT_BYTES, Limits
from .space.projection import Projection, splits
from .space.resources import Candidate
from .space.sequence import Frontier, Policy
from .space.tiles import Block, blocks
from .space.topology import Region

__all__ = ["synthesize", "Memo", "cuts"]
# Later tiles of a fused region repeat the layout conflict that rejected this many.
ATTEMPTS = 32
Key = tuple[str, ...]
TileKey = tuple[Key, str, str, tuple[int, ...]]


@dataclass(slots=True)
class Memo:
    blocks: dict[tuple[Key, str, str, tuple[int, ...], int], Block | int] = field(
        default_factory=dict
    )
    plans: dict[TileKey, tuple[Plan[Undecided], ...]] = field(default_factory=dict)
    choices: dict[ChoiceKey, tuple[Candidate, ...]] = field(default_factory=dict)
    prepared: dict[PlanKey, Prepared | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Search:
    graph: Graph
    point: Factors
    limits: Limits
    split: Factors
    memo: Memo = field(default_factory=Memo)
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
            count = prod(ceil(self.graph.extents[a] / n) for a, n in loop.tile.items() if n)
            if (not whole or region.carries) and count > shortest.get(loop.axis, count):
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
        dequant = dequant_us(region.plan)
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

        geometry = Geometry(region, self.graph.extents, next(iter(self.split), None))
        for loop in geometry.ranked():
            dims = {a: n for t in region.plan.tensors for a, n in t.axes.items()}
            counts = {a: ceil(dims[a] / n) for a, n in loop.tile.items() if n}
            tile_key: TileKey = (
                names, loop.axis, loop.cluster or "", tuple(n for n in loop.tile.values() if n)
            )  # fmt: skip
            signature = (*tile_key, prod(counts.values()))
            if reusable and signature in self.memo.blocks:
                cached = self.memo.blocks[signature]
                if isinstance(cached, Block):
                    if cached.cost < ceiling():
                        best = replace(
                            cached, tensors=rebind_tensors(cached.tensors, self.point, self.limits)
                        )
                    continue
                if cached >= ceiling():
                    continue
            trips = counts[loop.axis]
            outer = prod(counts.values()) // trips
            traffic = 0.0
            for t in accesses.values():
                elems = prod(loop.tile.get(a) or n for a, n in t.axes.items())
                size = t.dtype.byte_size(elems) + t.dtype.scale_bytes(elems)
                repeat = outer * (trips if loop.axis in t.axes or loop.repeat > 1 else 1)
                traffic += repeat * (
                    chip.dma.launch.interval.lower.microseconds
                    + size * 1e6 / (chip.hbm.peak * self.graph.chips)
                )
            padded = prod(
                n * counts[a] / dims[a] for a, n in loop.tile.items() if n and a in region.common
            )
            array = floor.array_us * padded * (1 + 1 / (1 - chip.clock_tolerance)) / 2
            vector = (floor.vector_us - dequant) * padded + dequant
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
            initial = best
            if reusable and tile_key in self.memo.plans:
                plans = tuple(rebind_plan(p, self.point) for p in self.memo.plans[tile_key])
            else:
                plans = tile_plans(region, loop, self.point, self.limits, self.split)
                if reusable:
                    self.memo.plans[tile_key] = plans
            for plan in plans:
                frontier = self.frontier
                if region.scan:
                    frontier = replace(frontier, policy=Policy.CANONICAL)
                for b in blocks(plan, loop, self.limits, frontier, ceiling):
                    self.frontier.counts["replayed"] += 1
                    if b.cost < ceiling():
                        best = b
            if reusable:
                self.memo.blocks[signature] = best if best and best is not initial else ceiling()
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
    shared_memo = memo if memo is not None else Memo()
    frontier = Frontier(choices=shared_memo.choices, prepared=shared_memo.prepared)
    selected: list[Block] = []
    winner = graph
    for candidate in variants(graph):
        frontier.counts["variants"] += 1
        cache = (
            shared_memo if candidate is graph
            else Memo(choices=shared_memo.choices, prepared=shared_memo.prepared)
        )  # fmt: skip
        for split in splits(candidate, point) if candidate.scan else ({},):
            search = Search(candidate, point, limits, split, cache, frontier)
            if path := search.winner(sum(b.cost for b in selected) or 1 << 60):
                selected, winner = path, candidate
    if not selected:
        raise SearchError("no witness found in searched domain")
    tensors: dict[str, Tensor[Decided]] = {}
    for b in selected:
        for name, t in rebind_tensors(b.tensors, point, limits).items():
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
