from __future__ import annotations

import os
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from math import ceil, prod
from multiprocessing import get_context

from ..cost.logical import Floor
from ..ir.graph import Graph, Order
from ..ir.plan import Decided, Factors, Kind, Partition, Plan, Tensor, Undecided
from ..ir.work import MemorySpace as Mem
from ..machine import Machine
from ..optimization.csp.benders import SearchError
from ..optimization.csp.partition import Arc, partition
from .certificate import Certificate, serial
from .space.legality import DM_ALIGNMENT_BYTES, Limits
from .space.projection import Projection
from .space.sequence import sequences
from .space.tiles import Block, blocks
from .space.topology import Region

__all__ = ["synthesize", "Memo"]
Key = tuple[str, ...]
Memo = dict[tuple[Key, str, tuple[int, ...], int], Block | int]


@dataclass(frozen=True, slots=True)
class Search:
    graph: Graph
    point: Factors
    limits: Limits
    split: Factors
    memo: Memo = field(default_factory=dict)

    def price(self, region: Region) -> Block | None:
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
            return best.cost if best else 1 << 60

        for loop in region.tiles(self.graph.extents):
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
                    o.kind != Kind.TRANSFER and t.id in (*o.inputs, *o.outputs)
                    for o in region.plan.ops
                ):
                    continue
                size = t.dtype.byte_size(prod(loop.tile.get(a) or n for a, n in t.axes.items()))
                repeat = outer * (trips if loop.axis in t.axes else 1)
                traffic += repeat * (
                    chip.dma.launch.interval.lower.microseconds
                    + size * 1e6 / (chip.hbm.peak * self.graph.chips)
                )
            padded = prod(
                n * counts[a] / dims[a] for a, n in loop.tile.items() if n and a in region.common
            )
            array = floor.array_us * padded
            vector = floor.vector_us * padded
            for op in region.plan.ops:
                if op.kind == Kind.CONTRACT:
                    array += trips * outer * tu.dpe.launch.interval.lower.microseconds
                elif op.kind in (Kind.REDUCE, Kind.INDEX, Kind.POINTWISE):
                    vector += trips * outer * tu.ve.reduction_latency.interval.lower.microseconds
            bound = max(
                traffic,
                array + vector if fp8 else max(array, vector),
            )
            if int(bound * 1e6) >= ceiling():
                continue
            seen: set[str] = set()
            initial = best
            for plan in (
                p
                for stage in region.stages(loop)
                for p in Projection(stage, self.limits, region.common, self.split).layouts()
            ):
                if trips == 1 and outer == 1:
                    plan = plan.model_copy(
                        update={
                            "ops": tuple(o.model_copy(update={"shifts": (0,)}) for o in plan.ops)
                        }
                    )
                key = plan.model_dump_json()
                if key in seen:
                    continue
                seen.add(key)
                for b in blocks(plan, loop, self.limits, sequences, ceiling):
                    if best is None or b.cost < best.cost:
                        best = b
            if reusable:
                self.memo[signature] = best if best and best is not initial else ceiling()
        return best

    def evaluate(self, ids: Key) -> str | None:
        ops = {o.id: o for o in self.graph.bind(self.point).ops}
        region = Region.cut(self.graph, tuple(ops[n] for n in ids), self.limits, self.point)
        assert region
        b = self.price(region)
        if not b:
            return None
        return Plan[Decided](
            chips=self.graph.chips,
            tensors=tuple(b.tensors.values()),
            ops=tuple(r.op for r in b.rows),
            loops=(b.loop,),
        ).model_dump_json()

    def winner(self, pool: ProcessPoolExecutor | None) -> list[Block]:
        cache: dict[Key, Block | None] = {}
        pending: dict[Key, Future[str | None]] = {}
        best: list[Block] = []
        for order in self.graph.orders():
            regions: dict[Arc, Region] = {}
            bounds: dict[Arc, int] = {}
            for start in range(len(order)):
                for end in range(start + 1, len(order) + 1):
                    arc = Arc(start, end)
                    region = Region.cut(self.graph, order[start:end], self.limits, self.point)
                    if region:
                        regions[arc] = region
                        bounds[arc] = int(Floor.of(region.plan).us * 1e6)

            def key(arc: Arc, ops: Order = order) -> Key:
                return tuple(o.id for o in ops[arc.start : arc.end])

            if pool:
                for a in sorted(regions, key=lambda a: len(regions[a].common), reverse=True):
                    ids = key(a)
                    if ids not in pending and ids not in cache:
                        pending[ids] = pool.submit(self.evaluate, ids)

            def price(arc: Arc, candidates: dict[Arc, Region] = regions) -> int | None:
                ids = key(arc)
                if ids not in cache:
                    if ids in pending:
                        data = pending.pop(ids).result()
                        if data:
                            plan = Plan[Undecided].model_validate_json(data)
                            cache[ids] = next(blocks(plan, plan.loops[0], self.limits))
                        else:
                            cache[ids] = None
                    else:
                        cache[ids] = self.price(candidates[arc])
                chosen = cache[ids]
                return chosen.cost if chosen else None

            path = partition(bounds, price, len(order))
            selected = [b for a in path if (b := cache[key(a)]) is not None]
            if selected and (not best or sum(b.cost for b in selected) < sum(b.cost for b in best)):
                best = selected
        return best


def synthesize(graph: Graph, point: Factors, memo: Memo | None = None) -> Certificate:
    floor = Floor.of(graph.bind(point))
    limits = Limits(Machine(chips=graph.chips))
    splits: list[Factors] = [{}]
    if graph.chips > 1 and not any(t.space for t in graph.tensors):
        written = {n for o in graph.ops for n in o.outputs}
        shared = set(graph.axes).intersection(*(t.axes for t in graph.tensors if t.id in written))
        splits.extend(
            {a: graph.chips} for a in sorted(shared) if not graph.extents[a] % graph.chips
        )
    workers = min(os.cpu_count() or 1, 16)
    parallel = not point and not graph.scans and len(graph.ops) > 1 and workers > 1
    with (
        ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if parallel else nullcontext()
    ) as pool:
        paths = (
            Search(graph, point, limits, split, memo if memo is not None else {}).winner(pool)
            for split in splits
        )
        selected = min(
            (path for path in paths if path),
            key=lambda path: sum(b.cost for b in path),
            default=None,
        )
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
    result = serial(fixed, (0,) * len(selected), floor)
    if result.proof.upper_us != sum(b.cost for b in selected) / 1e6:
        raise SearchError("selected price differs from fixed replay")
    return result
