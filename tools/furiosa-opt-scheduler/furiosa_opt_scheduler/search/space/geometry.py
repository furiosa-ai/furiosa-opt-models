from collections.abc import Iterator
from dataclasses import dataclass, field
from math import ceil, prod

from ...cost.logical import Floor
from ...ir.plan import Factors, Kind, Loop, Undecided
from ...ir.work import MemorySpace as Mem
from .topology import Region

__all__ = ["Geometry"]


@dataclass(order=True, frozen=True, slots=True)
class Estimate:
    us: float
    traffic: int
    loop: Loop[Undecided] = field(compare=False)


@dataclass(frozen=True, slots=True)
class Geometry:
    region: Region
    envelope: Factors
    shard: str | None

    def ranked(self) -> Iterator[Loop[Undecided]]:
        region = self.region
        plan = region.plan
        chip = region.limits.machine.chip
        pe = chip.cluster.pe
        capacity = region.limits.compiler.dm_limit(region.limits.machine)
        dims = {a: n for t in plan.tensors for a, n in t.axes.items()}
        tensors = {t.id: t for t in plan.tensors}
        hbm = {t.id for t in plan.tensors if t.memory == Mem.HBM}
        streamed = {o.inputs[1] for o in plan.ops if o.kind == Kind.CONTRACT and region.carries}
        floor = Floor.of(plan)
        estimates: list[Estimate] = []
        registers = {o.inputs[0] for o in plan.ops if o.kind == Kind.CONTRACT}
        for loop in region.tiles(self.envelope, self.shard):
            tile = {a: n for a, n in loop.tile.items() if n}
            local = dims | tile
            if self.shard and self.shard in local:
                if local[self.shard] % plan.chips:
                    continue
                local[self.shard] //= plan.chips
            trips = ceil(dims[loop.axis] / tile[loop.axis])
            outer = prod(ceil(dims[a] / n) for a, n in tile.items() if a != loop.axis)
            sizes = {t.id: t.dtype.byte_size(prod(local[a] for a in t.axes)) for t in plan.tensors}
            if sum(sizes.values()) > capacity:
                continue
            traffic = sum(sizes[n] * (trips if loop.axis in tensors[n].axes else 1) for n in hbm)
            padding = prod(ceil(dims[a] / n) * n / dims[a] for a, n in tile.items())
            work = floor.us * padding
            service = traffic * outer * 1e6 / chip.hbm.sequential.nominal
            issue = trips * outer * chip.dma.launch.nominal.microseconds
            pressure = 0
            if region.carries:
                stripes = chip.cluster.pes * pe.slices
                if not any(local[a] % (stripes * pe.tu.ve.ways) == 0 for a in region.common):
                    continue
                if local[loop.axis] % stripes:
                    continue
                copies = chip.cluster.pes
                fills = sum(sizes[n] * copies for n in streamed if loop.axis in tensors[n].axes)
                if fills > pe.sram.trf * chip.slices:
                    continue
                pressure = fills + sum(
                    sizes[o.outputs[0]] for o in plan.ops if o.kind == Kind.CONTRACT
                )
            else:
                replicas = loop.cluster or min(
                    (a for a in region.common if local[a] % chip.clusters == 0),
                    key=lambda a: (a != self.shard, local[a], a),
                    default=None,
                )
                if replicas:
                    pressure = sum(
                        sizes[n] * (chip.clusters - 1)
                        for n in sizes
                        if replicas not in tensors[n].axes
                    )
            if sum(sizes.values()) + pressure > capacity:
                continue
            if not region.carries and any(sizes[n] > pe.sram.trf * chip.slices for n in registers):
                continue
            startup = sum(sizes[n] for n in hbm if loop.axis not in tensors[n].axes)
            exposed = startup * outer * 1e6 / chip.hbm.sequential.nominal
            cost = max(work + exposed, service) + issue
            estimates.append(Estimate(cost, traffic * outer, loop))
        for estimate in sorted(estimates):
            yield estimate.loop
