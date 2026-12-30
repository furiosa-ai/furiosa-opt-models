from collections.abc import Iterator
from dataclasses import dataclass, field
from math import ceil, prod

from ...cost.logical import Floor, compulsory
from ...ir.plan import Factors, Kind, Loop, Plan, Undecided
from ...ir.work import MemorySpace as Mem
from .legality import Placement
from .topology import Region

__all__ = ["Geometry"]


@dataclass(order=True, frozen=True, slots=True)
class Estimate:
    deferred: bool
    us: float
    traffic: int
    loop: Loop[Undecided] = field(compare=False)
    lower: int = field(compare=False)


@dataclass(frozen=True, slots=True)
class Geometry:
    region: Region
    envelope: Factors
    shard: str | None

    def ranked(self) -> Iterator[Loop[Undecided]]:
        return (item.loop for item in self.estimates())

    def fits(self, plan: Plan[Undecided]) -> bool:
        loop = plan.loops[0]
        chip = self.region.limits.machine.chip
        sram = chip.cluster.pe.sram
        views = {op.outputs[0] for op in plan.ops if op.kind == Kind.VIEW}
        used = dict.fromkeys(Mem, 0)
        for t in plan.tensors:
            if not t.memory or t.memory == Mem.HBM or t.id in views:
                continue
            axes = {a: loop.tile.get(a) or n for a, n in t.axes.items()}
            if t.space:
                p = Placement(t.model_copy(update={"axes": axes}), t.memory, t.space)
                used[t.memory] += p.per_slice * p.slices
                continue
            copies, chips = 1, plan.chips if self.shard in axes else 1
            for part in t.partitions:
                copies = part.cluster.get("_", 1) * part.slice.get("_", 1)
                chips = prod(v for a, v in part.chip.items() if a != "_")
            used[t.memory] += t.dtype.byte_size(prod(axes.values()) * copies // chips)
        return (
            self.region.limits.fits(used[Mem.DM])
            and used[Mem.TRF] <= chip.slices * sram.trf
            and used[Mem.VRF] <= chip.slices * sram.vrf_usable
        )

    def estimates(self) -> list[Estimate]:
        region = self.region
        plan = region.plan
        chip = region.limits.machine.chip
        pe = chip.cluster.pe
        capacity = region.limits.compiler.dm_limit(region.limits.machine)
        dims = {a: n for t in plan.tensors for a, n in t.axes.items()}
        tensors = {t.id: t for t in plan.tensors}
        hbm = compulsory(plan)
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
            deferred = False
            traffic = sum(
                (sizes[t.id] + t.dtype.scale_bytes(prod(local[a] for a in t.axes)))
                * (trips if loop.axis in t.axes else 1)
                for t in hbm.values()
            )
            padding = prod(ceil(dims[a] / n) * n / dims[a] for a, n in tile.items())
            work = floor.us * padding
            service = traffic * outer * 1e6 / chip.hbm.sequential.nominal
            issue = trips * outer * chip.dma.launch.nominal.microseconds
            pressure = 0
            if region.carries:
                stripes = chip.cluster.pes * pe.slices
                deferred = bool(local[loop.axis] % pe.slices) or bool(
                    prod(local[a] for a in region.common) % (stripes * pe.tu.ve.ways)
                )
                copies = chip.cluster.pes
                fills = sum(sizes[n] * copies for n in streamed if loop.axis in tensors[n].axes)
                deferred |= fills > pe.sram.trf * chip.slices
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
            deferred |= sum(sizes.values()) + pressure > capacity
            deferred |= not region.carries and any(
                sizes[n] > pe.sram.trf * chip.slices for n in registers
            )
            startup = sum(sizes[t.id] for t in hbm.values() if loop.axis not in t.axes)
            exposed = startup * outer * 1e6 / chip.hbm.sequential.nominal
            cost = max(work + exposed, service) + issue
            lower = floor.array_us * prod(
                ceil(dims[a] / tile[a]) * tile[a] / dims[a] for a in region.common
            )
            if not any(t.space for t in plan.tensors):
                lower = max(lower, traffic * outer * 1e6 / chip.hbm.peak)
                if self.shard and plan.chips > 1:
                    links = sum(
                        sizes[o.outputs[0]]
                        * outer
                        * (trips if loop.axis in tensors[o.outputs[0]].axes else 1)
                        for o in plan.ops
                        if self.shard in o.reduce_axes
                    )
                    link_rate = region.limits.machine.interconnect.rate
                    link_fast = min(
                        link_rate.nominal * (1 + link_rate.tolerance),
                        region.limits.machine.interconnect.peak,
                    )
                    lower = max(
                        lower,
                        2 * links * (plan.chips - 1) / plan.chips * 1e6 / link_fast,
                    )
            estimates.append(Estimate(deferred, cost, traffic * outer, loop, int(lower * 1e6)))
        return sorted(estimates)

    def array_bound(self, stage: Plan[Undecided]) -> int:
        loop = stage.loops[0]
        dims = {a: n for t in stage.tensors for a, n in t.axes.items()}
        tile = {a: n for a, n in loop.tile.items() if n}
        outer = prod(ceil(dims[a] / n) for a, n in tile.items() if a != loop.axis)
        trips = ceil(dims[loop.axis] / tile[loop.axis])
        tensors = {t.id: t for t in stage.tensors}
        chip = self.region.limits.machine.chip
        dpe = chip.cluster.pe.tu.dpe
        costs = 0.0
        for op in stage.ops:
            if op.kind == Kind.CONTRACT:
                axes = {a for n in op.inputs for a in tensors[n].axes}
                work = prod(tile.get(a, dims[a]) for a in axes)
                bits = max(tensors[n].dtype.bits for n in op.inputs)
                cols = dpe.fp8_cols if bits <= 8 else dpe.bf16_cols
                costs += work * (trips if op.phase == "body" else 1) / (cols * dpe.mac_rows)
        return int(costs * outer * 1e12 / (stage.chips * chip.slices * chip.tcp_clock))
