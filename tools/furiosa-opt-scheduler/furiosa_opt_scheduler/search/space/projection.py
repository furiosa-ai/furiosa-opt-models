from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil, gcd, prod

from ...cost.atoms import divisors
from ...cost.logical import Floor
from ...ir import mapping as mp
from ...ir.graph import Graph
from ...ir.plan import Collective, Factors, Kind, Layout, Op, Partition, Plan, Tensor, Undecided
from ...ir.work import MemorySpace as Mem
from .fold import distribute_results
from .legality import DM_ALIGNMENT_BYTES, Limits, Placement

__all__ = ["Projection", "project", "splits", "extents", "operand"]


def operand(op: Op[Undecided], src: Placement, dst: Placement, limits: Limits) -> Placement | None:
    name, axes = src.tensor.id, src.tensor.axes
    same = axes == dst.tensor.axes and src.memory == dst.memory == Mem.DM
    space = op.ports.get(name, dst.space if same else src.space)
    if name in op.port_partitions:
        space = limits.partition(axes, op.port_partitions[name])
        if not space:
            return None
    owners = dst.space.chip
    replicas = (mp.Broadcast(size=1), mp.Broadcast(size=limits.machine.chips))
    if op.local in src.space.chip.axes() and op.local in op.reduce_axes:
        owners = src.space.chip
    elif not owners.axes() <= axes.keys():
        owners = replicas[0]
    if src.space.chip in replicas and (not same or space == src.space):
        owners = src.space.chip
    explicit = name in op.ports or name in op.port_partitions
    if explicit and space.chip != owners and not (space.chip in replicas and owners in replicas):
        return None
    return Placement(src.tensor, src.memory, space.model_copy(update={"chip": owners}))


def extents(n: int, quantum: int, limits: Limits, shard: bool) -> list[int]:
    chip = limits.machine.chip
    sizes = {d for d in divisors(n) if not d % gcd(n, quantum)}
    if shard:
        width = limits.machine.chips * chip.clusters
        sizes.update(
            (width, ceil(n / width) * width, ceil(n / (width * quantum)) * width * quantum)
        )
    packet = chip.cluster.pe.tu.ve.ways
    stripe = chip.slices // chip.clusters
    step = stripe // chip.cluster.pe.tu.dpe.mac_rows * packet
    if n >= step:
        sizes.update(range(step, n + 1, step))
    return sorted(sizes, reverse=True)


def splits(
    graph: Graph, point: Factors, region: Plan[Undecided] | None = None
) -> Iterator[Factors]:
    plan = region or graph.bind(point)
    if graph.chips == 1 or any(t.space for t in plan.tensors):
        yield {}
        return
    written = {n for o in plan.ops for n in o.outputs}
    common = set(graph.axes).intersection(*(t.axes for t in plan.tensors if t.id in written))
    shared = common.copy()
    shared.update(a for op in plan.ops for a in op.reduce_axes if a not in graph.carries)
    if graph.scan:
        shared.difference_update(
            a for t in graph.tensors if t.id in graph.scan.feedback for a in t.axes
        )
    axes = {t.id: t.axes for t in plan.tensors}
    work_by_axis = {a: 0.0 for a in shared}
    for op in plan.ops:
        if op.kind == Kind.CONTRACT:
            cost = Floor.of(plan.model_copy(update={"ops": (op,)})).array_us
            for a in shared.intersection(axes[op.inputs[0]].keys() | axes[op.inputs[1]].keys()):
                work_by_axis[a] += cost
    for axis in sorted(
        shared, key=lambda a: (-work_by_axis[a], -sum(a in t.axes for t in graph.tensors), a)
    ):
        if not graph.extents[axis] % graph.chips or axis in common:
            yield {axis: graph.chips}
    yield {}


def project(p: Placement, local: Tensor[Undecided], limits: Limits) -> Placement | None:
    space = p.space
    chip = space.chip
    split = {a: chip.allocated(p.tensor.axes) for a in chip.axes()}
    part = Partition(chip=split)
    if space == limits.partition(p.tensor.axes, part):
        mapped = limits.partition(local.axes, part)
        if mapped is None:
            return None
        space = mapped
    else:
        for a, n in local.axes.items():
            if n != p.tensor.axes[a]:
                space = Layout.model_validate(
                    {
                        k: getattr(space, k).rescale(a, p.tensor.axes[a], n)
                        for k in Layout.model_fields
                    }
                )
    placement = Placement(local, p.memory, space)
    return placement if limits.is_legal(placement) else None


@dataclass(frozen=True, slots=True)
class Projection:
    source: Plan[Undecided]
    limits: Limits
    common: frozenset[str]
    split: Factors

    def layouts(self) -> Iterator[Plan[Undecided]]:
        loop = self.source.loops[0]
        sizes = {a: n for t in self.source.tensors for a, n in t.axes.items()}
        sizes.update({a: n for a, n in loop.tile.items() if n})
        for a, count in self.split.items():
            if a in sizes:
                if sizes[a] % count:
                    return
                sizes[a] //= count
        chip = self.limits.machine.chip
        shared = sorted(
            (a for a in sizes if a in self.common and sizes[a] % chip.clusters == 0),
            key=lambda a: (a not in self.split, sizes[a]),
        )
        if loop.repeat > 1 and not self.common and sizes[loop.axis] % chip.clusters == 0:
            shared = [loop.axis]
        for axis in [loop.cluster] if loop.cluster else shared or [""]:
            for reverse in (False, True):
                yield from self.project(sizes, axis, reverse)

    def project(self, sizes: Factors, axis: str, reverse: bool) -> Iterator[Plan[Undecided]]:
        plan = self.source
        chip = self.limits.machine.chip
        loop = plan.loops[0]
        inner = loop.axis
        recurrent = any(o.monoid and o.monoid.op == "OnlineSoftmax" for o in plan.ops)
        slices = chip.cluster.pe.slices * chip.cluster.pes
        rows = chip.cluster.pe.tu.dpe.mac_rows
        if recurrent and reverse:
            rows = slices // chip.cluster.pe.slices
        tensors = {t.id: t for t in plan.tensors}
        regs = {t.id for t in plan.tensors if t.memory == Mem.TRF}
        regs.update(
            o.inputs[0] for o in plan.ops if o.outputs[0] in regs and o.kind == Kind.TRANSFER
        )
        partition: dict[str, Partition] = {}
        reduced = {a for o in plan.ops for a in o.reduce_axes}
        roles = {t.id: set[str]() for t in plan.tensors}
        for op in reversed(plan.ops):
            for name in op.inputs:
                roles[name].update(op.reduce_axes)
                if tensors[name].axes == tensors[op.outputs[0]].axes:
                    roles[name].update(roles[op.outputs[0]])
        dpe = chip.cluster.pe.tu.dpe
        quantum = rows * dpe.fp8_cols // dpe.bf16_cols
        local_roles = not recurrent and any(o.kind == Kind.CONTRACT for o in plan.ops)
        outer = [a for a in sizes if a in self.common and a != axis]
        stripe = next((a for a in outer if sizes[a] % slices == 0), None)
        fan = slices // rows
        scattered = {o.outputs[0] for o in plan.ops if o.collective == Collective.REDUCE_SCATTER}
        for t in plan.tensors:
            if t.space:
                continue
            shape = {a: sizes[a] for a in t.axes}
            split = {a: n for a, n in self.split.items() if a in shape}
            if t.id in scattered:
                dim = next((a for a, n in reversed(t.axes.items()) if n % plan.chips == 0), None)
                if not dim or shape[dim] % plan.chips:
                    return
                split = {dim: plan.chips}
                shape[dim] //= plan.chips
            if t.memory == Mem.HBM:
                partition[t.id] = Partition(chip=split)
                continue
            cluster = {axis: chip.clusters} if axis in shape else {}
            if cluster:
                shape[axis] //= chip.clusters
            if axis and not cluster:
                cluster = {"_": chip.clusters}
            lane: Factors = {}
            sl: Factors = {}
            if recurrent and stripe and inner in shape and sizes[inner] % fan == 0:
                if stripe in shape:
                    sl = {stripe: rows, inner: fan}
                else:
                    sl = {"_": rows, inner: fan}
                    if t.id in regs:
                        lane = {inner: rows}
            elif recurrent and stripe and stripe in shape:
                sl = {stripe: slices}
            else:
                count = slices
                while count > 1 and (prod(shape.values()) * t.dtype.bits) % (
                    count * DM_ALIGNMENT_BYTES * 8
                ):
                    count //= 2
                left = count
                local = roles[t.id] if local_roles else reduced
                ring = chip.cluster.pe.slices
                for a in sorted(shape, key=lambda a: (a in local, shape[a]), reverse=reverse):
                    factor = gcd(left, shape[a])
                    if a in roles[t.id]:
                        factor = gcd(ring, factor)
                        ring //= factor
                    elif local_roles and (a == axis or a in self.common) and len(shape) > 1:
                        factor = gcd(factor, max(1, shape[a] // quantum))
                    if factor > 1:
                        sl[a] = factor
                        left //= factor
                if count // left < chip.cluster.pe.slices:
                    sl = {}
            part = Partition(chip=split, cluster=cluster, slice=sl, lane=lane)
            partition[t.id] = part
        ops = list(plan.ops)
        for i, op in enumerate(ops):
            ports: dict[str, Partition] = {}
            dst = partition.get(op.outputs[0])
            if dst and op.kind in (Kind.CONTRACT, Kind.POINTWISE):
                for name in op.inputs:
                    src = partition.get(name)
                    if not src or not src.slice or not dst.slice or name in regs:
                        continue
                    broadcast = {a: n for a, n in dst.slice.items() if a not in tensors[name].axes}
                    if (
                        broadcast
                        and prod(src.slice.values()) == prod(dst.slice.values())
                        and src.cluster == dst.cluster
                        and src.slice.keys() <= dst.slice.keys()
                        and not src.slice.keys() & set(op.reduce_axes)
                    ):
                        parts = {a: n for a, n in dst.slice.items() if a not in broadcast}
                        ports[name] = Partition(
                            chip=src.chip,
                            cluster=src.cluster,
                            slice=parts | {"_": prod(broadcast.values())},
                        )
            if ports:
                ops[i] = op.model_copy(update={"port_partitions": ports})
        distribute_results(ops, partition, chip.cluster.pe.slices)
        vectors = {Kind.POINTWISE, Kind.REDUCE, Kind.GATHER, Kind.ROUTE, Kind.SCATTER}
        flexible = {
            t.id
            for t in plan.tensors
            if t.memory is None
            and all(o.kind in vectors for o in ops if t.id in (*o.inputs, *o.outputs))
        }
        for memory in (Mem.DM, Mem.VRF) if flexible else (Mem.DM,):
            values = tuple(
                t
                if t.id not in partition
                else t.model_copy(
                    update={
                        "memory": t.memory or (memory if t.id in flexible else Mem.DM),
                        "partitions": (partition[t.id],),
                    }
                )
                for t in plan.tensors
            )
            yield plan.model_copy(update={"tensors": values, "ops": tuple(ops)})
