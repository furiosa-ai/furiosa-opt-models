from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from math import ceil, gcd, prod

from ...cost.atoms import divisors
from ...cost.logical import Floor
from ...ir.graph import Graph
from ...ir.plan import Collective, Factors, Kind, Layout, Partition, Plan, Tensor, Undecided
from ...ir.work import MemorySpace as Mem
from .alignment import Alignment, Site, Style
from .fold import distribute_results
from .legality import DM_ALIGNMENT_BYTES, Limits, Placement
from .ports import align

__all__ = ["Projection", "project", "splits", "extents"]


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
    split = {a: chip.allocated(p.tensor.axes) for a in chip.axes()} or (
        {"_": n} if (n := chip.allocated(p.tensor.axes)) > 1 else {}
    )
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
        # Tensors of one shape meet in vector commands, so they share one division.
        roles = {tuple(t.axes): set[str]() for t in plan.tensors}
        for op in plan.ops:
            for name in op.inputs:
                roles[tuple(tensors[name].axes)].update(op.reduce_axes)
        aligned = not recurrent and any(o.kind == Kind.CONTRACT for o in plan.ops)
        outer = [a for a in sizes if a in self.common and a != axis]
        stripe = next((a for a in outer if sizes[a] % slices == 0), None)
        fan = slices // rows
        scattered = {o.outputs[0] for o in plan.ops if o.collective == Collective.REDUCE_SCATTER}
        for t in plan.tensors:
            if t.space:
                continue
            shape = {a: sizes[a] for a in t.axes}
            split = {a: n for a, n in self.split.items() if a in shape} or (
                {"_": plan.chips} if plan.chips > 1 else {}
            )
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
            if aligned:
                pass
            elif recurrent and stripe and inner in shape and sizes[inner] % fan == 0:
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
                ring = chip.cluster.pe.slices
                for a in sorted(shape, key=lambda a: (a in reduced, shape[a]), reverse=reverse):
                    factor = gcd(left, shape[a])
                    if a in roles[tuple(t.axes)]:
                        factor = gcd(ring, factor)
                        ring //= factor
                    if factor > 1:
                        sl[a] = factor
                        left //= factor
                if count // left < chip.cluster.pe.slices:
                    sl = {}
                sl = dict(sorted(sl.items(), key=lambda i: i[0] in roles[tuple(t.axes)]))
            partition[t.id] = Partition(chip=split, cluster=cluster, slice=sl, lane=lane)
        if aligned:
            if reverse:
                return
            plans = self.aligned(plan, sizes, partition)
        else:
            ops = align(plan, partition, regs)
            distribute_results(ops, partition)
            values = (
                t.model_copy(update={"partitions": (partition[t.id],)}) if t.id in partition else t
                for t in plan.tensors
            )
            plans = [plan.model_copy(update={"tensors": tuple(values), "ops": tuple(ops)})]
        for plan in plans:
            yield from self.stores(plan, partition.keys())

    def aligned(
        self, plan: Plan[Undecided], sizes: Factors, parts: dict[str, Partition]
    ) -> list[Plan[Undecided]]:
        """Divides rows over PEs or keeps one copy of the weights, with wide or narrow rings."""
        cluster = self.limits.machine.chip.cluster
        axes = {t.id: t.axes.keys() for t in plan.tensors}
        pairs = (o.inputs for o in plan.ops if o.kind == Kind.CONTRACT)
        rows = frozenset(set[str].intersection(*(set(axes[x] - axes[w]) for x, w in pairs)))
        whole = {a: n * self.split.get(a, 1) for a, n in sizes.items()}
        sites: dict[str, Site] = {}
        values: list[Tensor[Undecided]] = []
        for t in plan.tensors:
            if t.id in parts and t.memory == Mem.HBM:
                t = t.model_copy(update={"partitions": (parts[t.id],)})
            elif t.id in parts:
                if not (site := Site.of(t, whole, parts[t.id], self.limits)):
                    return []
                sites[t.id] = site
            values.append(t)
        plan = plan.model_copy(update={"tensors": tuple(values)})
        plans: list[Plan[Undecided]] = []
        for fan in (cluster.pes, 1) if rows else (1,):
            for ring in (cluster.pe.slices >> i for i in range(cluster.pe.slices.bit_length())):
                styles = (Style(fan, ring, wide) for wide in (True, False))
                choices = (Alignment(plan, sites, self.limits, rows, s).assign() for s in styles)
                size = len(plans)
                for choice in filter(None, choices):
                    if choice not in plans:
                        plans.append(choice)
                if len(plans) == size:
                    break
        return plans

    def stores(self, plan: Plan[Undecided], local: Collection[str]) -> Iterator[Plan[Undecided]]:
        """Keeps vector operands in data memory or in vector registers."""
        vectors = {Kind.POINTWISE, Kind.REDUCE, Kind.GATHER, Kind.ROUTE, Kind.SCATTER}
        flexible = {
            t.id
            for t in plan.tensors
            if t.memory is None
            and all(
                o.kind in vectors and t.id not in o.ports
                for o in plan.ops
                if t.id in (*o.inputs, *o.outputs)
            )
        }
        for memory in (Mem.DM, Mem.VRF) if flexible else (Mem.DM,):
            values = tuple(
                t.model_copy(
                    update={"memory": t.memory or (memory if t.id in flexible else Mem.DM)}
                )
                if t.id in local
                else t
                for t in plan.tensors
            )
            yield plan.model_copy(update={"tensors": values})
