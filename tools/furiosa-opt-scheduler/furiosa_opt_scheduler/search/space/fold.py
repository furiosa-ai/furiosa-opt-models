from __future__ import annotations

from collections.abc import Iterator
from math import ceil

from ...ir import work
from ...ir.graph import Graph, Stage
from ...ir.plan import Collective, Kind, Loop, Method, Op, Plan, PlanError, Tensor, Undecided
from ...ir.work import Engine, MemorySpace
from ...machine import Machine
from .legality import Placement
from .normalizer import pack

__all__ = ["distribute", "exchange", "collectives", "verify_shards", "pad_shard", "forms"]


def forms(plan: Plan[Undecided]) -> Iterator[Plan[Undecided]]:
    if packed := pack(plan):
        yield packed
    yield plan


def pad_shard(plan: Plan[Undecided], loop: Loop[Undecided]) -> Plan[Undecided]:
    axis = loop.shard
    if not axis or axis not in loop.tile:
        return plan
    width = plan.chips * Machine(plan.chips).chip.clusters
    tensors = tuple(
        t.model_copy(update={"axes": t.axes | {axis: ceil(t.axes[axis] / width) * width}})
        if axis in t.axes and t.axes[axis] % width and not t.space
        else t
        for t in plan.tensors
    )
    return plan.model_copy(update={"tensors": tensors})


def verify_shards(graph: Graph, plan: Plan[Undecided], loop: Loop[Undecided]) -> None:
    if loop.shard and (plan.chips == 1 or loop.shard not in graph.axes):
        raise PlanError("invalid chip shard")
    rows = [op for op in plan.ops if op.loop == loop.id]
    scattered = {o.outputs[0] for o in rows if o.collective == Collective.REDUCE_SCATTER}
    used = {n for o in rows for n in (*o.inputs, *o.outputs)}
    pinned = {v.id for v in graph.tensors if v.space}
    for t in plan.tensors:
        if t.id not in used or t.id in pinned:
            continue
        assert t.space
        chip = t.space.chip
        axis = loop.shard
        if t.id in scattered:
            axis = next((a for a, n in reversed(t.axes.items()) if n % plan.chips == 0), None)
        expected = frozenset([axis]) if axis and axis in t.axes else frozenset[str]()
        axes = (
            t.axes
            if t.memory == MemorySpace.HBM
            else {a: loop.step.get(a) or loop.tile.get(a) or size for a, size in t.axes.items()}
        )
        if chip.axes() != expected or expected and chip.allocated(axes) != plan.chips:
            raise PlanError(f"{t.id}: inconsistent chip shard")
        if loop.cluster and t.memory != MemorySpace.HBM:
            cluster = t.space.cluster
            if (loop.cluster in t.axes) != (loop.cluster in cluster.axes()):
                raise PlanError(f"{t.id}: inconsistent cluster shard")


def collectives(plan: Plan[Undecided]) -> Iterator[Plan[Undecided]]:
    yield plan
    if not any(o.collective == Collective.ALL_REDUCE for o in plan.ops):
        return
    tensors = {t.id: t for t in plan.tensors}
    rows: list[Op[Undecided]] = []
    for op in plan.ops:
        if op.collective != Collective.ALL_REDUCE:
            rows.append(op)
            continue
        dst = tensors[op.outputs[0]]
        axis = next((a for a, n in reversed(dst.axes.items()) if n % plan.chips == 0), None)
        if not axis:
            return
        name = f"{dst.id}_shard"
        if name in tensors:
            return
        tensors[name] = dst.model_copy(update={"id": name})
        rows.append(
            op.model_copy(
                update={
                    "id": f"{name}_reduce",
                    "outputs": (name,),
                    "collective": Collective.REDUCE_SCATTER,
                }
            )
        )
        rows.append(
            op.model_copy(
                update={
                    "id": f"{name}_gather",
                    "inputs": (name,),
                    "collective": Collective.ALL_GATHER,
                }
            )
        )
    yield plan.model_copy(update={"tensors": tuple(tensors.values()), "ops": tuple(rows)})


def distribute(plan: Plan[Undecided]) -> Plan[Undecided]:
    loop = plan.loops[0]
    tensors = {t.id: t for t in plan.tensors}
    rows: list[Op[Undecided]] = []
    completed: set[str] = set()
    streaming = any(loop.axis in o.reduce_axes for o in plan.ops) and not any(
        o.carry for o in plan.ops
    )
    for op in plan.ops:
        dst = op.outputs[0]
        tile = loop.tile[loop.axis]
        online = op.monoid is not None and op.monoid.op == "OnlineSoftmax"
        reduced = loop.axis in op.reduce_axes and not online
        if online:
            completed.update(op.carry.values())
        elif completed.intersection(op.inputs):
            op = op.model_copy(update={"phase": "after"})
            completed.update(op.outputs)
        temporal = (
            reduced and tile and any(tensors[n].axes.get(loop.axis, 0) > tile for n in op.inputs)
        )
        collective = (
            Collective.ALL_REDUCE
            if loop.shard in op.reduce_axes
            else Collective.CLUSTER_SWAP
            if loop.cluster in op.reduce_axes
            else None
        )
        if not temporal and not collective:
            if (
                op.phase == "body"
                and streaming
                and all(loop.axis not in tensors[n].axes for n in op.inputs)
            ):
                op = op.model_copy(update={"phase": "before"})
            rows.append(op)
            continue
        assert op.monoid

        def local(suffix: str, output: Tensor[Undecided] = tensors[dst]) -> str:
            name = f"{output.id}_{suffix}"
            while name in tensors:
                name += "_"
            tensors[name] = output.model_copy(update={"id": name, "memory": MemorySpace.DM})
            return name

        partial = local("partial")
        rows.append(
            op.model_copy(
                update={
                    "outputs": (partial,),
                    "local": (loop.shard or loop.cluster) if collective else None,
                }
            )
        )
        if temporal:
            seed = local("identity")
            total = local("total") if collective else dst
            rows.append(
                Op[Undecided](
                    id=f"{op.id}_merge",
                    kind=Kind.POINTWISE,
                    stages=Stage.ALU,
                    inputs=(partial, seed),
                    outputs=(total,),
                    carry={seed: total},
                    loop=loop.id,
                    monoid=op.monoid,
                    dtype=op.dtype,
                    reduce_axes=(),
                    method=None,
                    sequence=None,
                )
            )
            completed.add(dst)
            partial = total
        if collective:
            rows.append(
                Op[Undecided](
                    id=f"{op.id}_{collective.value}",
                    kind=Kind.TRANSFER,
                    inputs=(partial,),
                    outputs=(dst,),
                    loop=loop.id,
                    collective=collective,
                    phase="after" if temporal else op.phase,
                    monoid=op.monoid,
                    dtype=op.dtype,
                    reduce_axes=(),
                    method=None,
                    sequence=None,
                )
            )
    return plan.model_copy(
        update={
            "ops": tuple(
                sorted(rows, key=lambda o: ("before", "window", "body", "after").index(o.phase))
            ),
            "tensors": tuple(tensors.values()),
        }
    )


def exchange(
    op: Op[Undecided], out: Placement, machine: Machine
) -> Iterator[tuple[Method, tuple[work.Item, ...], dict[str, Method]]]:
    if out.memory != MemorySpace.DM or out.volume % 8:
        return
    merge = work.Ve(
        op.id,
        out.tensor.elements,
        0,
        work.ComputeUnit.SUB,
        dtype=op.dtype,
        slice_ops=out.tensor.elements // out.slices,
        commit_bytes=out.per_slice,
    )
    chip = machine.chip
    if op.collective == Collective.CLUSTER_SWAP:
        yield Method.TDMA, (work.Sram(op.id, out.volume, chip.cluster.pes, True), merge), {}
        return
    count = machine.chips
    if count < 2 or out.tensor.volume % count:
        return
    payload = out.tensor.volume // count * (count - 1)
    if payload % 8:
        return
    for channel in (Engine.PDMA, Engine.TDMA):
        items: list[work.Item] = []
        if op.collective != Collective.ALL_GATHER:
            items.extend((work.Link(op.id, payload, count, work.LinkKind.PCIE, channel), merge))
        if op.collective != Collective.REDUCE_SCATTER:
            items.append(work.Link(op.id, payload, count, work.LinkKind.ALL_GATHER, channel))
        yield Method(channel.value), tuple(items), {}
