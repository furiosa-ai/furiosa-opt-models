from __future__ import annotations

from collections.abc import Iterator
from math import ceil, prod

from ...ir import work
from ...ir.graph import Stage
from ...ir.plan import (
    Collective,
    Kind,
    Loop,
    Method,
    Op,
    Partition,
    Plan,
    Tensor,
    Undecided,
)
from ...ir.work import Engine, MemorySpace
from ...machine import Machine
from .legality import Placement
from .normalizer import pack
from .ports import replicate
from .scatter import scatter_axis, scattered_axes, sequence_parallel

__all__ = [
    "distribute",
    "exchange",
    "collectives",
    "pad_shard",
    "forms",
    "distribute_results",
    "scattered_axes",
]


def distribute_results(ops: list[Op[Undecided]], parts: dict[str, Partition]) -> None:
    """Leaves each reduced result on the slices that computed it."""
    consumers = {n: p for o in ops for n, p in o.port_partitions.items()}
    for op in ops:
        dst = op.outputs[0]
        if op.kind != Kind.REDUCE or dst not in parts or op.carry:
            continue
        if dst in consumers:
            parts[dst] = consumers[dst]
            continue
        inputs = (parts[n].slice for n in op.inputs if n in parts)
        slices = max(inputs, key=lambda s: len(s.keys() - {"_"}), default=dict[str, int]())
        if prod(parts[dst].slice.values()) != prod(slices.values()):
            kept = replicate(slices, slices.keys() - {"_", *op.reduce_axes})
            if kept:
                parts[dst] = parts[dst].model_copy(update={"slice": kept})


def forms(plan: Plan[Undecided]) -> Iterator[Plan[Undecided]]:
    if packed := pack(plan):
        yield packed
    yield plan


def pad_shard(
    plan: Plan[Undecided], loop: Loop[Undecided], runtime: frozenset[str]
) -> Plan[Undecided]:
    axis = loop.shard
    if not axis or axis not in loop.tile or axis in runtime:
        return plan
    width = plan.chips * Machine(plan.chips).chip.clusters
    tensors = tuple(
        t.model_copy(update={"axes": t.axes | {axis: ceil(t.axes[axis] / width) * width}})
        if axis in t.axes and t.axes[axis] % width and not t.space
        else t
        for t in plan.tensors
    )
    return plan.model_copy(update={"tensors": tensors})


def collectives(plan: Plan[Undecided]) -> Iterator[Plan[Undecided]]:
    yield plan
    if not any(o.collective == Collective.ALL_REDUCE for o in plan.ops):
        return
    if sp := sequence_parallel(plan):
        yield sp
    tensors = {t.id: t for t in plan.tensors}
    rows: list[Op[Undecided]] = []
    for op in plan.ops:
        if op.collective != Collective.ALL_REDUCE:
            rows.append(op)
            continue
        dst = tensors[op.outputs[0]]
        axis = scatter_axis(dst.axes, plan.chips)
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
    tensors: dict[str, Tensor[Undecided]] = {t.id: t for t in plan.tensors}
    rows: list[Op[Undecided]] = []
    completed: set[str] = set()
    streaming = any(loop.axis in o.reduce_axes for o in plan.ops) and not any(
        o.carry for o in plan.ops
    )

    def local(output: Tensor[Undecided], suffix: str) -> str:
        name = f"{output.id}_{suffix}"
        while name in tensors:
            name += "_"
        tensors[name] = output.model_copy(update={"id": name, "memory": MemorySpace.DM})
        return name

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

        partial = local(tensors[dst], "partial")
        rows.append(
            op.model_copy(
                update={
                    "outputs": (partial,),
                    "local": (loop.shard or loop.cluster) if collective else None,
                }
            )
        )
        if temporal:
            seed = local(tensors[dst], "identity")
            total = local(tensors[dst], "total") if collective else dst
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
    late = {n for row in rows if row.phase == "after" for n in row.inputs}
    early = {n for row in rows if row.phase == "before" for n in row.inputs}
    if any(
        n and n < t.axes.get(a, 0)
        for a, n in loop.tile.items()
        if a != loop.axis
        for t in plan.tensors
    ):
        rows = [
            row.model_copy(update={"buffers": 2})
            if row.phase == "before" and row.outputs[0] in early & late
            else row
            for row in rows
        ]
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
