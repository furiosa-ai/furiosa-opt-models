from collections.abc import Iterator
from dataclasses import replace

from ...ir import work
from ...ir.plan import Kind, Op, Undecided
from ...ir.work import MemorySpace as Mem
from ...machine import Chip
from .legality import Placement
from .operands import Operands

__all__ = ["orders", "runs", "vector"]


def vector(
    op: Op[Undecided],
    ports: dict[str, Placement],
    unit: work.ComputeUnit,
    count: int,
    slices: int,
) -> work.Ve:
    inputs = [ports[n] for n in op.inputs]
    out = ports[op.outputs[0]]
    owners = Operands.of(inputs).owners(op.reduce_axes)
    return work.Ve(
        op.id,
        count,
        sum(p.memory == Mem.VRF for p in inputs),
        unit,
        dtype=op.dtype,
        slice_ops=(count + slices - 1) // slices,
        reduce_stages=len(op.reduce_axes),
        inter_slice=owners > 1,
        linear_stages=op.linear,
        sfu_ops=op.sfu,
        fetch_bytes=max((p.per_slice for p in inputs if p.dm), default=0),
        commit_bytes=out.per_slice if out.memory != Mem.HBM else out.volume // slices,
        owners=owners,
    ).allocate({p.tensor.id: p.per_slice for p in inputs if p.memory == Mem.VRF}.values())


def runs(packets: int) -> Iterator[int]:
    return (n for n in (8, 7, 4, 3, 2, 1) if packets and packets % n == 0)


def orders(
    op: Op[Undecided],
    inputs: tuple[Placement, ...],
    outputs: tuple[Placement, ...],
    items: tuple[work.Item, ...],
    chip: Chip,
) -> Iterator[tuple[str | int | None, tuple[work.Item, ...]]]:
    if not items or not isinstance(items[-1], work.Ve):
        if op.packets is None:
            yield None, items
        return
    body = items[-1]
    dst = outputs[0]
    width = chip.cluster.pe.tu.ve.ways
    if body.unit == work.ComputeUnit.MAIN and body.inter_slice and body.route_first:
        owners = body.owners
        if (
            owners > 1
            and dst.space.slice.axes()
            and dst.per_slice % dst.tensor.dtype.byte_size(width) == 0
            and op.packets in (None, "OwnerInnermost")
        ):
            pkts = body.packets or ((body.slice_ops or 0) + width - 1) // width
            reduced = (
                dst.per_slice * 8 // dst.tensor.dtype.bits
                if op.kind == Kind.REDUCE and op.linear <= 1 and not op.sfu
                else body.slice_ops
            )
            yield (
                "OwnerInnermost",
                (
                    *items[:-1],
                    replace(
                        body,
                        interleaved_owner=True,
                        dwell=owners,
                        packets=pkts,
                        slice_ops=reduced,
                    ),
                ),
            )
    operands = [p for p in inputs if p.dm and p.tensor.axes == dst.tensor.axes]
    if (
        op.kind == Kind.POINTWISE
        and len(operands) == 2
        and (body.slice_ops or 0) % width == 0
        and not op.sfu
        and not op.reduce_axes
        and all(p.space == dst.space and p.tensor.dtype == dst.tensor.dtype for p in operands)
    ):
        packets = (body.slice_ops or 0) // width
        if packets and op.carry and op.packets in (None, "Sequential"):
            yield "Sequential", items
        for run in runs(packets):
            if op.packets in (None, run):
                issued = replace(
                    body, run=run, packets=packets, fetch_bytes=sum(p.per_slice for p in operands)
                )
                yield run, (*items[:-1], issued)
        if packets:
            return
    if op.packets in (None, "Sequential"):
        yield "Sequential", items
