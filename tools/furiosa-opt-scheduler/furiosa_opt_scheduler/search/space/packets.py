from collections.abc import Iterator
from dataclasses import replace
from math import prod

from ...ir import mapping, work
from ...ir.plan import Kind, Op, Undecided
from ...machine import Chip
from .legality import Placement

__all__ = ["orders", "runs"]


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
    src, dst = inputs[0], outputs[0]
    width = chip.cluster.pe.tu.ve.ways
    if body.unit == work.ComputeUnit.MAIN and body.inter_slice and body.route_first:
        owners = prod(
            f.extent
            for f in mapping.to_factors(src.space.slice, src.tensor.axes) or ()
            if f.axis in op.reduce_axes
        )
        if (
            owners > 1
            and dst.space.slice.axes()
            and dst.per_slice % dst.tensor.dtype.byte_size(width) == 0
            and op.packets in (None, "OwnerInnermost")
        ):
            yield (
                "OwnerInnermost",
                (*items[:-1], replace(body, interleaved_owner=True, dwell=owners)),
            )
    operands = [p for p in inputs if p.dm and p.tensor.axes == dst.tensor.axes]
    if (
        op.kind == Kind.POINTWISE
        and len(operands) == 2
        and (body.slice_ops or 0) % width == 0
        and not op.sfu
        and all(p.space == dst.space and p.tensor.dtype == dst.tensor.dtype for p in operands)
    ):
        packets = (body.slice_ops or 0) // width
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
