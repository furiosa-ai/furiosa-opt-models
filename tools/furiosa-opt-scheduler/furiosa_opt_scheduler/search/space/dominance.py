"""Pure Pareto partial orders for transfer plans and discrete per-operation choices."""

from __future__ import annotations

from typing import Protocol

from ...ir import work
from ..program.assignment import Choice, ShapeCost

__all__ = ["HasItems", "choice", "plan"]


class HasItems(Protocol):
    """Structural protocol for transfer plans exposing hardware `work.Item`s."""

    @property
    def items(self) -> tuple[work.Item, ...]: ...


def plan(a: HasItems, b: HasItems) -> bool:
    """Returns `True` iff transfer plan `a` strictly Pareto-dominates `b` on all resources."""

    def vec(p: HasItems) -> tuple[int, int, int, int, int, int]:
        hbm = sw = sram = link = ring = 0
        for it in p.items:
            match it:
                case work.Hbm():
                    hbm += it.bytes_count * max(1, it.replicas)
                case work.Switch():
                    sw += it.bytes_count
                    ring = max(ring, it.ring_size)
                case work.Sram():
                    sram += it.bytes_count
                case work.Link():
                    link += it.bytes_count
                case _:
                    pass
        return (hbm, sw, sram, link, ring, len(p.items))

    va, vb = vec(a), vec(b)
    return all(x <= y for x, y in zip(va, vb, strict=True)) and any(
        x < y for x, y in zip(va, vb, strict=True)
    )


def choice(a: Choice, b: Choice) -> bool:
    """Returns `True` iff `a` strictly Pareto-dominates `b` across every shape and resource."""
    if (
        a.unit != b.unit
        or a.memory != b.memory
        or a.tile != b.tile
        or a.hoisted != b.hoisted
        or a.group_rows != b.group_rows
        or a.bus != b.bus
        or a.fixed_engine != b.fixed_engine
        or a.trf_live_to_consumers != b.trf_live_to_consumers
        or a.vrf_live_to_consumers != b.vrf_live_to_consumers
        or len(a.costs) != len(b.costs)
    ):
        return False
    a_key = (
        (a.mapping.cluster, a.mapping.trf_operand, a.mapping.output, a.mapping.input_layouts)
        if a.mapping is not None
        else None
    )
    b_key = (
        (b.mapping.cluster, b.mapping.trf_operand, b.mapping.output, b.mapping.input_layouts)
        if b.mapping is not None
        else None
    )
    if a_key != b_key:
        return False
    if a.shift_max < b.shift_max:
        return False

    def shape_vec(
        sc: ShapeCost,
    ) -> tuple[float, int, int, int, int, int, int, int, int, int, int, int, int, int]:
        return (
            sc.duration.upper.nanoseconds,
            sc.out_dm,
            sc.scratch_dm,
            sc.out_slice_dm,
            sc.scratch_slice_dm,
            sc.out_ppn,
            sc.scratch_ppn,
            sc.trf,
            sc.vrf,
            sc.hbm_bus,
            sc.dma_fifo,
            sc.dm_port,
            sc.switch,
            sc.ve,
        )

    strict = a.shift_max > b.shift_max
    for sa, sb in zip(a.costs, b.costs, strict=True):
        va, vb = shape_vec(sa), shape_vec(sb)
        if any(x > y for x, y in zip(va, vb, strict=True)):
            return False
        if any(x < y for x, y in zip(va, vb, strict=True)):
            strict = True
    return strict
