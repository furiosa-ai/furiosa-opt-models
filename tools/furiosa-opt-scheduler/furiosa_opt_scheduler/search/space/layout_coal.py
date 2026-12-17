"""HBM coalescing, sector-aligned `HbmLayout`, and DM<->HBM `Relayout` `LayoutChoice` builders."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from types import MappingProxyType

from ...cost.events import Shape
from ...ir import work
from ...ir.mapping import Broadcast, Mapping, Modulo, Pair, Stride, Symbol, contiguous_run
from ...ir.schedule.ir import Dm, Hbm, Op, Opaque, ScheduleIr, Val, ValId, ValueType
from ...ir.schedule.method import InterTranspose, TdmaMethod
from ...ir.visa.ir import VisaIr
from ...ir.work import Engine, HbmDirection
from ...machine import Machine
from . import switch

__all__ = [
    "LayoutChoice",
    "coalesce_choices",
    "hbm_layout_choices",
    "layout_key",
    "relayout_choices",
]


@dataclass(frozen=True, slots=True)
class LayoutChoice:
    """Unified per-`Op` layout decision replacing `coalesce`/`layout_space`/`translayout`."""

    in_layouts: PyMapping[ValId, ValueType]
    out_layout: ValueType
    work: tuple[work.Item, ...] | None = None
    elided: bool = False


def layout_key(choice: LayoutChoice) -> tuple[tuple[tuple[int, str], ...], str, bool, int]:
    """Canonical hashable deduplication key for `Space.dedup` over `LayoutChoice`."""
    ins = tuple(sorted((int(vid), vt.format_rust()) for vid, vt in choice.in_layouts.items()))
    n_w = -1 if choice.work is None else len(choice.work)
    return (ins, choice.out_layout.format_rust(), choice.elided, n_w)


def coalesce_dm(
    dm: Dm, hbm: Hbm, sizes: PyMapping[str, int], machine: Machine, reverse: bool
) -> Dm | None:
    """Builds a `256 B`-burst coalesced `Dm` reachable via `InterTranspose`, or `None`."""
    eff, sector = {**dm.axis_sizes(), **sizes}, machine.chip.hbm.write_sector
    burst_b = dm.scalar.byte_size(contiguous_run(dm.element, hbm.element))
    elem_b = max(1, dm.scalar.byte_size(1))
    if burst_b <= 0 or burst_b >= sector or sector % elem_b != 0:
        return None
    target_elems = sector // elem_b
    el = dm.element
    if (
        not isinstance(el, Pair)
        or not isinstance(el.left, Symbol)
        or not isinstance(el.right, Modulo)
        or not isinstance(el.right.inner, Symbol)
    ):
        return None
    row_sym, col_sym, inner_e = el.left, el.right.inner, el.right.modulo
    if inner_e <= 0 or target_elems % inner_e != 0:
        return None
    factor = target_elems // inner_e
    col_sz = eff.get(col_sym.symbol, col_sym.size) or col_sym.size
    row_sz = eff.get(row_sym.symbol, row_sym.size) or row_sym.size
    if (
        factor <= 1
        or (factor & (factor - 1)) != 0
        or col_sz % target_elems != 0
        or row_sz < factor
        or row_sz % factor != 0
    ):
        return None
    inner_sl = Pair(
        left=Stride(inner=col_sym, stride=target_elems),
        right=Modulo(inner=row_sym, modulo=factor),
    )
    if isinstance(dm.slice, Stride) and dm.slice.inner == col_sym and dm.slice.stride == inner_e:
        new_sl: Mapping = inner_sl
    elif (
        isinstance(dm.slice, Pair)
        and isinstance(dm.slice.right, Stride)
        and dm.slice.right.inner == col_sym
        and dm.slice.right.stride == inner_e
    ):
        new_sl = Pair(left=dm.slice.left, right=inner_sl)
    else:
        return None
    new_el = Pair(
        left=Stride(inner=row_sym, stride=factor),
        right=Modulo(inner=col_sym, modulo=target_elems),
    )
    coal = dm.model_copy(update={"slice": new_sl, "element": new_el})
    cl_sl = machine.chip.cluster.pes * machine.chip.cluster.pe.slices
    if (
        coal.slice.allocated(eff) != dm.slice.allocated(eff)
        or coal.slice.allocated(eff) > cl_sl
        or coal.element.allocated(eff) != dm.element.allocated(eff)
    ):
        return None
    delta = (
        switch.SliceDelta(coal.slice, coal.element, dm.slice, dm.element)
        if reverse
        else switch.SliceDelta(dm.slice, dm.element, coal.slice, coal.element)
    )
    cfgs = switch.configs(delta, eff, machine)
    return coal if any(isinstance(c, InterTranspose) for c, _ in cfgs) else None


def coalesce_choices(
    op: Op, schedule: ScheduleIr, shape: Shape, machine: Machine
) -> tuple[LayoutChoice, ...]:
    """Proposes `256 B`-burst coalesced `LayoutChoice`s for sub-sector HBM reads and writes."""
    if not op.is_transfer or not op.outs:
        return ()
    base_in = {a.val: schedule.values[a.val] for a in op.args if isinstance(a, Val)}
    out_t = schedule.values[op.outs[0]]
    pe_sl, sector = machine.chip.cluster.pe.slices, machine.chip.hbm.write_sector
    ext = dict(shape.axes)

    if isinstance(out_t, Dm):
        hbm_in = next((t for t in base_in.values() if isinstance(t, Hbm)), None)
        if hbm_in is None or (coal := coalesce_dm(out_t, hbm_in, ext, machine, True)) is None:
            return ()
        eff = {**coal.axis_sizes(), **ext}
        act_cl = max(1, coal.cluster.allocated(eff))
        act_sl = act_cl * max(1, coal.slice.allocated(eff))
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        reps = act_cl if isinstance(coal.cluster, Broadcast) else 1
        it = work.Hbm(
            op.tag, max(1, coal.per_chip_size(eff)), sector,
            HbmDirection.READ, Engine.TDMA, act_cl, act_pe, act_sl, reps,
        )  # fmt: skip
        return (LayoutChoice(MappingProxyType(base_in), coal, (it,)),)

    if isinstance(out_t, Hbm):
        dm_pair = next(((vid, t) for vid, t in base_in.items() if isinstance(t, Dm)), None)
        if dm_pair is None:
            return ()
        dm_vid, dm_t = dm_pair
        if (coal := coalesce_dm(dm_t, out_t, ext, machine, False)) is None:
            return ()
        eff = {**coal.axis_sizes(), **ext}
        act_cl = max(1, coal.cluster.allocated(eff))
        act_sl = act_cl * max(1, coal.slice.allocated(eff))
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        it = work.Hbm(
            op.tag, max(1, coal.per_chip_size(eff)), sector,
            HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl,
        )  # fmt: skip
        return (LayoutChoice(MappingProxyType({**base_in, dm_vid: coal}), out_t, (it,)),)
    return ()


def hbm_layout_choices(
    op: Op, schedule: ScheduleIr, shape: Shape, machine: Machine
) -> tuple[LayoutChoice, ...]:
    """Proposes `256 B`-sector-aligned `Hbm` layouts for non-external HBM intermediates."""
    if not op.is_transfer or not op.outs:
        return ()
    out_vid = op.outs[0]
    ext_vids = frozenset(schedule.inputs) | frozenset(schedule.outputs)
    if out_vid in ext_vids:
        return ()
    for ai, _ in op.aliases:
        if isinstance(arg := op.args[ai], Val) and arg.val in ext_vids:
            return ()
    dst = schedule.values[out_vid]
    base_in = {a.val: schedule.values[a.val] for a in op.args if isinstance(a, Val)}
    src = next((t for t in base_in.values() if isinstance(t, Dm)), None)
    if not isinstance(dst, Hbm) or src is None or not isinstance(dst.element, Pair):
        return ()
    sector = machine.chip.hbm.write_sector
    if not (0 < src.scalar.byte_size(contiguous_run(src.element, dst.element)) < sector):
        return ()
    eff = {**src.axis_sizes(), **dst.axis_sizes(), **dict(shape.axes)}
    reordered = Pair(left=dst.element.right, right=dst.element.left)
    cand = dst.model_copy(update={"element": reordered})
    if src.scalar.byte_size(contiguous_run(src.element, cand.element)) < sector:
        return ()
    pe_sl = machine.chip.cluster.pe.slices
    act_cl = max(1, src.cluster.allocated(eff))
    act_sl = act_cl * max(1, src.slice.allocated(eff))
    act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
    it = work.Hbm(
        op.tag, max(1, src.per_chip_size(eff)), sector,
        HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl,
    )  # fmt: skip
    return (LayoutChoice(MappingProxyType(base_in), cand, (it,)),)


def relayout_choices(
    op: Op, schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine
) -> tuple[LayoutChoice, ...]:
    """Proposes DM -> HBM `Relayout` spill choices only on TDMA `Transfer` ops."""
    if not op.outs or op.aliases or not op.is_transfer or not isinstance(op.method, TdmaMethod):
        return ()
    out_vid = op.outs[0]
    if out_vid in schedule.inputs or out_vid in schedule.outputs:
        return ()
    out_t = schedule.values[out_vid]
    if not isinstance(out_t, Dm) or isinstance(out_t, Opaque):
        return ()
    eff = {**out_t.axis_sizes(), **dict(shape.axes)}
    tot_b = out_t.per_chip_size(eff)
    if tot_b <= 0:
        return ()
    base_in = {a.val: schedule.values[a.val] for a in op.args if isinstance(a, Val)}
    hbm_el = Pair(left=out_t.cluster, right=Pair(left=out_t.slice, right=out_t.element))
    hbm_out = Hbm(scalar=out_t.scalar, chip=out_t.chip, element=hbm_el)
    pe_sl = machine.chip.cluster.pe.slices
    act_cl = max(1, out_t.cluster.allocated(eff))
    act_sl = act_cl * max(1, out_t.slice.allocated(eff))
    act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
    spill = work.Hbm(
        f"{op.tag}_spill", tot_b, machine.chip.hbm.write_sector,
        HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl,
    )  # fmt: skip
    base_items = visa.ops[op.id].items if op.id in visa.ops else ()
    return (LayoutChoice(MappingProxyType(base_in), hbm_out, (*base_items, spill)),)
