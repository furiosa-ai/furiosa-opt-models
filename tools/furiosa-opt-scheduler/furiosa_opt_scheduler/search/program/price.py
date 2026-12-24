"""Physical `ShapeCost` pricing via `cost/duration.py` and schedule-independent floor."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, replace

from ...cost.duration import duration
from ...cost.events import Shape
from ...cost.scaling import non_tiled_item_scale, non_tiled_row_scale
from ...cost.transfer_synth import switch_work_tuple, synth_op_items
from ...ir import work
from ...ir.mapping import DpePrecision
from ...ir.schedule import method as mt
from ...ir.schedule.ir import Hbm, Op, Opaque, Scaled, ScheduleIr, Trf, Val, ValueType, Vrf
from ...ir.schedule.rewrite.axis_sem import axis_extent
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.control_eval import eval_body
from ...ir.visa.ir import VisaIr
from ...ir.work import ComputeUnit, Engine, Memory
from ...machine import Compiler, Duration, Interval, Machine, MemoryContention
from ...result import Ok
from ..space.operand import LayoutChoice
from ..space.sequence import collect_folds
from ..space.tiles import SELF_TILED_VRF_OPS
from .law import ResourceId, ppn_subunits
from .model import ShapeCost
from .records import TransferPlan

__all__ = [
    "TilePriceCtx", "output_memory", "output_ppn", "physical_floor", "price_edge", "price_op",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class TilePriceCtx:
    """Loop-geometry scaling context for one `(fold, tile, shape, hoist)` pricing point."""

    tile: int
    base_tile: int
    tile_sym: str
    trips: int
    shape: Shape
    machine: Machine
    compiler: Compiler


def output_ppn(
    val: ValueType, sizes: PyMapping[str, int], ppn_b: int, ppn_u: int, slice_page_b: int = 0
) -> int:
    """Computes page-aligned DM PPN subunits across separate `Dm` allocations in `val`."""
    if isinstance(val, Hbm | Opaque | Trf | Vrf):
        return 0
    if isinstance(val, Scaled):
        return output_ppn(val.data, sizes, ppn_b, ppn_u, slice_page_b) + output_ppn(
            val.scale, sizes, ppn_b, ppn_u, slice_page_b
        )
    if slice_page_b > 0:
        return max(
            ppn_subunits(val.per_chip_size(sizes), ppn_b, ppn_u),
            ppn_subunits(val.slice_size(sizes), slice_page_b, ppn_u),
        )
    return ppn_subunits(val.per_chip_size(sizes), ppn_b, ppn_u)


def output_memory(
    val: ValueType, sizes: PyMapping[str, int], chip_slices: int = 0, trf_half: int = 0
) -> Memory:
    """Computes physical `(dm, slice_dm, trf, vrf)` bytes occupied by `val` at `sizes`."""
    if isinstance(val, Hbm | Opaque):
        return Memory()
    if isinstance(val, Trf | Vrf):
        sz = val.slice_size(sizes)
        if isinstance(val, Trf):
            trf_b = (
                ((sz + trf_half - 1) // trf_half) * trf_half if (trf_half > 0 and sz > 0) else sz
            )
            return Memory(trf=trf_b)
        return Memory(vrf=sz)
    if isinstance(val, Scaled):
        return output_memory(val.data, sizes, chip_slices, trf_half).combine(
            output_memory(val.scale, sizes, chip_slices, trf_half)
        )
    sl_b = val.slice_size(sizes)
    pc_b = val.per_chip_size(sizes)
    dm_b = max(pc_b, sl_b * chip_slices) if chip_slices > 0 else pc_b
    return Memory(dm=dm_b, slice_dm=sl_b)


def item_engines(
    items: tuple[work.Item, ...], method: mt.ExecMethod | None
) -> frozenset[ResourceId]:
    """Derives the exact set of hardware engine `ResourceId`s consumed by `items` + `method`."""
    engs: set[ResourceId] = set()
    tu: ComputeUnit | None = None
    match method:
        case mt.DirectMethod(tu=u) | mt.SwitchMethod(tu=u):
            tu = u
        case mt.TdmaMethod() | mt.HbmMulticastMethod():
            engs.add(ResourceId.TDMA)
        case mt.PdmaMethod():
            engs.add(ResourceId.PDMA)
        case mt.ClusterSwapMethod():
            engs.update((ResourceId.TDMA, ResourceId.SWITCH))
        case None:
            pass
    for it in items:
        match it:
            case work.Dpe():
                engs.update((ResourceId.MAIN, ResourceId.DPE, ResourceId.DM_PORT))
                if it.occupies_ve:
                    engs.add(ResourceId.VE)
                if it.fetch is not None:
                    engs.add(ResourceId.SWITCH)
            case work.Ve():
                engs.add(ResourceId.SUB if (tu or it.unit) is ComputeUnit.SUB else ResourceId.MAIN)
                engs.add(ResourceId.VE)
                if it.inter_slice:
                    engs.add(ResourceId.SWITCH)
            case work.Te():
                engs.add(ResourceId.SUB if (tu or it.unit) is ComputeUnit.SUB else ResourceId.MAIN)
            case work.Hbm():
                if it.channel is Engine.PDMA:
                    engs.update((ResourceId.PDMA, ResourceId.HBM_BUS, ResourceId.DM_PORT))
                else:
                    engs.update(
                        (
                            ResourceId.TDMA,
                            ResourceId.HBM_BUS,
                            ResourceId.DMA_FIFO,
                            ResourceId.DM_PORT,
                        )
                    )
            case work.Switch():
                u = tu or it.unit
                engs.add(ResourceId.SWITCH)
                engs.add(
                    ResourceId.SUB
                    if u is ComputeUnit.SUB
                    else ResourceId.MAIN
                    if u is ComputeUnit.MAIN
                    else ResourceId.TDMA
                )
            case work.Sram():
                if it.slice_bytes is not None:
                    u = tu or it.unit or ComputeUnit.MAIN
                    engs.add(ResourceId.SUB if u is ComputeUnit.SUB else ResourceId.MAIN)
                else:
                    engs.update((ResourceId.TDMA, ResourceId.DMA_FIFO))
            case work.Link():
                ch = (
                    Engine.PDMA
                    if isinstance(method, mt.PdmaMethod)
                    else Engine.TDMA
                    if isinstance(method, mt.TdmaMethod)
                    else it.channel
                )
                if ch is Engine.TDMA:
                    engs.update((ResourceId.PCIE, ResourceId.TDMA, ResourceId.MAIN))
                else:
                    engs.update((ResourceId.PCIE, ResourceId.PDMA))
    return frozenset(engs)


def price_items(
    items: tuple[work.Item, ...], ratio: float, trips: int,
    method: mt.ExecMethod | None, target: tuple[Machine, Compiler],
) -> Interval:  # fmt: skip
    """Prices `items` by per-engine parallel `max` scaled by `ratio` and multiplied by `trips`."""
    if trips <= 0:
        return Interval.ZERO
    machine, compiler = target
    tu = method.tu if isinstance(method, mt.DirectMethod | mt.SwitchMethod) else None
    by_eng: dict[Engine, Interval] = {}
    for it in items:
        cur = it.scale(ratio) if ratio != 1.0 else it
        if tu is not None and (
            isinstance(cur, work.Switch | work.Ve | work.Te)
            or (isinstance(cur, work.Sram) and cur.slice_bytes is not None)
        ):
            cur = replace(cur, unit=tu)
        if isinstance(cur, work.Link) and isinstance(method, mt.TdmaMethod | mt.PdmaMethod):
            ch = Engine.PDMA if isinstance(method, mt.PdmaMethod) else Engine.TDMA
            kd = work.LinkKind.PCIE if ch is Engine.PDMA else work.LinkKind.CHIP_SYNC
            cur = replace(cur, channel=ch, kind=kd)
        dur = duration(cur, MemoryContention.UNCONTENDED, machine, compiler)
        by_eng[cur.engine] = by_eng.get(cur.engine, Interval.ZERO) + dur
    total = Interval.ZERO
    for iv in by_eng.values():
        total = total.max(iv)
    return total * trips


def price_op(
    op: Op, layout: LayoutChoice, method: mt.ExecMethod, visa: VisaIr, ctx: TilePriceCtx
) -> ShapeCost:
    """Prices one `(op, layout, method)` at `ctx` using `cost/duration.py`."""
    if layout.elided or ctx.trips <= 0:
        return ShapeCost(Interval.ZERO, Memory(), Memory(), frozenset())
    ow, ln = visa.work_for(op.id, op.origin), ctx.shape.launch
    bound = (
        eval_body(ow.control, ln, visa.digest)
        if layout.work is None and ow is not None and ow.control and ln is not None
        else None
    )
    items = (
        bound.value if isinstance(bound, Ok)
        else layout.work if layout.work is not None else (ow.items if ow is not None else ())
    )  # fmt: skip
    ext, is_tiled = dict(ctx.shape.axes), ctx.base_tile > 0 and ctx.tile > 0
    if op.is_transfer and isinstance(method, mt.SwitchMethod):
        ref_ext = {**ext, **(ow.axes if ow is not None and ow.axes and layout.work is None else {})}
        expected = synth_op_items(
            op, layout.in_layouts, layout.out_layout, method, (ref_ext, ctx.machine)
        )
        exp_sw = switch_work_tuple(expected)
        if not items or (exp_sw and switch_work_tuple(items) != exp_sw):
            items = expected
    elif not items:
        items = synth_op_items(op, layout.in_layouts, layout.out_layout, method, (ext, ctx.machine))
    out_vts = tuple(layout.out_for(v) for v in op.outs) if op.outs else (layout.out_layout,)
    vals, sym = (*layout.in_layouts.values(), *out_vts), ctx.tile_sym
    touches = bool(sym) and any(not isinstance(v, Hbm | Opaque) and sym in v.axes() for v in vals)
    base_t = (
        ow.axes.get(sym, ctx.base_tile)
        if (ow is not None and ow.axes and layout.work is None and items is ow.items)
        else ctx.base_tile
    )
    ratio = (ctx.tile / base_t) if (is_tiled and touches and base_t > 0) else 1.0
    if ow is not None and ow.axes and not isinstance(bound, Ok):
        cur_ax: dict[str, int] = {}
        for v in vals:
            if not isinstance(v, Hbm | Opaque):
                for sk, sv in v.axis_sizes().items():
                    cur_ax[sk] = max(cur_ax.get(sk, 0), sv)
        for sk, tgt in cur_ax.items():
            if sk != sym and (ref := ow.axes.get(sk, 0)) > 0 and tgt != ref:
                ratio *= tgt / ref
    if is_tiled or isinstance(bound, Ok):
        dur = price_items(items, ratio, ctx.trips, method, (ctx.machine, ctx.compiler))
    elif ext.get("Context", 0) > 0:
        ref_ax = ow.axes if ow is not None else None
        scaled_its = tuple(
            it.scale(s_f) if (s_f := non_tiled_item_scale(vals, it, ext, ref_ax)) != 1.0 else it
            for it in items
        )
        dur = price_items(scaled_its, ratio, ctx.trips, method, (ctx.machine, ctx.compiler))
    else:
        nt_s = non_tiled_row_scale(vals, items, ext)
        dur = price_items(items, ratio, ctx.trips, method, (ctx.machine, ctx.compiler)) * nt_s
    if ctx.tile > 0 and sym:
        ext[sym] = ctx.tile
    re_t = ctx.tile > 0 and ctx.base_tile > 0 and ctx.tile != ctx.base_tile and bool(sym)
    ppn_cfg = (
        ctx.compiler.ppn_bytes(ctx.machine),
        ctx.compiler.dm_ppn_subunits,
        ctx.machine.chip.cluster.pe.sram.page,
    )
    chip_sl = ctx.machine.chip.slices if ctx.compiler.enforce_ppn else 0
    trf_half = ctx.machine.chip.cluster.pe.sram.trf // 2 if ctx.compiler.enforce_ppn else 0
    tot_mem = Memory()
    raw_trf_out = 0
    tot_ppn = 0
    for ol in out_vts:
        out_vt = ol.rescale(sym, ctx.base_tile, ctx.tile) if re_t else ol
        eff_o = {**out_vt.axis_sizes(), **ext}
        tot_mem = tot_mem.combine(output_memory(out_vt, eff_o, chip_sl, trf_half))
        raw_trf_out += output_memory(out_vt, eff_o, 0, 0).trf
        if ctx.compiler.enforce_ppn:
            tot_ppn += output_ppn(out_vt, eff_o, *ppn_cfg)
    raw_scr = ow.scratch if ow is not None else Memory()
    scr_sl = math.ceil(raw_scr.slice_dm * ratio) if ratio != 1.0 else raw_scr.slice_dm
    scr_dm_r = math.ceil(raw_scr.dm * ratio) if ratio != 1.0 else raw_scr.dm
    scr_dm = max(scr_dm_r, scr_sl * chip_sl) if chip_sl > 0 else scr_dm_r
    scr_trf_r = math.ceil(raw_scr.trf * ratio) if ratio != 1.0 else raw_scr.trf
    scr_trf = max(0, scr_trf_r - raw_trf_out) if (op.is_transfer and raw_trf_out > 0) else scr_trf_r
    vrf_cap = ctx.machine.chip.cluster.pe.sram.vrf // 2
    if op.op in SELF_TILED_VRF_OPS and ratio > 1.0:
        scr_vrf = min(vrf_cap, math.ceil(raw_scr.vrf * ratio))
    elif op.op not in SELF_TILED_VRF_OPS and ratio != 1.0:
        scr_vrf = math.ceil(raw_scr.vrf * ratio)
    else:
        scr_vrf = raw_scr.vrf
    scr = Memory(dm=scr_dm, slice_dm=scr_sl, trf=scr_trf, vrf=scr_vrf)
    return ShapeCost(dur, tot_mem, scr, item_engines(items, method), tot_ppn)


def price_edge(plan: TransferPlan, dst: ValueType, ctx: TilePriceCtx) -> ShapeCost:
    """Prices one edge `TransferPlan` at `ctx` using `cost/duration.py`."""
    if not plan.items or ctx.trips <= 0:
        return ShapeCost(Interval.ZERO, Memory(), Memory(), frozenset())
    ratio = ctx.tile / ctx.base_tile if ctx.base_tile > 0 and ctx.tile > 0 else 1.0
    method = plan.to_method()
    dur = price_items(plan.items, ratio, ctx.trips, method, (ctx.machine, ctx.compiler))
    ext = dict(ctx.shape.axes)
    if ctx.tile > 0 and ctx.tile_sym:
        ext[ctx.tile_sym] = ctx.tile
    re_t = ctx.tile > 0 and ctx.base_tile > 0 and ctx.tile != ctx.base_tile and bool(ctx.tile_sym)
    dst_vt = dst.rescale(ctx.tile_sym, ctx.base_tile, ctx.tile) if re_t else dst
    eff_d = {**dst_vt.axis_sizes(), **ext}
    ppn_cfg = (
        ctx.compiler.ppn_bytes(ctx.machine),
        ctx.compiler.dm_ppn_subunits,
        ctx.machine.chip.cluster.pe.sram.page,
    )
    chip_sl = ctx.machine.chip.slices if ctx.compiler.enforce_ppn else 0
    trf_half = ctx.machine.chip.cluster.pe.sram.trf // 2 if ctx.compiler.enforce_ppn else 0
    oppn = output_ppn(dst_vt, eff_d, *ppn_cfg) if ctx.compiler.enforce_ppn else 0
    engs = item_engines(plan.items, method)
    return ShapeCost(dur, output_memory(dst_vt, eff_d, chip_sl, trf_half), Memory(), engs, oppn)


def physical_floor(schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine) -> Duration:
    """Computes a sound physical roofline floor from `VisaIr` + `Machine` ceilings at `shape`."""
    folds, ext = collect_folds(schedule), dict(shape.axes)
    op_trips: dict[int, int] = {}
    tiled_ops: set[int] = set()
    for f in folds:
        ft = f.tile if f.tile and f.tile > 0 else 0
        ax_ext = ext.get(f.axis, axis_extent(schedule, f.axis) or ft)
        tr_f = max(1, (ax_ext + ft - 1) // ft) if ft else 1
        for oid in f.direct_op_ids:
            op_trips[int(oid)] = tr_f
            if ft:
                tiled_ops.add(int(oid))
    chip = machine.chip
    dpe_hw, ve_hw = chip.cluster.pe.tu.dpe, chip.cluster.pe.tu.ve
    hbm_b = dpe_us = ve_us = link_b = 0.0
    for op in collect_ops(schedule.body):
        if (ow := visa.work_for(op.id, op.origin)) is None:
            continue
        tr = float(op_trips.get(int(op.id), 1))
        is_nt = int(op.id) not in tiled_ops
        op_vals = (
            (
                *(schedule.values[a.val] for a in op.args if isinstance(a, Val)),
                *(schedule.values[o] for o in op.outs),
            )
            if is_nt
            else ()
        )
        ref_ax = ow.axes
        for it in ow.items:
            it_tr = (
                tr * non_tiled_item_scale(op_vals, it, ext, ref_ax)
                if (is_nt and ext.get("Context", 0) > 0)
                else tr * non_tiled_row_scale(op_vals, ow.items, ext)
                if is_nt
                else tr
            )
            if isinstance(it, work.Hbm):
                hbm_b += it.bytes_count * it_tr
            elif isinstance(it, work.Dpe):
                fp8 = it.dtype.dpe_precision == DpePrecision.FP8
                dpe_us += (it.macs / (dpe_hw.peak_fp8 if fp8 else dpe_hw.peak_bf16)) * 1e6 * it_tr
            elif isinstance(it, work.Ve):
                ve_pk = chip.slices * ve_hw.ways_for(it.dtype.bits) * chip.tcp_clock
                ve_us += (it.ops / ve_pk) * 1e6 * it_tr
            elif isinstance(it, work.Link):
                link_b += it.bytes_count * it_tr
    hbm_us = (hbm_b / chip.hbm.peak) * 1e6 if chip.hbm.peak > 0 else 0.0
    link_us = (link_b / machine.interconnect.peak) * 1e6 if machine.interconnect.peak > 0 else 0.0
    return Duration(max(0.001, hbm_us, dpe_us, ve_us, link_us))
