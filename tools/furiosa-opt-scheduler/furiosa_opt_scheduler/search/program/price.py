"""Physical `ShapeCost` pricing via `cost/duration.py` and schedule-independent floor."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, replace

from ...cost.duration import duration
from ...cost.events import Shape, non_tiled_row_scale
from ...ir import work
from ...ir.mapping import DpePrecision
from ...ir.schedule import method as mt
from ...ir.schedule.ir import Dm, Hbm, Op, Opaque, Scaled, ScheduleIr, Trf, Val, ValueType, Vrf
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...ir.work import ComputeUnit, Engine, Memory
from ...machine import Compiler, Duration, Interval, Machine, MemoryContention
from ..space.sequence import collect_folds
from ..space.tensor import LayoutChoice, TransferPlan
from ..space.tiles import SELF_TILED_VRF_OPS
from .law import ResourceId
from .model import ShapeCost

__all__ = ["TilePriceCtx", "output_memory", "physical_floor", "price_edge", "price_op"]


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


def output_memory(val: ValueType, sizes: PyMapping[str, int]) -> Memory:
    """Computes physical `(dm, slice_dm, trf, vrf)` bytes occupied by `val` at `sizes`."""
    match val:
        case Hbm() | Opaque():
            return Memory()
        case Dm():
            return Memory(dm=val.per_chip_size(sizes), slice_dm=val.slice_size(sizes))
        case Trf():
            return Memory(trf=val.slice_size(sizes))
        case Vrf():
            return Memory(vrf=val.slice_size(sizes))
        case Scaled(data=d, scale=s):
            md, ms = output_memory(d, sizes), output_memory(s, sizes)
            return Memory(
                dm=md.dm + ms.dm,
                slice_dm=md.slice_dm + ms.slice_dm,
                trf=md.trf + ms.trf,
                vrf=md.vrf + ms.vrf,
            )
        case _:
            return Memory(dm=val.per_chip_size(sizes), slice_dm=val.slice_size(sizes))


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
            case work.Ve():
                u = tu or it.unit
                engs.add(ResourceId.SUB if u is ComputeUnit.SUB else ResourceId.MAIN)
                engs.add(ResourceId.VE)
            case work.Te():
                u = tu or ComputeUnit.MAIN
                engs.add(ResourceId.SUB if u is ComputeUnit.SUB else ResourceId.MAIN)
            case work.Hbm():
                engs.add(ResourceId.PDMA if it.channel is Engine.PDMA else ResourceId.TDMA)
                engs.update((ResourceId.HBM_BUS, ResourceId.DMA_FIFO, ResourceId.DM_PORT))
            case work.Switch():
                u = tu or it.unit
                engs.add(ResourceId.SWITCH)
                if u is ComputeUnit.SUB:
                    engs.add(ResourceId.SUB)
                elif u is ComputeUnit.MAIN:
                    engs.add(ResourceId.MAIN)
                else:
                    engs.add(ResourceId.TDMA)
            case work.Sram():
                if it.slice_bytes is not None:
                    u = tu or it.unit or ComputeUnit.MAIN
                    engs.add(ResourceId.SUB if u is ComputeUnit.SUB else ResourceId.MAIN)
                else:
                    engs.update((ResourceId.TDMA, ResourceId.DMA_FIFO))
            case work.Link():
                engs.update((ResourceId.PCIE, ResourceId.PDMA))
    return frozenset(engs)


def price_items(
    items: tuple[work.Item, ...],
    ratio: float,
    trips: int,
    method: mt.ExecMethod | None,
    target: tuple[Machine, Compiler],
) -> Interval:
    """Prices `items` by per-engine parallel `max` scaled by `ratio` and multiplied by `trips`."""
    machine, compiler = target
    tu = method.tu if isinstance(method, mt.DirectMethod | mt.SwitchMethod) else None
    by_eng: dict[Engine, Interval] = {}
    for it in items:
        cur = it.scale(ratio) if ratio != 1.0 else it
        if tu is not None and (
            isinstance(cur, work.Switch | work.Ve)
            or (isinstance(cur, work.Sram) and cur.slice_bytes is not None)
        ):
            cur = replace(cur, unit=tu)
        dur = duration(cur, MemoryContention.UNCONTENDED, machine, compiler)
        by_eng[cur.engine] = by_eng.get(cur.engine, Interval.ZERO) + dur
    total = Interval.ZERO
    for iv in by_eng.values():
        total = total.max(iv)
    return total * max(1, trips)


def price_op(
    op: Op, layout: LayoutChoice, method: mt.ExecMethod, visa: VisaIr, ctx: TilePriceCtx
) -> ShapeCost:
    """Prices one `(op, layout, method)` at `ctx` using `cost/duration.py`."""
    if layout.elided:
        return ShapeCost(Interval.ZERO, Memory(), Memory(), frozenset())
    ow = visa.work_for(op.id, op.origin)
    items = layout.work if layout.work is not None else (ow.items if ow is not None else ())
    ext, is_tiled = dict(ctx.shape.axes), ctx.base_tile > 0 and ctx.tile > 0
    vals = (*layout.in_layouts.values(), layout.out_layout)
    touches = bool(ctx.tile_sym) and any(
        not isinstance(v, Hbm | Opaque) and ctx.tile_sym in v.axes() for v in vals
    )
    ratio = (ctx.tile / ctx.base_tile) if (is_tiled and touches) else 1.0
    nt_scale = 1.0 if is_tiled else non_tiled_row_scale(vals, items, ext)
    dur = price_items(items, ratio, ctx.trips, method, (ctx.machine, ctx.compiler)) * nt_scale
    if ctx.tile > 0 and ctx.tile_sym:
        ext[ctx.tile_sym] = ctx.tile
    out_vt = (
        layout.out_layout.rescale(ctx.tile_sym, ctx.base_tile, ctx.tile)
        if ctx.tile > 0 and ctx.base_tile > 0 and ctx.tile != ctx.base_tile and ctx.tile_sym
        else layout.out_layout
    )
    out_mem = output_memory(out_vt, {**out_vt.axis_sizes(), **ext})
    raw_scr, vrf_r = (ow.scratch if ow is not None else Memory()), (
        1.0 if op.op in SELF_TILED_VRF_OPS else ratio
    )
    scr = raw_scr if ratio == 1.0 else Memory(
        dm=math.ceil(raw_scr.dm * ratio), slice_dm=math.ceil(raw_scr.slice_dm * ratio),
        trf=math.ceil(raw_scr.trf * ratio), vrf=math.ceil(raw_scr.vrf * vrf_r),
    )  # fmt: skip
    return ShapeCost(dur, out_mem, scr, item_engines(items, method))


def price_edge(plan: TransferPlan, dst: ValueType, ctx: TilePriceCtx) -> ShapeCost:
    """Prices one edge `TransferPlan` at `ctx` using `cost/duration.py`."""
    if not plan.items:
        return ShapeCost(Interval.ZERO, Memory(), Memory(), frozenset())
    ratio = ctx.tile / ctx.base_tile if ctx.base_tile > 0 and ctx.tile > 0 else 1.0
    method = plan.to_method()
    dur = price_items(plan.items, ratio, ctx.trips, method, (ctx.machine, ctx.compiler))
    ext = dict(ctx.shape.axes)
    if ctx.tile > 0 and ctx.tile_sym:
        ext[ctx.tile_sym] = ctx.tile
    dst_vt = (
        dst.rescale(ctx.tile_sym, ctx.base_tile, ctx.tile)
        if ctx.tile > 0 and ctx.base_tile > 0 and ctx.tile != ctx.base_tile and ctx.tile_sym
        else dst
    )
    out_m = output_memory(dst_vt, {**dst_vt.axis_sizes(), **ext})
    return ShapeCost(dur, out_m, Memory(), item_engines(plan.items, method))


def physical_floor(schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine) -> Duration:
    """Computes a sound physical roofline floor from `VisaIr` + `Machine` ceilings at `shape`."""
    folds = collect_folds(schedule)
    ext = dict(shape.axes)
    fold_trips: dict[int, int] = {}
    for f in folds:
        if f.tile is not None and f.tile > 0:
            ax_ext = ext.get(f.axis, f.tile)
            fold_trips[f.fold_id] = max(1, (ax_ext + f.tile - 1) // f.tile)
        else:
            fold_trips[f.fold_id] = 1
    op_trips: dict[int, int] = {}
    tiled_ops: set[int] = set()
    for f in folds:
        for oid in f.direct_op_ids:
            op_trips[int(oid)] = fold_trips[f.fold_id]
            if f.tile is not None and f.tile > 0:
                tiled_ops.add(int(oid))

    chip = machine.chip
    dpe_hw = chip.cluster.pe.tu.dpe
    ve_hw = chip.cluster.pe.tu.ve
    hbm_b = dpe_us = ve_us = link_b = 0.0
    for op in collect_ops(schedule.body):
        ow = visa.work_for(op.id, op.origin)
        if ow is None:
            continue
        tr = float(op_trips.get(int(op.id), 1))
        if int(op.id) not in tiled_ops:
            op_vals = (
                *(schedule.values[a.val] for a in op.args if isinstance(a, Val)),
                *(schedule.values[o] for o in op.outs),
            )
            tr *= non_tiled_row_scale(op_vals, ow.items, ext)
        for it in ow.items:
            match it:
                case work.Hbm():
                    hbm_b += it.bytes_count * tr
                case work.Dpe():
                    is_fp8 = it.dtype.dpe_precision == DpePrecision.FP8
                    pk = dpe_hw.peak_fp8 if is_fp8 else dpe_hw.peak_bf16
                    dpe_us += (it.macs / pk) * 1e6 * tr
                case work.Ve():
                    pk = chip.slices * ve_hw.ways_for(it.dtype.bits) * chip.tcp_clock
                    ve_us += (it.ops / pk) * 1e6 * tr
                case work.Link():
                    link_b += it.bytes_count * tr
                case work.Te() | work.Sram() | work.Switch():
                    pass
    hbm_us = (hbm_b / chip.hbm.peak) * 1e6 if chip.hbm.peak > 0 else 0.0
    link_us = (link_b / machine.interconnect.peak) * 1e6 if link_b > 0 else 0.0
    return Duration(max(0.001, hbm_us, dpe_us, ve_us, link_us))
