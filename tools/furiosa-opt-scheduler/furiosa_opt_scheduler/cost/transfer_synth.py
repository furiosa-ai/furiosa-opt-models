"""Synthetic `work.Item` derivation for `Transfer` ops across all `ExecMethod`s."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ..ir import work
from ..ir.mapping import (
    Broadcast,
    Mapping,
    Modulo,
    Padding,
    Pair,
    Resize,
    Shift,
    Stride,
    Symbol,
    UnaryMapping,
    contiguous_run,
)
from ..ir.schedule import ir as sc
from ..ir.schedule import method as mt
from ..ir.work import ComputeUnit, Engine, HbmCliff, HbmDirection, MemorySpace
from ..machine import Machine
from .route import component_switch_config

__all__ = [
    "broadcast_replicas",
    "hbm_read_cliff",
    "switch_params",
    "switch_work_tuple",
    "synth_component_copy",
    "synth_op_items",
    "synth_transfer_items",
]


def broadcast_replicas(node: Mapping) -> int:
    """Computes total broadcast replication factor across a `Mapping` tree."""
    match node:
        case Broadcast(size=n):
            return max(1, n)
        case Pair(left=lf, right=rt):
            return broadcast_replicas(lf) * broadcast_replicas(rt)
        case _:
            return 1


def inner_radix(node: Mapping) -> tuple[str, int, int, bool] | None:
    """Returns innermost active `(symbol, stride, extent, is_modulo)` of `node`, or `None`."""

    def flatten(cur: Mapping) -> list[Mapping]:
        if isinstance(cur, Pair):
            return [*flatten(cur.left), *flatten(cur.right)]
        if isinstance(cur, Padding):
            return flatten(cur.inner)
        return [cur]

    def radix(cur: Mapping) -> tuple[str, int, int] | None:
        match cur:
            case Symbol(symbol=sym, size=sz):
                return (sym, 1, sz) if sz > 0 else None
            case Modulo(inner=inner, modulo=m):
                r = radix(inner)
                return (r[0], r[1], min(r[2], m) if r[2] > 0 else m) if r is not None else None
            case Stride(inner=inner, stride=s):
                r = radix(inner)
                return (r[0], r[1] * s, (r[2] + s - 1) // s) if r is not None else None
            case Padding(inner=inner) | Shift(axis=inner):
                return radix(inner)
            case Resize(inner=inner, resize=n):
                r = radix(inner)
                return (r[0], r[1], n) if r is not None else None
            case _:
                return None

    for fac in reversed(flatten(node)):
        if fac.active_size() > 1:
            r = radix(fac)
            return (*r, isinstance(fac, Modulo)) if r is not None else None
    return None


def hbm_read_cliff(hbm_t: sc.Hbm, dm_t: sc.Dm, sizes: PyMapping[str, int]) -> HbmCliff:
    """Detects algebraic HBM->DM read cliffs (double-padded slice, `HbmChunk > DmKSlice`)."""

    def count_paddings(node: Mapping) -> int:
        match node:
            case Padding(inner=inner):
                return 1 + count_paddings(inner)
            case Pair(left=lf, right=rt):
                return count_paddings(lf) + count_paddings(rt)
            case UnaryMapping(inner=inner):
                return count_paddings(inner)
            case Shift(axis=ax):
                return count_paddings(ax)
            case _:
                return 0

    if count_paddings(dm_t.cluster) + count_paddings(dm_t.slice) >= 2:
        return HbmCliff.DOUBLE_PADDED
    if (
        isinstance(hbm_t.element, Pair)
        and isinstance(hbm_t.element.left, Symbol)
        and dm_t.scalar.byte_size(hbm_t.element.right.allocated(sizes)) > 16 * 1024
        and bool(dm_t.cluster.axes() & hbm_t.element.right.axes())
        and not (dm_t.cluster.axes() & hbm_t.element.left.axes())
        and dm_t.scalar.byte_size(contiguous_run(dm_t.element, hbm_t.element))
        < dm_t.slice_size(sizes)
    ):
        return HbmCliff.ORDER_MISMATCH
    hr, dr = inner_radix(hbm_t.element), inner_radix(dm_t.element)
    if (
        hr is not None
        and dr is not None
        and hr[3]
        and hr[0] == dr[0]
        and hr[1] == 1
        and dr[1] == 1
        and hr[2] > dr[2]
        and dm_t.element.allocated(sizes) > dr[2]
    ):
        return HbmCliff.STRIDED_CHUNK
    return HbmCliff.NONE


def switch_work_tuple(items: tuple[work.Item, ...]) -> tuple[tuple[object, ...], ...]:
    """Extracts the complete ordered `work.Switch` conservation tuple for exact parity checks."""
    return tuple(
        (
            it.config,
            it.unit,
            it.slice1,
            it.slice0,
            it.time0,
            it.ring_size,
            it.slice_bytes,
            it.bytes_count,
        )
        for it in items
        if isinstance(it, work.Switch)
    )


def switch_params(cfg: mt.SwitchConfig, pes: int) -> tuple[int, int | None]:
    """Extracts `(ring_size, slice0)` parameters from `cfg` for `work.Switch`."""
    match cfg:
        case mt.Forwarding():
            return 1, None
        case mt.CustomBroadcast(ring_size=r):
            return r, None
        case mt.InterTranspose(slice1=s1, slice0=s0_v) | mt.Broadcast01(slice1=s1, slice0=s0_v):
            return min(pes, max(2, s1)), s0_v
        case mt.TransposedBroadcast1(slice1=s1_v, slice0=s0_v):
            return max(1, s1_v * s0_v), s0_v
        case mt.Broadcast1(slice1=s1_v, slice0=s0_v):
            return max(1, s1_v * s0_v), s0_v
        case mt.Transpose(slice1=s1, slice0=s0_v):
            return max(1, s1 * s0_v), s0_v


def synth_transfer_items(
    src_v: sc.ValueType,
    dst_v: sc.ValueType,
    method: mt.ExecMethod,
    origin: str,
    target: tuple[PyMapping[str, int], Machine],
) -> tuple[work.Item, ...]:
    """Derives synthetic `work.Item`s for `Transfer(src_v -> dst_v)` under `method`."""
    extents, machine = target
    pe_sl, pes = machine.chip.cluster.pe.slices, machine.chip.cluster.pes

    def coords(t: sc.UnscaledTensor) -> tuple[MemorySpace, Mapping | None, Mapping | None]:
        match t:
            case sc.Hbm():
                return MemorySpace.HBM, None, None
            case sc.Dm() | sc.Dpe():
                return MemorySpace.DM, t.cluster, t.slice
            case sc.Trf():
                return MemorySpace.TRF, t.cluster, t.slice
            case sc.Vrf():
                return MemorySpace.VRF, t.cluster, t.slice
            case sc.Spm():
                return MemorySpace.SPM, t.cluster, t.pe

    def chip_bytes(t: sc.UnscaledTensor, sizes: PyMapping[str, int]) -> int:
        if isinstance(t, sc.Trf | sc.Vrf):
            return t.cluster.logical(sizes) * t.slice.logical(sizes) * t.slice_size(sizes)
        return t.per_chip_size(sizes)

    def hbm_burst(on_chip: sc.UnscaledTensor, hbm_t: sc.Hbm, sizes: PyMapping[str, int]) -> int:
        sl_b = max(1, on_chip.slice_size(sizes))
        if isinstance(on_chip, sc.Dm) and (on_chip.element.axes() & hbm_t.element.axes()):
            run_b = on_chip.scalar.byte_size(contiguous_run(on_chip.element, hbm_t.element))
            return max(1, min(sl_b, run_b))
        return sl_b

    def hbm_row_stride(
        on_chip: sc.UnscaledTensor, hbm_t: sc.Hbm, burst: int, sizes: PyMapping[str, int]
    ) -> int | None:
        if (
            isinstance(on_chip, sc.Dm)
            and isinstance(hbm_t.element, Pair)
            and isinstance(hbm_t.element.left, Symbol)
            and burst < on_chip.slice_size(sizes)
        ):
            return on_chip.scalar.byte_size(hbm_t.element.right.allocated(sizes))
        return None

    def synth(
        src: sc.ValueType, dst: sc.ValueType, cur_method: mt.ExecMethod, force_eq: bool = False
    ) -> tuple[work.Item, ...]:
        if isinstance(src, sc.Opaque) or isinstance(dst, sc.Opaque):
            return ()
        if src == dst and not force_eq:
            return ()
        if isinstance(src, sc.Scaled) and isinstance(dst, sc.Scaled):
            if isinstance(cur_method, mt.SwitchMethod):
                d_sz: PyMapping[str, int] = {
                    **src.data.axis_sizes(),
                    **dst.data.axis_sizes(),
                    **extents,
                }
                s_sz: PyMapping[str, int] = {
                    **src.scale.axis_sizes(),
                    **dst.scale.axis_sizes(),
                    **extents,
                }
                d_cfg = (
                    component_switch_config(src.data, dst.data, d_sz, machine) or cur_method.switch
                )
                s_cfg = (
                    component_switch_config(src.scale, dst.scale, s_sz, machine)
                    or cur_method.switch
                )
                d_m = mt.SwitchMethod(tu=cur_method.tu, switch=d_cfg)
                s_m = mt.SwitchMethod(tu=cur_method.tu, switch=s_cfg)
                return (
                    *synth(src.data, dst.data, d_m, True),
                    *synth(src.scale, dst.scale, s_m, True),
                )
            return (
                *synth(src.data, dst.data, cur_method, True),
                *synth(src.scale, dst.scale, cur_method, True),
            )
        if (
            isinstance(src, sc.Scaled)
            and isinstance(dst, sc.Vrf)
            and isinstance(src.scale, sc.Dm)
            and src.scale.scalar == dst.scalar
        ):
            return synth(src.scale, dst, cur_method, force_eq)
        if isinstance(src, sc.Scaled) or isinstance(dst, sc.Scaled):
            return ()
        sizes: PyMapping[str, int] = {**src.axis_sizes(), **dst.axis_sizes(), **extents}
        s_sp, s_cl, s_sl = coords(src)
        d_sp, d_cl, d_sl = coords(dst)
        s_cl_sz = max(1, s_cl.allocated(sizes)) if s_cl is not None else 1
        d_cl_sz = max(1, d_cl.allocated(sizes)) if d_cl is not None else 1
        s_sl_sz = max(1, s_sl.allocated(sizes)) if s_sl is not None else 1
        d_sl_sz = max(1, d_sl.allocated(sizes)) if d_sl is not None else 1
        act_cl, act_sl = max(s_cl_sz, d_cl_sz), max(s_cl_sz * s_sl_sz, d_cl_sz * d_sl_sz)
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        total_b = max(1, chip_bytes(src, sizes), chip_bytes(dst, sizes))
        slice_b = max(1, dst.slice_size(sizes))
        reg_fill: tuple[work.Item, ...] = (
            (
                work.Sram(
                    origin, total_b, act_pe, False, act_sl,
                    slice_bytes=slice_b, unit=ComputeUnit.SUB,
                ),
            )
            if d_sp in (MemorySpace.TRF, MemorySpace.VRF) else ()
        )  # fmt: skip
        match cur_method:
            case mt.PdmaMethod():
                chips = max(2, src.chip.allocated(sizes), dst.chip.allocated(sizes))
                dst_b = max(1, chip_bytes(dst, sizes))
                return (work.Link(origin, dst_b, chips, work.LinkKind.PCIE, channel=Engine.PDMA),)
            case mt.HbmMulticastMethod():
                src_b = max(1, chip_bytes(src, sizes))
                dl = max(1, d_sl.logical(sizes)) if d_sl is not None else 1
                sl = max(1, s_sl.logical(sizes)) if s_sl is not None else 1
                reps = max(2, act_cl if s_sl == d_sl else max(2, dl // sl, d_sl_sz // s_sl_sz))
                w_b = max(1, src.slice_size(sizes))
                r_b = max(1, dst.slice_size(sizes))
                mc_cliff = HbmCliff.NONE
                if (
                    isinstance(src, sc.Dm | sc.Hbm)
                    and isinstance(dst, sc.Dm)
                    and (src.element.axes() & dst.element.axes())
                ):
                    sr_r, dr_r = inner_radix(src.element), inner_radix(dst.element)
                    if sr_r is not None and dr_r is not None and sr_r[0] != dr_r[0]:
                        mc_cliff = HbmCliff.ORDER_MISMATCH
                        run_b = dst.scalar.byte_size(contiguous_run(dst.element, src.element))
                        r_b = max(1, min(8, run_b))
                w_it = work.Hbm(
                    origin, src_b, w_b, HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
                )
                r_it = work.Hbm(
                    origin, src_b, r_b, HbmDirection.READ, Engine.TDMA,
                    act_cl, act_pe, act_sl, reps, cliff=mc_cliff,
                )  # fmt: skip
                return (w_it, r_it, *reg_fill)
            case mt.ClusterSwapMethod():
                return (
                    work.Switch(origin, total_b, max(2, act_cl), "ClusterSwap"),
                    work.Sram(origin, total_b, act_pe, True, act_sl),
                    *reg_fill,
                )
            case mt.SwitchMethod(tu=u, switch=cfg):
                ring, s0 = switch_params(cfg, pes)
                s1 = cfg.slice1 if isinstance(cfg, mt.SliceSwitch) else None
                t0 = cfg.time0 if isinstance(cfg, mt.InterTranspose | mt.Broadcast01) else 1
                sw_sl = (
                    max(1, src.slice_size(sizes), slice_b)
                    if isinstance(cfg, mt.TransposedBroadcast1 | mt.Broadcast01)
                    else max(1, src.slice_size(sizes))
                )
                return (
                    work.Switch(origin, total_b, ring, cfg.kind, s0, sw_sl, u, slice1=s1, time0=t0),
                )
            case mt.DirectMethod(tu=u):
                if d_sp is MemorySpace.DM and s_sp is MemorySpace.DM and (src != dst or force_eq):
                    return (
                        work.Sram(
                            origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b * 2, unit=u
                        ),
                    )
                if d_sp not in (MemorySpace.TRF, MemorySpace.VRF):
                    return ()
                return (
                    work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b, unit=u),
                )
            case mt.TdmaMethod():
                if src.chip != dst.chip and isinstance(src, sc.Dm) and isinstance(dst, sc.Dm):
                    chips = max(2, src.chip.allocated(sizes), dst.chip.allocated(sizes))
                    dst_b = max(1, chip_bytes(dst, sizes))
                    return (
                        work.Link(
                            origin, dst_b, chips, work.LinkKind.CHIP_SYNC, channel=Engine.TDMA
                        ),
                    )
                if isinstance(src, sc.Hbm) and isinstance(dst, sc.Hbm):
                    b = max(1, dst.slice_size(sizes))
                    dst_b = max(1, chip_bytes(dst, sizes))
                    return (work.Hbm(origin, dst_b, b, HbmDirection.RW, Engine.TDMA),)
                if isinstance(src, sc.Hbm):
                    src_b, dst_b = max(1, chip_bytes(src, sizes)), max(1, chip_bytes(dst, sizes))
                    if isinstance(dst, sc.Dm):
                        src_axes = src.axes()

                        def uniq_sz(node: Mapping) -> int:
                            match node:
                                case Broadcast():
                                    return 1
                                case Pair(left=lf, right=rt):
                                    return uniq_sz(lf) * uniq_sz(rt)
                                case Padding(inner=inner):
                                    return uniq_sz(inner)
                                case _:
                                    return max(1, node.logical(sizes))

                        cl_ax = dst.cluster.axes()
                        cl_uniq = (
                            1 if cl_ax and not (cl_ax & src_axes) else dst.cluster.allocated(sizes)
                        )
                        dst_uniq = max(
                            1,
                            cl_uniq
                            * uniq_sz(dst.slice)
                            * uniq_sz(dst.element)
                            * dst.scalar.bits
                            // 8,
                        )
                    else:
                        dst_uniq = dst_b
                    read_b = min(src_b, dst_uniq)
                    reps = max(1, dst_b // read_b) if dst_b > read_b else 1
                    b = hbm_burst(dst, src, sizes)
                    row_st = hbm_row_stride(dst, src, b, sizes)
                    rd_cliff = (
                        hbm_read_cliff(src, dst, sizes) if isinstance(dst, sc.Dm) else HbmCliff.NONE
                    )
                    return (
                        work.Hbm(
                            origin,
                            read_b,
                            b,
                            HbmDirection.READ,
                            Engine.TDMA,
                            act_cl,
                            act_pe,
                            act_sl,
                            reps,
                            stride=row_st,
                            cliff=rd_cliff,
                        ),  # fmt: skip
                    )
                if isinstance(dst, sc.Hbm):
                    src_b, dst_b = max(1, chip_bytes(src, sizes)), max(1, chip_bytes(dst, sizes))
                    b = hbm_burst(src, dst, sizes)
                    row_st = hbm_row_stride(src, dst, b, sizes)
                    return (
                        work.Hbm(
                            origin,
                            min(src_b, dst_b),
                            b,
                            HbmDirection.WRITE,
                            Engine.TDMA,
                            act_cl,
                            act_pe,
                            act_sl,
                            stride=row_st,
                        ),  # fmt: skip
                    )
                loc_cl = isinstance(s_cl, Broadcast) and s_cl.size >= d_cl_sz
                cross_cl = s_cl != d_cl and not loc_cl
                bcast = (
                    s_sl.size if isinstance(s_sl, Broadcast)
                    else s_sl.left.size
                    if isinstance(s_sl, Pair) and isinstance(s_sl.left, Broadcast)
                    else 1
                )  # fmt: skip
                x_pe = (
                    not cross_cl and s_sl != d_sl and max(s_sl_sz, d_sl_sz) > pe_sl
                    and not (bcast >= pes and bcast % pes == 0)
                )  # fmt: skip
                src_b, dst_b = max(1, chip_bytes(src, sizes)), max(1, chip_bytes(dst, sizes))
                fanout = max(1, dst_b // src_b) if dst_b > src_b else 1
                s_cl_log = max(1, s_cl.logical(sizes)) if s_cl is not None else 1
                s_sl_log = max(1, s_sl.logical(sizes)) if s_sl is not None else 1
                sram_sl = s_cl_log * s_sl_log if fanout > 1 else act_sl
                sram_pe = (
                    s_cl_log * max(1, (s_sl_sz + pe_sl - 1) // pe_sl) if fanout > 1 else act_pe
                )
                return (
                    work.Sram(
                        origin, total_b, sram_pe, cross_cl, sram_sl, cross_pe=x_pe, fanout=fanout
                    ),
                    *reg_fill,
                )

    return synth(src_v, dst_v, method)


def synth_component_copy(
    vt: sc.UnscaledTensor,
    method: mt.ExecMethod,
    origin: str,
    target: tuple[PyMapping[str, int], Machine],
) -> tuple[work.Item, ...]:
    """Synthesizes equal-layout stream copy work for one component of a compound `Scaled` op."""
    extents, machine = target
    pe_sl, pes = machine.chip.cluster.pe.slices, machine.chip.cluster.pes
    sizes: PyMapping[str, int] = {**vt.axis_sizes(), **extents}
    if isinstance(vt, sc.Hbm):
        tot_b = max(1, vt.per_chip_size(sizes))
        b = min(256, max(1, vt.slice_size(sizes)))
        return (work.Hbm(origin, tot_b, b, HbmDirection.RW, Engine.TDMA),)
    cl_sz = max(1, vt.cluster.allocated(sizes))
    sl_sz = max(1, vt.pe.allocated(sizes) if isinstance(vt, sc.Spm) else vt.slice.allocated(sizes))
    act_sl = cl_sz * sl_sz
    act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
    tot_b = max(1, vt.per_chip_size(sizes))
    sl_b = max(1, vt.slice_size(sizes))
    match method:
        case mt.SwitchMethod(tu=u, switch=cfg):
            ring, s0 = switch_params(cfg, pes)
            s1 = cfg.slice1 if isinstance(cfg, mt.SliceSwitch) else None
            t0 = cfg.time0 if isinstance(cfg, mt.InterTranspose | mt.Broadcast01) else 1
            return (work.Switch(origin, tot_b, ring, cfg.kind, s0, sl_b, u, slice1=s1, time0=t0),)
        case mt.DirectMethod(tu=u):
            return (work.Sram(origin, tot_b, act_pe, False, act_sl, slice_bytes=sl_b * 2, unit=u),)
        case mt.ClusterSwapMethod():
            return (
                work.Switch(origin, tot_b, max(2, cl_sz), "ClusterSwap"),
                work.Sram(origin, tot_b, act_pe, True, act_sl),
            )
        case mt.PdmaMethod():
            return (work.Link(origin, tot_b, max(2, vt.chip.allocated(sizes)), work.LinkKind.PCIE),)
        case _:
            return (work.Sram(origin, tot_b, act_pe, False, act_sl),)


def synth_op_items(
    op: sc.Op,
    in_layouts: PyMapping[sc.ValId, sc.ValueType],
    out_layout: sc.ValueType,
    method: mt.ExecMethod,
    target: tuple[PyMapping[str, int], Machine],
) -> tuple[work.Item, ...]:
    """Synthesizes `work.Item`s for `Transfer`, `Zero`, `Add`, or same-layout carry copies."""
    extents, machine = target
    pe_sl = machine.chip.cluster.pe.slices
    aliased_i = frozenset(ai for ai, _ in op.aliases)
    src_arg = next(
        (a for i, a in enumerate(op.args) if isinstance(a, sc.Val) and i not in aliased_i),
        op.args[0] if op.args else None,
    )

    def equal_copy(vt: sc.ValueType) -> tuple[work.Item, ...]:
        if isinstance(vt, sc.Scaled):
            return (*equal_copy(vt.data), *equal_copy(vt.scale))
        if isinstance(vt, sc.Dm):
            sizes = {**vt.axis_sizes(), **extents}
            act_sl = max(1, vt.cluster.allocated(sizes)) * max(1, vt.slice.allocated(sizes))
            act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
            tot_b = max(1, vt.per_chip_size(sizes))
            return (work.Sram(op.tag, tot_b, act_pe, False, act_sl),)
        if isinstance(vt, sc.Hbm):
            sizes = {**vt.axis_sizes(), **extents}
            tot_b = max(1, vt.per_chip_size(sizes))
            b = min(256, max(1, vt.slice_size(sizes)))
            return (work.Hbm(op.tag, tot_b, b, HbmDirection.RW, Engine.TDMA),)
        return ()

    if (
        op.is_transfer
        and isinstance(src_arg, sc.Val)
        and (src_v := in_layouts.get(src_arg.val)) is not None
    ):
        items = synth_transfer_items(src_v, out_layout, method, op.tag, target)
        if items or src_v != out_layout:
            return items
        return equal_copy(out_layout)
    if (
        op.op == "Gather"
        and isinstance(out_layout, sc.Dm)
        and isinstance(src_arg, sc.Val)
        and isinstance(in_layouts.get(src_arg.val), sc.Hbm)
    ):
        sizes = {**out_layout.axis_sizes(), **extents}
        act_cl = max(1, out_layout.cluster.allocated(sizes))
        act_sl = act_cl * max(1, out_layout.slice.allocated(sizes))
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        reps = broadcast_replicas(out_layout.cluster) * broadcast_replicas(out_layout.slice)
        tot_b = max(1, out_layout.per_chip_size(sizes))
        unique_b = max(1, tot_b // reps)
        burst = max(1, out_layout.slice_size(sizes))
        reqs = max(1, unique_b // max(1, min(burst, machine.chip.hbm.read_sector)))
        return (
            work.Hbm(
                op.tag,
                unique_b,
                burst,
                HbmDirection.GATHER,
                Engine.TDMA,
                act_cl,
                act_pe,
                act_sl,
                replicas=reps,
                requests=reqs,
            ),
        )
    if op.op not in (sc.OpName.ZERO, sc.OpName.ADD) or not isinstance(out_layout, sc.Dm):
        return ()
    sizes = {**out_layout.axis_sizes(), **extents}
    act_sl = max(1, out_layout.cluster.allocated(sizes)) * max(1, out_layout.slice.allocated(sizes))
    act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
    tot_b = max(1, out_layout.per_chip_size(sizes))
    if op.op == sc.OpName.ZERO:
        return (work.Sram(op.tag, tot_b, act_pe, False, act_sl),)
    tu = method.tu if isinstance(method, mt.DirectMethod | mt.SwitchMethod) else ComputeUnit.MAIN
    elems = max(1, (tot_b * 8) // max(1, out_layout.scalar.bits))
    sl_b = max(1, out_layout.slice_size(sizes))
    sl_elems = max(1, (sl_b * 8) // max(1, out_layout.scalar.bits))
    vrf_slots = max(1, sum(1 for a in op.args if isinstance(a, sc.Val)))
    return (work.Ve(op.tag, elems, vrf_slots, tu, dtype=out_layout.scalar, slice_ops=sl_elems),)
