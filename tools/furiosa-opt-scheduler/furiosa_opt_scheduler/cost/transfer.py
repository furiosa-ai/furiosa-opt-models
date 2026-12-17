"""Layout-aware `Transfer` HBM burst adjustment and synthetic `InsertTransfer` work derivation."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import replace

from ..ir import work
from ..ir.mapping import Broadcast, Mapping, contiguous_run
from ..ir.schedule import ir as sc
from ..ir.schedule.method import (
    Broadcast01,
    Broadcast1,
    ClusterSwapMethod,
    CustomBroadcast,
    DirectMethod,
    Forwarding,
    HbmMulticastMethod,
    InterTranspose,
    PdmaMethod,
    SwitchMethod,
    TdmaMethod,
    Transpose,
    TransposedBroadcast1,
)
from ..ir.visa.ir import VisaIr
from ..ir.work import Engine, HbmDirection, MemorySpace
from ..machine import Machine

__all__ = ["resolve_op_items"]


def resolve_op_items(
    st: sc.Op,
    visa: VisaIr,
    schedule: sc.ScheduleIr,
    extents: PyMapping[str, int],
    machine: Machine,
) -> tuple[work.Item, ...]:
    """Returns layout-adjusted `work.Item`s for `st`, deriving synthetic `Transfer` work if new."""
    pe_sl, pes = machine.chip.cluster.pe.slices, machine.chip.cluster.pes
    ow = visa.work_for(st.id, st.origin)

    def adjust_hbm(
        leaf: work.Hbm, args: tuple[sc.ValueType, ...], outs: tuple[sc.ValueType, ...]
    ) -> work.Hbm:
        if leaf.direction is HbmDirection.READ:
            hbm = next((v for v in args if isinstance(v, sc.Hbm)), None)
            dm = next((v for v in outs if isinstance(v, sc.Dm)), None)
        elif leaf.direction is HbmDirection.WRITE:
            dm = next((v for v in args if isinstance(v, sc.Dm)), None)
            hbm = next((v for v in outs if isinstance(v, sc.Hbm)), None)
        else:
            return leaf
        if dm is None or hbm is None or not (dm.element.axes() & hbm.element.axes()):
            return leaf
        burst = max(1, dm.scalar.byte_size(contiguous_run(dm.element, hbm.element)))
        eff = {**dm.axis_sizes(), **extents}
        act_cl = max(1, dm.cluster.allocated(eff))
        act_sl = act_cl * max(1, dm.slice.allocated(eff))
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        if burst > leaf.burst:
            reps = (
                (act_cl if isinstance(dm.cluster, Broadcast) else 1)
                if leaf.direction is HbmDirection.READ
                else 1
            )
            return replace(
                leaf,
                burst=burst,
                replicas=reps,
                active_clusters=act_cl,
                active_pes=act_pe,
                active_slices=act_sl,
            )
        sharded = (
            leaf.replicas > 1
            and not isinstance(dm.cluster, Broadcast)
            and dm.cluster.axes() <= hbm.axes()
            and dm.slice.axes() <= (hbm.axes() | dm.element.axes())
        )
        if sharded:
            return replace(
                leaf,
                replicas=1,
                active_clusters=act_cl,
                active_pes=act_pe,
                active_slices=act_sl,
            )
        return leaf

    if ow is not None:
        if st.op != "Transfer":
            return ow.items
        arg_vals = tuple(schedule.values[a.val] for a in st.args if isinstance(a, sc.Val))
        out_vals = tuple(schedule.values[v] for v in st.outs)
        return tuple(
            adjust_hbm(it, arg_vals, out_vals) if isinstance(it, work.Hbm) else it
            for it in ow.items
        )

    if not visa.ops or st.op != "Transfer" or not st.outs:
        return ()
    src_v = next((schedule.values[a.val] for a in st.args if isinstance(a, sc.Val)), None)
    dst_v = schedule.values[st.outs[0]]
    if src_v is None:
        return ()
    origin = f"op:{st.id}"

    def coords(
        t: sc.Hbm | sc.Dm | sc.Spm | sc.Trf | sc.Vrf | sc.Dpe,
    ) -> tuple[MemorySpace, Mapping | None, Mapping | None]:
        match t:
            case sc.Hbm():
                return MemorySpace.HBM, None, None
            case sc.Dm():
                return MemorySpace.DM, t.cluster, t.slice
            case sc.Trf():
                return MemorySpace.TRF, t.cluster, t.slice
            case sc.Vrf():
                return MemorySpace.VRF, t.cluster, t.slice
            case sc.Spm():
                return MemorySpace.SPM, t.cluster, t.pe
            case sc.Dpe():
                return MemorySpace.DM, t.cluster, t.slice

    def chip_bytes(
        t: sc.Hbm | sc.Dm | sc.Spm | sc.Trf | sc.Vrf | sc.Dpe, sizes: PyMapping[str, int]
    ) -> int:
        if isinstance(t, sc.Trf | sc.Vrf):
            return t.cluster.logical(sizes) * t.slice.logical(sizes) * t.slice_size(sizes)
        return t.per_chip_size(sizes)

    def hbm_burst(
        on_chip: sc.Hbm | sc.Dm | sc.Spm | sc.Trf | sc.Vrf | sc.Dpe,
        hbm_t: sc.Hbm,
        sizes: PyMapping[str, int],
    ) -> int:
        if isinstance(on_chip, sc.Dm) and (on_chip.element.axes() & hbm_t.element.axes()):
            return max(1, on_chip.scalar.byte_size(contiguous_run(on_chip.element, hbm_t.element)))
        return min(256, max(1, on_chip.slice_size(sizes)))

    def synth(src: sc.ValueType, dst: sc.ValueType) -> tuple[work.Item, ...]:
        if src == dst or isinstance(src, sc.Opaque) or isinstance(dst, sc.Opaque):
            return ()
        if isinstance(src, sc.Scaled) and isinstance(dst, sc.Scaled):
            return (*synth(src.data, dst.data), *synth(src.scale, dst.scale))
        if isinstance(src, sc.Scaled) or isinstance(dst, sc.Scaled):
            return ()
        sizes: PyMapping[str, int] = {**src.axis_sizes(), **dst.axis_sizes(), **extents}
        _, s_cl, s_sl = coords(src)
        d_sp, d_cl, d_sl = coords(dst)
        s_cl_sz = max(1, s_cl.allocated(sizes)) if s_cl is not None else 1
        d_cl_sz = max(1, d_cl.allocated(sizes)) if d_cl is not None else 1
        s_sl_sz = max(1, s_sl.allocated(sizes)) if s_sl is not None else 1
        d_sl_sz = max(1, d_sl.allocated(sizes)) if d_sl is not None else 1
        act_cl = max(s_cl_sz, d_cl_sz)
        act_sl = max(s_cl_sz * s_sl_sz, d_cl_sz * d_sl_sz)
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        total_b = max(1, chip_bytes(src, sizes), chip_bytes(dst, sizes))
        slice_b = max(1, dst.slice_size(sizes))
        reg_fill: tuple[work.Item, ...] = (
            (work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b),)
            if d_sp in (MemorySpace.TRF, MemorySpace.VRF)
            else ()
        )
        match st.method:
            case PdmaMethod():
                chips = max(2, src.chip.allocated(sizes), dst.chip.allocated(sizes))
                dst_b = max(1, chip_bytes(dst, sizes))
                return (work.Link(origin, dst_b, chips, work.LinkKind.PCIE),)
            case HbmMulticastMethod():
                src_b = max(1, chip_bytes(src, sizes))
                reps = max(2, act_cl if s_sl == d_sl else max(2, d_sl_sz // max(1, s_sl_sz)))
                w_b = min(256, max(1, src.slice_size(sizes)))
                r_b = min(256, max(1, dst.slice_size(sizes)))
                w_it = work.Hbm(
                    origin, src_b, w_b, HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
                )
                r_it = work.Hbm(
                    origin, src_b, r_b, HbmDirection.READ, Engine.TDMA, act_cl, act_pe, act_sl, reps
                )
                return (w_it, r_it, *reg_fill)
            case ClusterSwapMethod():
                ring = max(2, act_cl)
                return (
                    work.Switch(origin, total_b, ring, "ClusterSwap"),
                    work.Sram(origin, total_b, act_pe, True, act_sl),
                    *reg_fill,
                )
            case SwitchMethod(tu=u, switch=cfg):
                match cfg:
                    case Forwarding():
                        ring, s0 = 1, None
                    case CustomBroadcast(ring_size=r):
                        ring, s0 = r, None
                    case InterTranspose(slice1=s1, slice0=s0_v):
                        ring, s0 = min(pes, max(2, s1)), s0_v
                    case (
                        Broadcast01(slice1=s1)
                        | Broadcast1(slice1=s1)
                        | Transpose(slice1=s1)
                        | TransposedBroadcast1(slice1=s1)
                    ):
                        ring, s0 = min(pes, max(2, s1)), None
                return (
                    work.Switch(origin, total_b, ring, cfg.kind, s0, slice_b, u),
                    work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b, unit=u),
                    *reg_fill,
                )
            case DirectMethod(tu=u):
                if d_sp not in (MemorySpace.TRF, MemorySpace.VRF):
                    return ()
                return (
                    work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b, unit=u),
                )
            case TdmaMethod():
                if isinstance(src, sc.Hbm) and isinstance(dst, sc.Hbm):
                    b = min(256, max(1, dst.slice_size(sizes)))
                    dst_b = max(1, chip_bytes(dst, sizes))
                    return (work.Hbm(origin, dst_b, b, HbmDirection.RW, Engine.TDMA),)
                if isinstance(src, sc.Hbm):
                    src_b, dst_b = max(1, chip_bytes(src, sizes)), max(1, chip_bytes(dst, sizes))
                    reps = max(1, dst_b // src_b) if dst_b > src_b else 1
                    b = hbm_burst(dst, src, sizes)
                    return (
                        work.Hbm(
                            origin, src_b, b, HbmDirection.READ, Engine.TDMA,
                            act_cl, act_pe, act_sl, reps,
                        ),  # fmt: skip
                    )
                if isinstance(dst, sc.Hbm):
                    dst_b, b = max(1, chip_bytes(dst, sizes)), hbm_burst(src, dst, sizes)
                    return (
                        work.Hbm(
                            origin, dst_b, b, HbmDirection.WRITE, Engine.TDMA,
                            act_cl, act_pe, act_sl,
                        ),  # fmt: skip
                    )
                return (work.Sram(origin, total_b, act_pe, s_cl != d_cl, act_sl), *reg_fill)

    return synth(src_v, dst_v)
