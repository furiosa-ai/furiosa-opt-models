"""Layout-aware `Transfer` HBM burst adjustment and synthetic `InsertTransfer` work derivation."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import replace

from ..ir import work
from ..ir.mapping import Broadcast, Mapping, Pair, contiguous_run
from ..ir.schedule import ir as sc
from ..ir.schedule import method as mt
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
                leaf, burst=burst, replicas=reps,
                active_clusters=act_cl, active_pes=act_pe, active_slices=act_sl,
            )  # fmt: skip
        sharded = (
            leaf.replicas > 1
            and not isinstance(dm.cluster, Broadcast)
            and dm.cluster.axes() <= hbm.axes()
            and dm.slice.axes() <= (hbm.axes() | dm.element.axes())
        )
        if sharded:
            return replace(
                leaf, replicas=1, active_clusters=act_cl, active_pes=act_pe, active_slices=act_sl
            )
        return leaf

    def switch_params(cfg: mt.SwitchConfig) -> tuple[int, int | None]:
        match cfg:
            case mt.Forwarding():
                return 1, None
            case mt.CustomBroadcast(ring_size=r):
                return r, None
            case mt.InterTranspose(slice1=s1, slice0=s0_v):
                return min(pes, max(2, s1)), s0_v
            case mt.TransposedBroadcast1(slice0=s0_v) | mt.Broadcast1(slice0=s0_v):
                return max(1, s0_v), s0_v
            case mt.Broadcast01(slice1=s1, slice0=s0_v):
                return min(pes, max(2, s1)), s0_v
            case mt.Transpose(slice1=s1):
                return min(pes, max(2, s1)), None

    def adjust_item(
        leaf: work.Item, args: tuple[sc.ValueType, ...], outs: tuple[sc.ValueType, ...]
    ) -> work.Item:
        if isinstance(leaf, work.Hbm):
            return adjust_hbm(leaf, args, outs)
        if (
            isinstance(leaf, work.Switch)
            and isinstance(st.method, mt.SwitchMethod)
            and st.method.switch.kind != leaf.config
        ):
            ring, s0 = switch_params(st.method.switch)
            return replace(
                leaf, config=st.method.switch.kind, ring_size=ring, slice0=s0, unit=st.method.tu
            )
        if (
            isinstance(leaf, work.Sram)
            and leaf.slice_bytes is None
            and isinstance(st.method, mt.TdmaMethod)
            and args
            and outs
        ):
            s_dm = args[0].data if isinstance(args[0], sc.Scaled) else args[0]
            d_dm = outs[0].data if isinstance(outs[0], sc.Scaled) else outs[0]
            if isinstance(s_dm, sc.Dm) and isinstance(d_dm, sc.Dm) and s_dm.cluster == d_dm.cluster:
                sl = s_dm.slice
                b = (
                    sl.size if isinstance(sl, Broadcast)
                    else sl.left.size if isinstance(sl, Pair) and isinstance(sl.left, Broadcast)
                    else 1
                )  # fmt: skip
                if b >= pes and b % pes == 0:
                    eff = {**s_dm.axis_sizes(), **d_dm.axis_sizes(), **extents}
                    act_sl = max(1, d_dm.cluster.allocated(eff)) * max(1, d_dm.slice.allocated(eff))
                    act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
                    return replace(
                        leaf, cross_pe=False, cross_cluster=False,
                        active_pes=act_pe, active_slices=act_sl,
                    )  # fmt: skip
        return leaf

    if ow is not None:
        if not st.is_transfer:
            return ow.items
        arg_vals = tuple(schedule.values[a.val] for a in st.args if isinstance(a, sc.Val))
        out_vals = tuple(schedule.values[v] for v in st.outs)
        return tuple(adjust_item(it, arg_vals, out_vals) for it in ow.items)

    if not visa.ops or not st.is_transfer or not st.outs:
        return ()
    src_v = next((schedule.values[a.val] for a in st.args if isinstance(a, sc.Val)), None)
    dst_v = schedule.values[st.outs[0]]
    if src_v is None:
        return ()
    origin = st.tag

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
        act_cl, act_sl = max(s_cl_sz, d_cl_sz), max(s_cl_sz * s_sl_sz, d_cl_sz * d_sl_sz)
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        total_b = max(1, chip_bytes(src, sizes), chip_bytes(dst, sizes))
        slice_b = max(1, dst.slice_size(sizes))
        reg_fill: tuple[work.Item, ...] = (
            (work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b),)
            if d_sp in (MemorySpace.TRF, MemorySpace.VRF) else ()
        )  # fmt: skip
        match st.method:
            case mt.PdmaMethod():
                chips = max(2, src.chip.allocated(sizes), dst.chip.allocated(sizes))
                dst_b = max(1, chip_bytes(dst, sizes))
                return (work.Link(origin, dst_b, chips, work.LinkKind.PCIE),)
            case mt.HbmMulticastMethod():
                src_b = max(1, chip_bytes(src, sizes))
                dl = max(1, d_sl.logical(sizes)) if d_sl is not None else 1
                sl = max(1, s_sl.logical(sizes)) if s_sl is not None else 1
                reps = max(2, act_cl if s_sl == d_sl else max(2, dl // sl, d_sl_sz // s_sl_sz))
                w_b = min(256, max(1, src.slice_size(sizes)))
                r_b = min(256, max(1, dst.slice_size(sizes)))
                w_it = work.Hbm(
                    origin, src_b, w_b, HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
                )
                r_it = work.Hbm(
                    origin, src_b, r_b, HbmDirection.READ, Engine.TDMA,
                    act_cl, act_pe, act_sl, reps,
                )  # fmt: skip
                return (w_it, r_it, *reg_fill)
            case mt.ClusterSwapMethod():
                return (
                    work.Switch(origin, total_b, max(2, act_cl), "ClusterSwap"),
                    work.Sram(origin, total_b, act_pe, True, act_sl),
                    *reg_fill,
                )
            case mt.SwitchMethod(tu=u, switch=cfg):
                ring, s0 = switch_params(cfg)
                return (
                    work.Switch(origin, total_b, ring, cfg.kind, s0, slice_b, u),
                    work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b, unit=u),
                    *reg_fill,
                )
            case mt.DirectMethod(tu=u):
                if d_sp not in (MemorySpace.TRF, MemorySpace.VRF):
                    return ()
                return (
                    work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b, unit=u),
                )
            case mt.TdmaMethod():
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
