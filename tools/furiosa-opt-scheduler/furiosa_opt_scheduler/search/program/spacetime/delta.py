"""Algebraic `TensorMapping` delta deriving `Transfer` method, `SwitchConfig`, and `work` items."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum

from ....ir import work
from ....ir.mapping import Broadcast, Mapping, Pair, size
from ....ir.schedule import layout as ly
from ....ir.work import Engine, MemorySpace
from ....machine import Machine

__all__ = ["TransferKind", "TransferPlan", "derive_transfer"]


class TransferKind(StrEnum):
    """Hardware transfer method derived algebraically from a `TensorMapping` delta."""

    DIRECT, DMA_COPY, SWITCH = "Direct", "DmaCopy", "Switch"
    HBM_MULTICAST, CLUSTER_SWAP, INTER_CHIP = "HbmMulticast", "ClusterSwap", "InterChip"


@dataclass(frozen=True, slots=True)
class TransferPlan:
    """Derived transfer method, optional switch config, and hardware `work.Item` costs."""

    kind: TransferKind
    switch: ly.SwitchConfig | None
    items: tuple[work.Item, ...]

    def __post_init__(self) -> None:
        match self.kind:
            case TransferKind.SWITCH:
                if self.switch is None:
                    raise ValueError("TransferPlan(SWITCH) requires a SwitchConfig")
            case TransferKind.CLUSTER_SWAP:
                if not isinstance(self.switch, ly.CustomBroadcast):
                    raise ValueError("TransferPlan(CLUSTER_SWAP) requires CustomBroadcast switch")
            case (
                TransferKind.DIRECT | TransferKind.DMA_COPY
                | TransferKind.HBM_MULTICAST | TransferKind.INTER_CHIP
            ):  # fmt: skip
                if self.switch is not None:
                    raise ValueError(f"TransferPlan({self.kind}) forbids switch={self.switch.kind}")
                if self.kind is TransferKind.DIRECT and any(
                    isinstance(it, work.Hbm | work.Switch | work.Link) for it in self.items
                ):
                    raise ValueError("TransferPlan(DIRECT) forbids Hbm, Switch, and Link items")


def derive_transfer(
    src: ly.Tensor,
    dst: ly.Tensor,
    sizes: PyMapping[str, int],
    machine: Machine,
    origin: str = "transfer",
) -> TransferPlan:
    """Computes the required `TransferPlan` algebraically from `src` to `dst` `TensorMapping`."""

    def coords(t: ly.Tensor) -> tuple[MemorySpace, Mapping | None, Mapping | None, Mapping]:
        match t:
            case ly.HbmTensor():
                return MemorySpace.HBM, None, None, t.element
            case ly.DmTensor():
                return MemorySpace.DM, t.cluster, t.slice, t.element
            case ly.TrfTensor():
                return MemorySpace.TRF, t.cluster, t.slice, Pair(left=t.lane, right=t.element)
            case ly.VrfTensor():
                return MemorySpace.VRF, t.cluster, t.slice, t.element
            case ly.SpmTensor():
                return MemorySpace.SPM, t.cluster, t.pe, t.element
            case ly.DpeTensor():
                el = Pair(left=t.time, right=Pair(left=t.lane, right=t.packet))
                return MemorySpace.DM, t.cluster, t.slice, el

    def split_slice(m: Mapping) -> tuple[Mapping, Mapping]:
        return (m.left, m.right) if isinstance(m, Pair) else (Broadcast(size=1), m)

    if src.chip != dst.chip:
        chips = max(2, size(src.chip, sizes), size(dst.chip, sizes))
        total = max(1, dst.total_size(sizes))
        return TransferPlan(
            TransferKind.INTER_CHIP, None, (work.Link(origin, total, chips, work.LinkKind.PCIE),)
        )

    s_sp, s_cl, s_sl, s_el = coords(src)
    d_sp, d_cl, d_sl, d_el = coords(dst)
    same_trf = (
        not (isinstance(src, ly.TrfTensor) and isinstance(dst, ly.TrfTensor))
        or src.lane == dst.lane
    )
    if (
        s_sp == d_sp and s_cl == d_cl and s_sl == d_sl
        and s_el == d_el and src.scalar == dst.scalar and same_trf
    ):  # fmt: skip
        return TransferPlan(TransferKind.DIRECT, None, ())

    pe_slices, pes = machine.chip.cluster.pe.slices, machine.chip.cluster.pes
    cluster_slices = pes * pe_slices

    if s_sp is MemorySpace.HBM and d_sp is MemorySpace.HBM:
        total, burst = max(1, dst.total_size(sizes)), min(256, max(1, dst.slice_size(sizes)))
        item = work.Hbm(origin, total, burst, work.HbmDirection.RW, Engine.TDMA)
        return TransferPlan(TransferKind.DMA_COPY, None, (item,))

    if s_sp is MemorySpace.HBM or d_sp is MemorySpace.HBM:
        on_cl = d_cl if s_sp is MemorySpace.HBM else s_cl
        on_sl = d_sl if s_sp is MemorySpace.HBM else s_sl
        act_cl = max(1, size(on_cl, sizes)) if on_cl is not None else 1
        act_sl = act_cl * (max(1, size(on_sl, sizes)) if on_sl is not None else 1)
        act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
        if s_sp is MemorySpace.HBM:
            src_b, dst_b = max(1, src.total_size(sizes)), max(1, dst.total_size(sizes))
            reps = max(1, dst_b // src_b) if dst_b > src_b else 1
            burst = min(256, max(1, dst.slice_size(sizes)))
            item = work.Hbm(
                origin, src_b, burst, work.HbmDirection.READ, Engine.TDMA,
                act_cl, act_pe, act_sl, reps,
            )  # fmt: skip
        else:
            dst_b, burst = max(1, dst.total_size(sizes)), min(256, max(1, src.slice_size(sizes)))
            item = work.Hbm(
                origin, dst_b, burst, work.HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
            )
        return TransferPlan(TransferKind.DMA_COPY, None, (item,))

    assert s_cl is not None and s_sl is not None and d_cl is not None and d_sl is not None
    s_cl_sz, d_cl_sz = max(1, size(s_cl, sizes)), max(1, size(d_cl, sizes))
    s_sl_sz, d_sl_sz = max(1, size(s_sl, sizes)), max(1, size(d_sl, sizes))
    act_cl, act_sl = max(s_cl_sz, d_cl_sz), max(s_cl_sz * s_sl_sz, d_cl_sz * d_sl_sz)
    act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
    total_b = max(1, src.total_size(sizes), dst.total_size(sizes))
    slice_b = max(1, dst.slice_size(sizes))

    local_proj = (
        isinstance(s_cl, Broadcast) and s_cl.size >= d_cl_sz
        and d_cl.axes() <= (s_sl.axes() | s_el.axes())
    )  # fmt: skip
    if s_cl != d_cl and not local_proj:
        ring = max(2, act_cl)
        items: tuple[work.Item, ...] = (
            work.Switch(origin, total_b, ring, "ClusterSwap"),
            work.Sram(origin, total_b, act_pe, True, act_sl),
        )
        return TransferPlan(TransferKind.CLUSTER_SWAP, ly.CustomBroadcast(ring_size=ring), items)

    if s_sl == d_sl:
        sb = max(
            1,
            dst.slice_size(sizes)
            if d_sp in (MemorySpace.TRF, MemorySpace.VRF)
            else src.slice_size(sizes),
        )
        return TransferPlan(
            TransferKind.DIRECT,
            None,
            (work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=sb),),
        )

    s_out, s_in = split_slice(s_sl)
    d_out, d_in = split_slice(d_sl)
    d_out_sz, d_in_sz = max(1, size(d_out, sizes)), max(1, size(d_in, sizes))
    fits = d_sl_sz <= cluster_slices
    reg_fill: tuple[work.Item, ...] = (
        (work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b),)
        if d_sp in (MemorySpace.TRF, MemorySpace.VRF)
        else ()
    )

    def switch_plan(cfg: ly.SwitchConfig, ring: int) -> TransferPlan:
        items_sw: tuple[work.Item, ...] = (
            work.Switch(origin, total_b, ring, cfg.kind),
            work.Sram(origin, total_b, act_pe, False, act_sl),
            *reg_fill,
        )
        return TransferPlan(TransferKind.SWITCH, cfg, items_sw)

    if d_out == s_out and d_in == s_in and s_sl_sz == d_sl_sz and fits:
        return switch_plan(ly.Forwarding(), 1)
    if (
        isinstance(d_out, Broadcast) and d_out.size > 1
        and d_in == s_in and d_out.size * d_in_sz <= cluster_slices
    ):  # fmt: skip
        cfg_b1 = ly.Broadcast1(slice1=d_out.size, slice0=d_in_sz)
        return switch_plan(cfg_b1, min(pes, max(2, d_out.size)))
    if isinstance(d_sl, Broadcast) and 1 < d_sl.size <= pe_slices and s_sl == Broadcast(size=1):
        return switch_plan(ly.Broadcast1(slice1=d_sl.size, slice0=1), min(pes, max(2, d_sl.size)))
    b01_ok = d_out == s_out or (
        isinstance(d_out, Broadcast) and (s_sl_sz == 1 or s_sl.axes() <= d_el.axes())
    )
    if isinstance(d_sl, Pair) and isinstance(d_in, Broadcast) and d_in.size > 1 and fits and b01_ok:
        t0 = max(1, size(d_el, sizes) // max(1, d_in.size))
        cfg_b01 = ly.Broadcast01(slice1=d_out_sz, slice0=d_in.size, time0=t0)
        return switch_plan(cfg_b01, min(pes, max(2, d_out_sz)))
    if (
        isinstance(s_sl, Pair) and isinstance(d_sl, Pair)
        and d_out == s_in and d_in == s_out and fits
    ):  # fmt: skip
        return switch_plan(
            ly.Transpose(slice1=d_out_sz, slice0=d_in_sz), min(pes, max(2, d_out_sz))
        )
    if (
        isinstance(d_out, Broadcast) and d_out.size > 1 and isinstance(s_sl, Pair)
        and d_in == s_out and d_out.size * d_in_sz <= cluster_slices
    ):  # fmt: skip
        cfg_tb = ly.TransposedBroadcast1(slice1=d_out.size, slice0=d_in_sz)
        return switch_plan(cfg_tb, min(pes, max(2, d_out.size)))
    if (s_sl.axes() & d_el.axes()) and (d_sl.axes() & s_el.axes()) and fits:
        s0 = min(pe_slices, d_in_sz)
        s1, t0 = max(1, d_sl_sz // s0), max(1, size(d_el, sizes) // max(1, s0))
        return switch_plan(ly.InterTranspose(slice1=s1, slice0=s0, time0=t0), min(pes, max(2, s1)))
    if (
        isinstance(d_sl, Broadcast) and pe_slices < d_sl.size <= cluster_slices
        and s_sl == Broadcast(size=1)
    ):  # fmt: skip
        return switch_plan(ly.CustomBroadcast(ring_size=d_sl.size), min(pes, d_sl.size))

    src_b = max(1, src.total_size(sizes))
    reps = max(2, d_sl_sz // s_sl_sz if d_sl_sz > s_sl_sz else d_sl_sz)
    w_b, r_b = min(256, max(1, src.slice_size(sizes))), min(256, max(1, dst.slice_size(sizes)))
    mc_items: tuple[work.Item, ...] = (
        work.Hbm(origin, src_b, w_b, work.HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl),
        work.Hbm(
            origin, src_b, r_b, work.HbmDirection.READ, Engine.TDMA, act_cl, act_pe, act_sl, reps
        ),
        *reg_fill,
    )
    return TransferPlan(TransferKind.HBM_MULTICAST, None, mc_items)
