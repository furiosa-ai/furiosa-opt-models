"""Algebraic `TensorMapping` delta deriving `Transfer` method, `SwitchConfig`, and `work` items."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum

from ....ir import work
from ....ir.mapping import Broadcast, Mapping, Pair, size
from ....ir.schedule.layout import (
    Broadcast1,
    CustomBroadcast,
    DmTensor,
    DpeTensor,
    HbmTensor,
    InterTranspose,
    SpmTensor,
    SwitchConfig,
    Tensor,
    TransposedBroadcast1,
    TrfTensor,
    VrfTensor,
)
from ....ir.work import Engine, MemorySpace
from ....machine import Machine

__all__ = ["TransferKind", "TransferPlan", "derive_transfer"]


class TransferKind(StrEnum):
    """Hardware transfer method derived algebraically from a `TensorMapping` delta."""

    DIRECT = "Direct"
    DMA_COPY = "DmaCopy"
    SWITCH = "Switch"
    HBM_MULTICAST = "HbmMulticast"
    CLUSTER_SWAP = "ClusterSwap"
    INTER_CHIP = "InterChip"


@dataclass(frozen=True, slots=True)
class TransferPlan:
    """Derived transfer method, optional switch config, and hardware `work.Item` costs."""

    kind: TransferKind
    switch: SwitchConfig | None
    items: tuple[work.Item, ...]


def derive_transfer(
    src: Tensor,
    dst: Tensor,
    sizes: PyMapping[str, int],
    machine: Machine,
    origin: str = "transfer",
) -> TransferPlan:
    """Computes the required `TransferPlan` algebraically from `src` to `dst` `TensorMapping`."""

    def coords(
        t: Tensor,
    ) -> tuple[MemorySpace, Mapping | None, Mapping | None, Mapping]:
        match t:
            case HbmTensor():
                return MemorySpace.HBM, None, None, t.element
            case DmTensor():
                return MemorySpace.DM, t.cluster, t.slice, t.element
            case TrfTensor():
                return MemorySpace.TRF, t.cluster, t.slice, Pair(left=t.lane, right=t.element)
            case VrfTensor():
                return MemorySpace.VRF, t.cluster, t.slice, t.element
            case SpmTensor():
                return MemorySpace.SPM, t.cluster, t.pe, t.element
            case DpeTensor():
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
    same_trf = not (isinstance(src, TrfTensor) and isinstance(dst, TrfTensor)) or (
        src.lane == dst.lane
    )
    if (
        s_sp == d_sp
        and s_cl == d_cl
        and s_sl == d_sl
        and s_el == d_el
        and src.scalar == dst.scalar
        and same_trf
    ):
        return TransferPlan(TransferKind.DIRECT, None, ())

    pe_slices = machine.chip.cluster.pe.slices
    pes = machine.chip.cluster.pes
    cluster_slices = pes * pe_slices

    if s_sp is MemorySpace.HBM and d_sp is MemorySpace.HBM:
        total = max(1, dst.total_size(sizes))
        burst = min(256, max(1, dst.slice_size(sizes)))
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
            dst_b = max(1, dst.total_size(sizes))
            burst = min(256, max(1, src.slice_size(sizes)))
            item = work.Hbm(
                origin, dst_b, burst, work.HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
            )
        return TransferPlan(TransferKind.DMA_COPY, None, (item,))

    assert s_cl is not None and s_sl is not None and d_cl is not None and d_sl is not None
    s_cl_sz, d_cl_sz = max(1, size(s_cl, sizes)), max(1, size(d_cl, sizes))
    s_sl_sz, d_sl_sz = max(1, size(s_sl, sizes)), max(1, size(d_sl, sizes))
    act_cl = max(s_cl_sz, d_cl_sz)
    act_sl = max(s_cl_sz * s_sl_sz, d_cl_sz * d_sl_sz)
    act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
    total_b = max(1, src.total_size(sizes), dst.total_size(sizes))
    slice_b = max(1, dst.slice_size(sizes))

    local_proj = (
        isinstance(s_cl, Broadcast)
        and s_cl.size >= d_cl_sz
        and d_cl.axes() <= (s_sl.axes() | s_el.axes())
    )
    if s_cl != d_cl and not local_proj:
        ring = max(2, act_cl)
        sw = CustomBroadcast(ring_size=ring)
        items: tuple[work.Item, ...] = (
            work.Switch(origin, total_b, ring, "ClusterSwap"),
            work.Sram(origin, total_b, act_pe, True, act_sl),
        )
        return TransferPlan(TransferKind.CLUSTER_SWAP, sw, items)

    if s_sl == d_sl:
        sb = max(
            1,
            dst.slice_size(sizes)
            if d_sp in (MemorySpace.TRF, MemorySpace.VRF)
            else src.slice_size(sizes),
        )
        fill = work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=sb)
        return TransferPlan(TransferKind.DIRECT, None, (fill,))

    s_out, s_in = split_slice(s_sl)
    d_out, d_in = split_slice(d_sl)
    reg_fill: tuple[work.Item, ...] = (
        (work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b),)
        if d_sp in (MemorySpace.TRF, MemorySpace.VRF)
        else ()
    )

    if (
        isinstance(d_out, Broadcast)
        and d_out.size > 1
        and d_in == s_in
        and d_out.size * max(1, size(d_in, sizes)) <= cluster_slices
    ):
        s1, s0 = d_out.size, max(1, size(d_in, sizes))
        ring = min(pes, max(2, s1))
        items = (
            work.Switch(origin, total_b, ring, "Broadcast1"),
            work.Sram(origin, total_b, act_pe, False, act_sl),
            *reg_fill,
        )
        return TransferPlan(TransferKind.SWITCH, Broadcast1(slice1=s1, slice0=s0), items)

    if isinstance(d_sl, Broadcast) and 1 < d_sl.size <= pe_slices and s_sl == Broadcast(size=1):
        ring = min(pes, max(2, d_sl.size))
        items = (
            work.Switch(origin, total_b, ring, "Broadcast1"),
            work.Sram(origin, total_b, act_pe, False, act_sl),
            *reg_fill,
        )
        return TransferPlan(TransferKind.SWITCH, Broadcast1(slice1=d_sl.size, slice0=1), items)

    if (
        isinstance(d_out, Broadcast)
        and d_out.size > 1
        and isinstance(s_sl, Pair)
        and d_in == s_out
        and d_out.size * max(1, size(d_in, sizes)) <= cluster_slices
    ):
        s1, s0 = d_out.size, max(1, size(d_in, sizes))
        ring = min(pes, max(2, s1))
        items = (
            work.Switch(origin, total_b, ring, "TransposedBroadcast1"),
            work.Sram(origin, total_b, act_pe, False, act_sl),
            *reg_fill,
        )
        return TransferPlan(TransferKind.SWITCH, TransposedBroadcast1(slice1=s1, slice0=s0), items)

    if (s_sl.axes() & d_el.axes()) and (d_sl.axes() & s_el.axes()) and d_sl_sz <= cluster_slices:
        s0 = min(pe_slices, max(1, size(d_in, sizes)))
        s1 = max(1, d_sl_sz // s0)
        t0 = max(1, size(d_el, sizes) // max(1, s0))
        ring = min(pes, max(2, s1))
        items = (
            work.Switch(origin, total_b, ring, "InterTranspose"),
            work.Sram(origin, total_b, act_pe, False, act_sl),
            *reg_fill,
        )
        return TransferPlan(
            TransferKind.SWITCH, InterTranspose(slice1=s1, slice0=s0, time0=t0), items
        )

    src_b = max(1, src.total_size(sizes))
    reps = max(2, d_sl_sz // s_sl_sz if d_sl_sz > s_sl_sz else d_sl_sz)
    w_burst = min(256, max(1, src.slice_size(sizes)))
    r_burst = min(256, max(1, dst.slice_size(sizes)))
    mc_items: tuple[work.Item, ...] = (
        work.Hbm(
            origin, src_b, w_burst, work.HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
        ),
        work.Hbm(
            origin, src_b, r_burst, work.HbmDirection.READ, Engine.TDMA,
            act_cl, act_pe, act_sl, reps,
        ),
        *reg_fill,
    )  # fmt: skip
    return TransferPlan(TransferKind.HBM_MULTICAST, None, mc_items)
