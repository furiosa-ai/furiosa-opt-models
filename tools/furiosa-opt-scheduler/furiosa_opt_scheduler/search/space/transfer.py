"""Algebraic `ValueType` transfer derivation over `route_match` + `switch` with `Space.reduce`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum

from ...cost.events import Shape
from ...ir import work
from ...ir.mapping import Broadcast, Mapping, Pair
from ...ir.schedule.ir import Dm, Dpe, Hbm, Opaque, Scaled, Spm, Trf, ValueType, Vrf
from ...ir.schedule.method import (
    ClusterSwapMethod,
    CustomBroadcast,
    DirectMethod,
    ExecMethod,
    HbmMulticastMethod,
    InterTranspose,
    PdmaMethod,
    SwitchConfig,
    SwitchMethod,
    TdmaMethod,
)
from ...ir.work import ComputeUnit, Engine, MemorySpace
from ...machine import Machine
from ...space import Space
from . import route_match, switch
from .proof import Proof, of_space, pure_space, reduce_space

__all__ = ["TransferKind", "TransferPlan", "dominates_plan", "transfer_alternatives"]


class TransferKind(StrEnum):
    """Hardware transfer realization kind derived from a `ValueType` delta."""

    DIRECT, DMA_COPY, SWITCH = "Direct", "DmaCopy", "Switch"
    HBM_MULTICAST, CLUSTER_SWAP, INTER_CHIP = "HbmMulticast", "ClusterSwap", "InterChip"


@dataclass(frozen=True, slots=True)
class TransferPlan:
    """Derived transfer realization with execution method, optional switch, and hardware items."""

    kind: TransferKind
    switch: SwitchConfig | None
    items: tuple[work.Item, ...]
    unit: ComputeUnit = ComputeUnit.SUB

    def to_method(self) -> ExecMethod:
        """Converts this `TransferPlan` into its canonical `ExecMethod`."""
        match self.kind:
            case TransferKind.DIRECT:
                return DirectMethod(tu=self.unit)
            case TransferKind.SWITCH if self.switch is not None:
                return SwitchMethod(tu=self.unit, switch=self.switch)
            case TransferKind.DMA_COPY:
                return TdmaMethod()
            case TransferKind.HBM_MULTICAST:
                return HbmMulticastMethod()
            case TransferKind.CLUSTER_SWAP:
                return ClusterSwapMethod()
            case TransferKind.INTER_CHIP:
                return PdmaMethod()
            case _:
                return TdmaMethod()


def dominates_plan(a: TransferPlan, b: TransferPlan) -> bool:
    """Returns `True` iff `a` strictly Pareto-dominates `b` across all transfer resources."""

    def vec(p: TransferPlan) -> tuple[int, int, int, int, int, int]:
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


def transfer_alternatives(
    src: ValueType, dst: ValueType, shape: Shape, machine: Machine
) -> Space[TransferPlan, Proof]:
    """Enumerates Pareto-undominated `TransferPlan`s bridging `src -> dst` via `Space.reduce`."""
    if src == dst or isinstance(src, Opaque) or isinstance(dst, Opaque):
        return pure_space(TransferPlan(TransferKind.DIRECT, None, ()))
    if isinstance(src, Scaled) and isinstance(dst, Scaled):
        d_sp = transfer_alternatives(src.data, dst.data, shape, machine)
        s_sp = transfer_alternatives(src.scale, dst.scale, shape, machine)
        return reduce_space(
            d_sp.bind(
                lambda dp: s_sp.map(
                    lambda sp: TransferPlan(
                        dp.kind if dp.items else sp.kind,
                        dp.switch if dp.switch is not None else sp.switch,
                        (*dp.items, *sp.items),
                        dp.unit,
                    )
                )
            ),
            dominates_plan,
        )
    if isinstance(src, Scaled) or isinstance(dst, Scaled):
        return Space.of((), Proof(reasons=("scaled_unscaled_mismatch",)))

    sizes: PyMapping[str, int] = {**src.axis_sizes(), **dst.axis_sizes(), **dict(shape.axes)}

    def coords(
        t: Hbm | Dm | Spm | Trf | Vrf | Dpe,
    ) -> tuple[MemorySpace, Mapping | None, Mapping | None, Mapping]:
        match t:
            case Hbm():
                return MemorySpace.HBM, None, None, t.element
            case Dm():
                return MemorySpace.DM, t.cluster, t.slice, t.element
            case Trf():
                return MemorySpace.TRF, t.cluster, t.slice, Pair(left=t.lane, right=t.element)
            case Vrf():
                return MemorySpace.VRF, t.cluster, t.slice, t.element
            case Spm():
                return MemorySpace.SPM, t.cluster, t.pe, t.element
            case Dpe():
                el = Pair(left=t.time, right=Pair(left=t.lane, right=t.packet))
                return MemorySpace.DM, t.cluster, t.slice, el

    def chip_bytes(t: Hbm | Dm | Spm | Trf | Vrf | Dpe) -> int:
        if isinstance(t, Trf | Vrf):
            return t.cluster.logical(sizes) * t.slice.logical(sizes) * t.slice_size(sizes)
        return t.per_chip_size(sizes)

    if src.chip != dst.chip:
        chips = max(2, src.chip.allocated(sizes), dst.chip.allocated(sizes))
        return pure_space(
            TransferPlan(
                TransferKind.INTER_CHIP,
                None,
                (work.Link("edge", max(1, chip_bytes(dst)), chips, work.LinkKind.PCIE),),
            )
        )

    s_sp, s_cl, s_sl, s_el = coords(src)
    d_sp, d_cl, d_sl, d_el = coords(dst)
    pe_sl = machine.chip.cluster.pe.slices

    if s_sp is MemorySpace.HBM and d_sp is MemorySpace.HBM:
        burst = min(256, max(1, dst.slice_size(sizes)))
        it = work.Hbm("edge", max(1, chip_bytes(dst)), burst, work.HbmDirection.RW, Engine.TDMA)
        return pure_space(TransferPlan(TransferKind.DMA_COPY, None, (it,)))

    if s_sp is MemorySpace.HBM or d_sp is MemorySpace.HBM:
        on_cl = d_cl if s_sp is MemorySpace.HBM else s_cl
        on_sl = d_sl if s_sp is MemorySpace.HBM else s_sl
        act_cl = max(1, on_cl.allocated(sizes)) if on_cl is not None else 1
        act_sl = act_cl * (max(1, on_sl.allocated(sizes)) if on_sl is not None else 1)
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        if s_sp is MemorySpace.HBM:
            src_b, dst_b = max(1, chip_bytes(src)), max(1, chip_bytes(dst))
            reps = max(1, dst_b // src_b) if dst_b > src_b else 1
            burst = min(256, max(1, dst.slice_size(sizes)))
            hbm = work.Hbm(
                "edge", src_b, burst, work.HbmDirection.READ, Engine.TDMA,
                act_cl, act_pe, act_sl, reps,
            )  # fmt: skip
        else:
            dst_b, burst = max(1, chip_bytes(dst)), min(256, max(1, src.slice_size(sizes)))
            hbm = work.Hbm(
                "edge", dst_b, burst, work.HbmDirection.WRITE, Engine.TDMA,
                act_cl, act_pe, act_sl,
            )  # fmt: skip
        return pure_space(TransferPlan(TransferKind.DMA_COPY, None, (hbm,)))

    assert s_cl is not None and s_sl is not None and d_cl is not None and d_sl is not None
    s_cl_sz, d_cl_sz = max(1, s_cl.allocated(sizes)), max(1, d_cl.allocated(sizes))
    s_sl_sz, d_sl_sz = max(1, s_sl.allocated(sizes)), max(1, d_sl.allocated(sizes))
    act_cl, act_sl = max(s_cl_sz, d_cl_sz), max(s_cl_sz * s_sl_sz, d_cl_sz * d_sl_sz)
    act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
    total_b, slice_b = max(1, chip_bytes(src), chip_bytes(dst)), max(1, dst.slice_size(sizes))
    reg_fill: tuple[work.Item, ...] = (
        (work.Sram("edge", total_b, act_pe, False, act_sl, slice_bytes=slice_b),)
        if d_sp in (MemorySpace.TRF, MemorySpace.VRF)
        else ()
    )

    def hbm_mc() -> TransferPlan:
        src_b = max(1, chip_bytes(src))
        d_log, s_log = max(1, d_sl.logical(sizes)), max(1, s_sl.logical(sizes))
        reps = max(
            2, act_cl if s_sl == d_sl else max(2, d_log // s_log, d_sl_sz // max(1, s_sl_sz))
        )
        w_b, r_b = min(256, max(1, src.slice_size(sizes))), min(256, max(1, dst.slice_size(sizes)))
        w_it = work.Hbm(
            "edge", src_b, w_b, work.HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
        )
        r_it = work.Hbm(
            "edge", src_b, r_b, work.HbmDirection.READ, Engine.TDMA, act_cl, act_pe, act_sl, reps
        )
        return TransferPlan(TransferKind.HBM_MULTICAST, None, (w_it, r_it, *reg_fill))

    local_proj = isinstance(s_cl, Broadcast) and s_cl.size >= d_cl_sz
    if s_cl != d_cl and not local_proj:
        if d_sp is not MemorySpace.DM:
            return pure_space(hbm_mc())
        ring = max(2, act_cl)
        cs_items: tuple[work.Item, ...] = (
            work.Switch("edge", total_b, ring, "ClusterSwap"),
            work.Sram("edge", total_b, act_pe, True, act_sl),
            *reg_fill,
        )
        cs = TransferPlan(TransferKind.CLUSTER_SWAP, CustomBroadcast(ring_size=ring), cs_items)
        return reduce_space(of_space((cs, hbm_mc())), dominates_plan)

    if s_sl == d_sl or (
        d_sp in (MemorySpace.TRF, MemorySpace.VRF)
        and s_el == d_el
        and route_match.local_slice_cover(s_sl, d_sl, sizes)
    ):
        return pure_space(TransferPlan(TransferKind.DIRECT, None, reg_fill))

    cfgs = switch.configs(switch.SliceDelta(s_sl, s_el, d_sl, d_el), sizes, machine)
    cands: list[TransferPlan] = []
    for cfg, ring in cfgs:
        s0 = cfg.slice0 if isinstance(cfg, InterTranspose) else None
        unit = ComputeUnit.SUB if isinstance(cfg, InterTranspose) else ComputeUnit.MAIN
        sw_it = work.Switch("edge", total_b, ring, cfg.kind, s0, slice_b, unit)
        sr_it = work.Sram("edge", total_b, act_pe, False, act_sl, slice_bytes=slice_b, unit=unit)
        cands.append(TransferPlan(TransferKind.SWITCH, cfg, (sw_it, sr_it, *reg_fill), unit))
    if not cands or d_sp is MemorySpace.DM:
        cands.append(hbm_mc())
    return reduce_space(of_space(cands), dominates_plan)
