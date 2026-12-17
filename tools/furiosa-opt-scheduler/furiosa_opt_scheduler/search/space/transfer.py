"""Algebraic `TensorMapping` transfer derivation with `Storage` and Pareto alternatives."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum

from ...ir import work
from ...ir.mapping import Broadcast, Mapping, Pair
from ...ir.schedule import layout as ly
from ...ir.work import Engine, MemorySpace
from ...machine import Machine
from ...space import Space
from . import dominance, ops, route_match, switch
from .proof import Proof

__all__ = ["Storage", "Transfer", "TransferKind", "TransferPlan", "alternatives", "derive_transfer"]


class Storage(StrEnum):
    """Distinguishes zero-cost identical-buffer reuse from physical same-layout copies."""

    REUSE = "reuse"
    COPY = "copy"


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


@dataclass(frozen=True, slots=True)
class Transfer:
    """Algebraic `TensorMapping` delta between `src` and `dst` layouts."""

    src: ly.Tensor
    dst: ly.Tensor
    origin: str = "transfer"
    storage: Storage = Storage.REUSE

    def alternatives(
        self, sizes: PyMapping[str, int], machine: Machine
    ) -> Space[TransferPlan, Proof]:
        """Enumerates all Pareto-optimal legal transfer realizations for `src -> dst`."""
        src, dst, origin = self.src, self.dst, self.origin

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

        def chip_bytes(t: ly.Tensor) -> int:
            if isinstance(t, ly.TrfTensor | ly.VrfTensor):
                return t.cluster.logical(sizes) * t.slice.logical(sizes) * t.slice_size(sizes)
            return t.per_chip_size(sizes)

        if src.chip != dst.chip:
            chips = max(2, src.chip.allocated(sizes), dst.chip.allocated(sizes))
            item = work.Link(origin, max(1, chip_bytes(dst)), chips, work.LinkKind.PCIE)
            return ops.of((TransferPlan(TransferKind.INTER_CHIP, None, (item,)),))

        s_sp, s_cl, s_sl, s_el = coords(src)
        d_sp, d_cl, d_sl, d_el = coords(dst)
        pe_slices = machine.chip.cluster.pe.slices
        same_trf = (
            not (isinstance(src, ly.TrfTensor) and isinstance(dst, ly.TrfTensor))
            or src.lane == dst.lane
        )
        same_layout = (
            s_sp == d_sp and s_cl == d_cl and s_sl == d_sl
            and s_el == d_el and src.scalar == dst.scalar and same_trf
        )  # fmt: skip
        if same_layout and self.storage is Storage.REUSE:
            return ops.of((TransferPlan(TransferKind.DIRECT, None, ()),))
        if s_sp is MemorySpace.HBM and d_sp is MemorySpace.HBM:
            total, burst = max(1, chip_bytes(dst)), min(256, max(1, dst.slice_size(sizes)))
            hbm = work.Hbm(origin, total, burst, work.HbmDirection.RW, Engine.TDMA)
            return ops.of((TransferPlan(TransferKind.DMA_COPY, None, (hbm,)),))
        if same_layout:
            assert s_cl is not None and s_sl is not None
            act_sl = max(1, s_cl.allocated(sizes)) * max(1, s_sl.allocated(sizes))
            act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
            cp = work.Sram(origin, max(1, chip_bytes(dst)), act_pe, False, act_sl)
            return ops.of((TransferPlan(TransferKind.DMA_COPY, None, (cp,)),))

        if s_sp is MemorySpace.HBM or d_sp is MemorySpace.HBM:
            on_cl = d_cl if s_sp is MemorySpace.HBM else s_cl
            on_sl = d_sl if s_sp is MemorySpace.HBM else s_sl
            act_cl = max(1, on_cl.allocated(sizes)) if on_cl is not None else 1
            act_sl = act_cl * (max(1, on_sl.allocated(sizes)) if on_sl is not None else 1)
            act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
            if s_sp is MemorySpace.HBM:
                src_b, dst_b = max(1, chip_bytes(src)), max(1, chip_bytes(dst))
                reps = max(1, dst_b // src_b) if dst_b > src_b else 1
                burst = min(256, max(1, dst.slice_size(sizes)))
                hbm = work.Hbm(
                    origin, src_b, burst, work.HbmDirection.READ, Engine.TDMA,
                    act_cl, act_pe, act_sl, reps,
                )  # fmt: skip
            else:
                dst_b, burst = max(1, chip_bytes(dst)), min(256, max(1, src.slice_size(sizes)))
                hbm = work.Hbm(
                    origin, dst_b, burst, work.HbmDirection.WRITE, Engine.TDMA,
                    act_cl, act_pe, act_sl,
                )  # fmt: skip
            return ops.of((TransferPlan(TransferKind.DMA_COPY, None, (hbm,)),))

        assert s_cl is not None and s_sl is not None and d_cl is not None and d_sl is not None
        s_cl_sz, d_cl_sz = max(1, s_cl.allocated(sizes)), max(1, d_cl.allocated(sizes))
        s_sl_sz, d_sl_sz = max(1, s_sl.allocated(sizes)), max(1, d_sl.allocated(sizes))
        act_cl, act_sl = max(s_cl_sz, d_cl_sz), max(s_cl_sz * s_sl_sz, d_cl_sz * d_sl_sz)
        act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
        total_b, slice_b = max(1, chip_bytes(src), chip_bytes(dst)), max(1, dst.slice_size(sizes))
        reg_fill: tuple[work.Item, ...] = (
            (work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=slice_b),)
            if d_sp in (MemorySpace.TRF, MemorySpace.VRF) else ()
        )  # fmt: skip

        def hbm_mc() -> TransferPlan:
            src_b = max(1, chip_bytes(src))
            reps = max(
                2,
                act_cl if s_sl == d_sl else (d_sl_sz // s_sl_sz if d_sl_sz > s_sl_sz else d_sl_sz),
            )
            w_b = min(256, max(1, src.slice_size(sizes)))
            r_b = min(256, max(1, dst.slice_size(sizes)))
            w_it = work.Hbm(
                origin, src_b, w_b, work.HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl
            )
            r_it = work.Hbm(
                origin, src_b, r_b, work.HbmDirection.READ, Engine.TDMA,
                act_cl, act_pe, act_sl, reps,
            )  # fmt: skip
            return TransferPlan(TransferKind.HBM_MULTICAST, None, (w_it, r_it, *reg_fill))

        local_proj = isinstance(s_cl, Broadcast) and s_cl.size >= d_cl_sz
        if s_cl != d_cl and not local_proj:
            if d_sp is not MemorySpace.DM:
                return ops.of((hbm_mc(),))
            ring = max(2, act_cl)
            cs_items: tuple[work.Item, ...] = (
                work.Switch(origin, total_b, ring, "ClusterSwap"),
                work.Sram(origin, total_b, act_pe, True, act_sl),
                *reg_fill,
            )
            cs = TransferPlan(
                TransferKind.CLUSTER_SWAP, ly.CustomBroadcast(ring_size=ring), cs_items
            )
            return ops.pareto(ops.of((cs, hbm_mc())), dominance.plan)

        if s_sl == d_sl or (
            d_sp in (MemorySpace.TRF, MemorySpace.VRF)
            and s_el == d_el
            and route_match.local_slice_cover(s_sl, d_sl, sizes)
        ):
            if self.storage is Storage.COPY and s_sp == d_sp:
                cp = work.Sram(origin, total_b, act_pe, False, act_sl)
                return ops.of((TransferPlan(TransferKind.DMA_COPY, None, (cp,)),))
            sb = max(
                1,
                dst.slice_size(sizes)
                if d_sp in (MemorySpace.TRF, MemorySpace.VRF)
                else src.slice_size(sizes),
            )
            fill = work.Sram(origin, total_b, act_pe, False, act_sl, slice_bytes=sb)
            return ops.of((TransferPlan(TransferKind.DIRECT, None, (fill,)),))

        def sw_plan(cfg: ly.SwitchConfig, ring: int) -> TransferPlan:
            is_it = isinstance(cfg, ly.InterTranspose)
            u_it = work.ComputeUnit.SUB if is_it else None
            sw_it = work.Switch(
                origin, total_b, ring, cfg.kind,
                cfg.slice0 if isinstance(cfg, ly.InterTranspose) else None,
                slice_b if is_it else None, u_it,
            )  # fmt: skip
            sr_it = work.Sram(
                origin, total_b, act_pe, False, act_sl,
                slice_bytes=slice_b if is_it else None, unit=u_it,
            )  # fmt: skip
            return TransferPlan(TransferKind.SWITCH, cfg, (sw_it, sr_it, *reg_fill))

        sw_plans = [
            sw_plan(cfg, ring)
            for cfg, ring in switch.configs(
                switch.SliceDelta(s_sl, s_el, d_sl, d_el), sizes, machine
            )
        ]
        return ops.pareto(ops.of((*sw_plans, hbm_mc())), dominance.plan)

    def primary(self, sizes: PyMapping[str, int], machine: Machine) -> TransferPlan:
        """Returns the preferred Pareto-optimal transfer plan (switch/direct before HBM)."""
        return self.alternatives(sizes, machine).items[0]


def alternatives(
    src: ly.Tensor, dst: ly.Tensor, sizes: PyMapping[str, int],
    machine: Machine, storage: Storage = Storage.REUSE,
) -> Space[TransferPlan, Proof]:  # fmt: skip
    """Enumerates all Pareto-optimal legal transfer realizations for `src -> dst`."""
    return Transfer(src, dst, storage=storage).alternatives(sizes, machine)


def derive_transfer(
    src: ly.Tensor, dst: ly.Tensor, sizes: PyMapping[str, int],
    machine: Machine, origin: str = "transfer",
) -> TransferPlan:  # fmt: skip
    """Computes the primary `TransferPlan` algebraically from `src` to `dst` `TensorMapping`."""
    return Transfer(src, dst, origin=origin).primary(sizes, machine)
