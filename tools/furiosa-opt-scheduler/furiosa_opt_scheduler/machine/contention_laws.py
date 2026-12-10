"""General RNGD contention, broadcast, strided-view, packing, and code-budget physics laws."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from .link_laws import require_nonneg
from .spec import Machine


class SmallBroadcastChoice(NamedTuple):
    path: Literal["one_slice_sub_bcast", "tdma_broadcast"]
    exposed_us: float
    tdma_us: float
    sub_bcast_us: float
    saved_us: float


class StridedViewCost(NamedTuple):
    direction: Literal["store", "read"]
    latency_us: float
    asymmetry_ratio: float


class SwitchContentionReport(NamedTuple):
    has_contention: bool
    penalty_us: float
    exposed_bcast_us: float


class TrfContentionReport(NamedTuple):
    has_hazard: bool
    penalty_us: float
    reason: str


class TrfAllocationResult(NamedTuple):
    fits_aligned_slot: bool
    free_aligned_slots: int
    used_kib: float
    reason: str


class InDmFoldChoice(NamedTuple):
    fold_in_dm: bool
    folded_us: float
    hbm_roundtrip_us: float
    saved_us: float


class WeightPackingChoice(NamedTuple):
    packing: Literal["two_part", "folded"]
    weight_bytes: int
    dma_us: float
    scale_bcast_us: float
    total_us: float
    param_compat: bool


@dataclass(frozen=True, slots=True)
class LoopCandidate:
    """One loop nest eligible for unrolling vs remaining rolled under PE code-region budget."""

    name: str
    trips: int
    extra_code_bytes: int
    hot: bool = True
    barrier_us_per_trip: float | None = None

    def __post_init__(self) -> None:
        if not self.name or self.trips < 1 or self.extra_code_bytes < 0:
            raise ValueError("LoopCandidate requires non-empty name, trips >= 1, extra_bytes >= 0")


@dataclass(frozen=True, slots=True)
class CodeBudgetPlan:
    """Certified loop unroll/roll selection under an explicit PE code-region byte budget."""

    base_code_bytes: int
    budget_bytes: int
    total_code_bytes: int
    unrolled: Sequence[str]
    rolled: Sequence[str]
    saved_us: float
    fits_budget: bool


def small_broadcast_choice(
    m: Machine, payload_bytes: int, *, overlap_dma_us: float = 0.0, active_slices: int = 256
) -> SmallBroadcastChoice:
    """Compare 1-slice load + Sub CustomBroadcast(256) against all-slice TDMA broadcast."""
    require_nonneg(payload_bytes, overlap_dma_us, active_slices - 1)
    if payload_bytes == 0:
        return SmallBroadcastChoice("one_slice_sub_bcast", 0.0, 0.0, 0.0, 0.0)
    scale = max(1.0, payload_bytes / 4096.0) * (active_slices / 256.0)
    tdma_u = m.tdma_bcast_all_slices_us * max(1.0, payload_bytes / 4096.0)
    load_u = m.one_slice_load_us * max(1.0, payload_bytes / 4096.0)
    bcast_u = m.sub_custom_bcast_256_small_us * scale
    exposed_sub = max(0.0, bcast_u - overlap_dma_us)
    alt_u = load_u + exposed_sub
    if alt_u <= tdma_u:
        return SmallBroadcastChoice("one_slice_sub_bcast", alt_u, tdma_u, bcast_u, tdma_u - alt_u)
    return SmallBroadcastChoice("tdma_broadcast", tdma_u, tdma_u, bcast_u, 0.0)


def strided_view_transfer_us(
    m: Machine, nbytes: int, *, slice_stride_bytes: int = 128, is_store: bool = True
) -> StridedViewCost:
    """Price strided 128 B/slice HBM view store (6.24 us/64 KiB) vs reverse read (0.75 us)."""
    require_nonneg(nbytes, slice_stride_bytes - 1)
    ratio = m.strided_128b_store_64k_us / m.strided_128b_read_64k_us
    if nbytes == 0:
        return StridedViewCost("store" if is_store else "read", 0.0, ratio)
    unit = max(1.0, nbytes / 65_536.0)
    stride_fac = max(1.0, 128.0 / min(128, slice_stride_bytes))
    if is_store:
        us = m.strided_128b_store_64k_us * unit * stride_fac
        return StridedViewCost("store", us, ratio)
    us = m.strided_128b_read_64k_us * unit
    return StridedViewCost("read", us, ratio)


def switch_ring_contention_us(
    m: Machine,
    main_switch_us: float,
    sub_bcast_us: float,
    overlap_us: float,
    *,
    exposed_bcast_count: int = 0,
) -> SwitchContentionReport:
    """Price shared slice-ring switch contention when Main switch overlaps Sub broadcast."""
    require_nonneg(main_switch_us, sub_bcast_us, overlap_us, exposed_bcast_count)
    denom = min(main_switch_us, sub_bcast_us)
    frac = min(1.0, overlap_us / denom) if denom > 0.0 else 0.0
    pen = m.switch_ring_contention_us * frac if frac > 0.0 else 0.0
    exp_u = exposed_bcast_count * m.exposed_custom_bcast_256_us
    return SwitchContentionReport(frac > 0.0, pen, exp_u)


def trf_half_contention_us(
    m: Machine,
    main_trf_half: int,
    sub_trf_half: int,
    overlap_us: float,
    *,
    concurrent_writes: bool = False,
) -> TrfContentionReport:
    """Guard against concurrent Main/Sub same-half TRF access or dual-engine TRF writes."""
    require_nonneg(overlap_us)
    if overlap_us <= 0.0:
        return TrfContentionReport(False, 0.0, "disjoint_in_time")
    if concurrent_writes:
        return TrfContentionReport(True, m.trf_write_contention_us, "simultaneous_trf_write")
    same_half = (
        main_trf_half >= 0
        and sub_trf_half >= 0
        and (main_trf_half == sub_trf_half or main_trf_half == 2 or sub_trf_half == 2)
    )
    if same_half:
        return TrfContentionReport(True, m.trf_write_contention_us, "same_trf_half_contention")
    return TrfContentionReport(False, 0.0, "disjoint_trf_halves")


def check_trf_allocation(
    m: Machine, tensor_kibs: Sequence[float], *, required_aligned_slot_kib: float = 32.0
) -> TrfAllocationResult:
    """Check whether separate small TRF buffers fragment aligned half-TRF slots."""
    require_nonneg(required_aligned_slot_kib)
    for k in tensor_kibs:
        require_nonneg(k)
    half = float(m.trf_half_kib)
    used = sum(tensor_kibs)
    if used > float(m.trf_total_kib) + 1e-9:
        return TrfAllocationResult(False, 0, used, "exceeds_trf_capacity")
    if len(tensor_kibs) <= 1:
        free_slots = 1 if (used <= half and required_aligned_slot_kib <= half) else 0
        ok = free_slots >= 1
        return TrfAllocationResult(ok, free_slots, used, "single_contiguous_half" if ok else "full")
    # Two or more distinct allocations placed across both TRF halves block a 32-KiB aligned slot.
    half_used = [0.0, 0.0]
    for idx, kib in enumerate(tensor_kibs):
        slot = idx % 2
        half_used[slot] += kib
    free_slots = sum(1 for u in half_used if u == 0.0 and required_aligned_slot_kib <= half + 1e-9)
    ok = free_slots >= 1
    return TrfAllocationResult(ok, free_slots, used, "aligned_slot_free" if ok else "split_frag")


def in_dm_substep_fold_choice(
    m: Machine,
    intermediate_bytes: int,
    compute_us: float,
    *,
    working_bytes_per_slice: int,
    extra_bcasts_saved: int = 0,
    store_stride_bytes: int = 128,
) -> InDmFoldChoice:
    """Compare direct in-DM sub-step fold against HBM spill + gather + intermediate broadcasts."""
    require_nonneg(intermediate_bytes, compute_us, working_bytes_per_slice, extra_bcasts_saved)
    cap = m.sram_pages * m.sram_page_bytes
    store_u = (
        strided_view_transfer_us(
            m, intermediate_bytes, slice_stride_bytes=store_stride_bytes
        ).latency_us
        if store_stride_bytes == 128 and intermediate_bytes <= 131_072
        else max(intermediate_bytes / 1_048_576.0 * 1.35, m.store_launch_us)
    )
    gather_u = (
        m.gather_start_us + intermediate_bytes / (m.gather_tbps * 1e6)
        if intermediate_bytes > 0
        else 0.0
    )
    bcast_u = extra_bcasts_saved * m.sub_custom_bcast_256_small_us
    hbm_u = compute_us + store_u + gather_u + m.sync_us + bcast_u
    fits = working_bytes_per_slice <= cap
    if fits and compute_us < hbm_u:
        return InDmFoldChoice(True, compute_us, hbm_u, hbm_u - compute_us)
    return InDmFoldChoice(False, hbm_u, hbm_u, 0.0)


def weight_packing_choice(
    m: Machine,
    two_part_bytes: int,
    *,
    allow_prepack: bool = True,
    scale_broadcasts: int = 2,
) -> WeightPackingChoice:
    """Compare 2-part (hi+lo) + runtime scale broadcast vs 1-part folded weight prepack."""
    require_nonneg(two_part_bytes, scale_broadcasts)
    if allow_prepack:
        wb = math.ceil(two_part_bytes / 2)
        dma_u = m.gather_start_us + wb / (m.gather_tbps * 1e6) if wb > 0 else 0.0
        return WeightPackingChoice("folded", wb, dma_u, 0.0, dma_u, False)
    dma_u = (
        m.gather_start_us + two_part_bytes / (m.gather_tbps * 1e6) if two_part_bytes > 0 else 0.0
    )
    sb_u = scale_broadcasts * (m.one_slice_load_us + m.sub_custom_bcast_256_small_us)
    return WeightPackingChoice("two_part", two_part_bytes, dma_u, sb_u, dma_u + sb_u, True)


def select_loop_unrolls(
    m: Machine,
    base_code_bytes: int,
    loops: Sequence[LoopCandidate],
    *,
    budget_bytes: int | None = None,
) -> CodeBudgetPlan:
    """Select hot loops to unroll vs cold loops to keep rolled under explicit PE code budget."""
    lim = m.pe_code_budget_bytes if budget_bytes is None else budget_bytes
    require_nonneg(base_code_bytes, lim)
    scored = []
    for lp in loops:
        per_trip = (
            m.loop_barrier_drain_us if lp.barrier_us_per_trip is None else lp.barrier_us_per_trip
        )
        gain = max(0, lp.trips - 1) * per_trip if lp.hot else 0.0
        density = gain / max(1, lp.extra_code_bytes)
        scored.append((lp.hot, density, gain, lp))
    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3].name), reverse=True)
    used = base_code_bytes
    unrolled: list[str] = []
    rolled: list[str] = []
    saved = 0.0
    for is_hot, _, gain, lp in scored:
        if is_hot and gain > 0.0 and used + lp.extra_code_bytes <= lim:
            used += lp.extra_code_bytes
            unrolled.append(lp.name)
            saved += gain
        else:
            rolled.append(lp.name)
    return CodeBudgetPlan(
        base_code_bytes, lim, used, tuple(unrolled), tuple(rolled), saved, used <= lim
    )
