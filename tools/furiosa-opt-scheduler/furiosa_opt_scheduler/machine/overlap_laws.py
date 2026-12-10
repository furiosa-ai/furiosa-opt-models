"""General RNGD engine, TRF-half, store-reduce, and multi-gather overlap ordering laws."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine
from .step_laws import (
    BranchSeamSpillCost as BranchSeamSpillCost,
    MicrobatchBarrierCost as MicrobatchBarrierCost,
    TiledTdmaPipelineCost as TiledTdmaPipelineCost,
    branch_seam_spill_us as branch_seam_spill_us,
    microbatch_branch_barrier_cost as microbatch_branch_barrier_cost,
    tiled_tdma_pipeline_us as tiled_tdma_pipeline_us,
)

GatherIssueMode = Literal[
    "early_before_restore",
    "two_ahead_pingpong",
    "post_contraction",
    "branched_in_closure",
]


class InterleavedStoreReduceCost(NamedTuple):
    serialized: bool
    per_store_stall_us: float
    penalty_us: float
    total_us: float
    prefer_batched: bool


class MainSubTrfOverlap(NamedTuple):
    wall_us: float
    optimal_wall_us: float
    hidden_sub_us: float
    serialized_penalty_us: float
    trf_conflict: bool
    overlapped: bool


class SubVrfHoistOverlap(NamedTuple):
    wall_us: float
    optimal_wall_us: float
    exposed_sub_us: float
    hidden_sub_us: float
    fully_hidden: bool


class DmaConsumerPriority(NamedTuple):
    consumer_ready_us: float
    wall_us: float
    optimal_wall_us: float
    regression_us: float
    urgent_first: bool


class EarlyGatherOverlap(NamedTuple):
    per_round_us: float
    total_us: float
    optimal_total_us: float
    overhead_us: float
    issue_mode: GatherIssueMode


class MultiGatherOrder(NamedTuple):
    consumer_start_us: float
    wall_us: float
    optimal_wall_us: float
    overhead_us: float
    qualifies_long_window: bool


def interleaved_store_reduce_penalty_us(
    m: Machine,
    interleaved_stores: int,
    contraction_burst_us: float = 0.0,
    store_dma_us: float = 0.0,
    *,
    batched_outside_burst: bool = False,
) -> InterleavedStoreReduceCost:
    """Price serialization from interleaving HBM stores inside inter-slice-reducing bursts."""
    require_nonneg(interleaved_stores, contraction_burst_us, store_dma_us)
    base = max(contraction_burst_us, store_dma_us)
    stall = m.inter_slice_reduce_store_stall_us
    if batched_outside_burst or interleaved_stores == 0:
        return InterleavedStoreReduceCost(False, stall, 0.0, base, True)
    pen = interleaved_stores * stall
    return InterleavedStoreReduceCost(True, stall, pen, base + pen, True)


def main_sub_trf_overlap_us(
    m: Machine,
    main_us: float,
    sub_trf_write_us: float,
    *,
    sub_vrf_scale_us: float = 0.0,
    disjoint_trf_halves: bool = True,
    main_before_sub: bool = True,
    groups: int = 1,
    passes: int = 1,
    loop_carried_trf_fill: bool | None = None,
) -> MainSubTrfOverlap:
    """Overlap Main TRF-half reads with disjoint Sub ToTrf writes + VRF scale loads."""
    require_nonneg(main_us, sub_trf_write_us, sub_vrf_scale_us, groups - 1, passes - 1)
    if loop_carried_trf_fill is not None:
        fill = sub_trf_write_us * (m.sync_us / 0.75)
        exp_blk = 1 if (loop_carried_trf_fill and disjoint_trf_halves) else math.ceil(groups / 2)
        opt = passes * (groups * main_us + fill)
        wall = passes * (groups * main_us + exp_blk * fill)
        hid = passes * max(0, groups - exp_blk) * min(main_us, fill)
        return MainSubTrfOverlap(
            wall, opt, hid, max(0.0, wall - opt), not disjoint_trf_halves, loop_carried_trf_fill
        )
    sub_tot = sub_trf_write_us + sub_vrf_scale_us
    if disjoint_trf_halves:
        opt_g = max(main_us, sub_tot)
        if main_before_sub:
            ov = main_us > 0.0 and sub_tot > 0.0
            return MainSubTrfOverlap(
                groups * opt_g,
                groups * opt_g,
                groups * min(main_us, sub_tot),
                0.0,
                False,
                ov,
            )
        wall_g = sub_tot + main_us
        return MainSubTrfOverlap(
            groups * wall_g,
            groups * opt_g,
            0.0,
            groups * (wall_g - opt_g),
            False,
            False,
        )
    conflict = main_before_sub and main_us > 0.0 and sub_trf_write_us > 0.0
    opt_g = sub_tot + main_us
    wall_g = (max(main_us, sub_tot) + m.trf_write_contention_us) if conflict else opt_g
    return MainSubTrfOverlap(
        groups * wall_g,
        groups * opt_g,
        0.0,
        max(0.0, groups * (wall_g - opt_g)),
        conflict,
        False,
    )


def sub_vrf_hoist_overlap_us(
    main_us: float,
    small_vrf_bcast_us: float,
    long_totrf_bcast_us: float,
    *,
    deferred_sub_vrf_us: float = 0.0,
    hoist_vrf_before_totrf: bool = True,
    defer_sub_after_main: bool = True,
) -> SubVrfHoistOverlap:
    """Hoist small Sub VRF broadcast ahead of long ToTrf and defer independent Sub loads to Main."""
    require_nonneg(main_us, small_vrf_bcast_us, long_totrf_bcast_us, deferred_sub_vrf_us)
    opt = long_totrf_bcast_us + max(main_us, deferred_sub_vrf_us)
    pre_stall = 0.0 if hoist_vrf_before_totrf else small_vrf_bcast_us
    post = (
        max(main_us, deferred_sub_vrf_us)
        if defer_sub_after_main
        else (deferred_sub_vrf_us + main_us)
    )
    wall = long_totrf_bcast_us + pre_stall + post
    exposed = wall - opt
    hidden = (small_vrf_bcast_us if hoist_vrf_before_totrf else 0.0) + (
        min(main_us, deferred_sub_vrf_us) if defer_sub_after_main else 0.0
    )
    return SubVrfHoistOverlap(wall, opt, exposed, hidden, exposed == 0.0)


def dma_consumer_priority_us(
    urgent_bulk_dma_us: float,
    non_urgent_gather_us: float,
    immediate_consumer_us: float,
    *,
    urgent_first: bool = True,
    prior_compute_us: float = 0.0,
    issue_delay_us: float = 0.0,
) -> DmaConsumerPriority:
    """Issue urgent bulk DMA ahead of non-urgent DMA on the in-order DmaEngine FIFO."""
    require_nonneg(
        urgent_bulk_dma_us,
        non_urgent_gather_us,
        immediate_consumer_us,
        prior_compute_us,
        issue_delay_us,
    )
    opt_ready = max(prior_compute_us, urgent_bulk_dma_us)
    opt_wall = max(opt_ready + immediate_consumer_us, urgent_bulk_dma_us + non_urgent_gather_us)
    if urgent_first:
        wall = max(
            opt_ready + immediate_consumer_us,
            urgent_bulk_dma_us + issue_delay_us + non_urgent_gather_us,
        )
        return DmaConsumerPriority(opt_ready, wall, opt_wall, max(0.0, wall - opt_wall), True)
    late_ready = max(prior_compute_us, non_urgent_gather_us + urgent_bulk_dma_us)
    late_wall = late_ready + immediate_consumer_us
    return DmaConsumerPriority(
        late_ready, late_wall, opt_wall, max(0.0, late_wall - opt_wall), False
    )


def early_gather_round_us(
    m: Machine,
    gather_us: float,
    restore_us: float,
    contraction_us: float,
    *,
    issue_mode: GatherIssueMode = "early_before_restore",
    rounds: int = 1,
    extra_window_us: float = 0.0,
) -> EarlyGatherOverlap:
    """Compare early-before-restore and 2-ahead gather issue vs post-contraction and branched."""
    require_nonneg(gather_us, restore_us, contraction_us, rounds - 1, extra_window_us)
    cp = min(m.gather_cp_hold_us, gather_us)
    compute = restore_us + contraction_us
    opt_per = max(gather_us, compute)
    match issue_mode:
        case "early_before_restore":
            per = max(gather_us, cp + compute)
        case "two_ahead_pingpong":
            per = max(gather_us, compute + extra_window_us)
        case "post_contraction":
            per = restore_us + max(contraction_us, gather_us)
        case "branched_in_closure":
            per = compute + gather_us
        case unreachable:
            assert_never(unreachable)
    tot = rounds * per
    opt_tot = rounds * opt_per
    return EarlyGatherOverlap(per, tot, opt_tot, max(0.0, tot - opt_tot), issue_mode)


def multi_gather_order_us(
    m: Machine,
    contraction_us: float,
    small_gather_us: float,
    large_gather_us: float,
    immediate_consumer_us: float,
    *,
    small_first: bool = True,
    prior_dma_us: float = 0.0,
) -> MultiGatherOrder:
    """Under a >=50 us contraction, issue small immediate gathers before a large next-stage one."""
    require_nonneg(
        contraction_us, small_gather_us, large_gather_us, immediate_consumer_us, prior_dma_us
    )
    qualifies = contraction_us >= m.multi_gather_window_min_us
    opt_start = max(contraction_us, prior_dma_us + small_gather_us)
    opt_wall = max(
        opt_start + immediate_consumer_us,
        prior_dma_us + small_gather_us + large_gather_us,
    )
    if small_first:
        return MultiGatherOrder(opt_start, opt_wall, opt_wall, 0.0, qualifies)
    late_start = max(contraction_us, prior_dma_us + large_gather_us + small_gather_us)
    late_wall = late_start + immediate_consumer_us
    return MultiGatherOrder(
        late_start, late_wall, opt_wall, max(0.0, late_wall - opt_wall), qualifies
    )
