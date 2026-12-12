"""Multi-chip broadcast ordering, cluster prefix lockstep, cluster-broadcast HBM3, and loop laws."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine


class BroadcastDrainOrderCost(NamedTuple):
    pdma_us: float
    tdma_us: float
    optimal_layer_us: float
    wall_layer_us: float
    drain_penalty_us: float
    total_us: float
    drained: bool


class PipelinedPdmaBubbleCost(NamedTuple):
    launch_p1_us: float
    bubble_us: float
    wall_layer_us: float
    total_us: float
    has_bubble: bool


class ClusterLockstepCost(NamedTuple):
    live_main_us: float
    lockstep_pad_us: float
    total_main_us: float
    total_us: float
    locked_by_scalar_prefix: bool


class UnpackedFp8ExpertCost(NamedTuple):
    hbm_floor_us: float
    loop_overhead_us: float
    per_expert_us: float
    total_us: float
    tile_steps: int
    hbm_amplification: float


class DynamicLoopCost(NamedTuple):
    iterations: int
    us_per_iter: float
    total_us: float


class SparseLoopBoundCost(NamedTuple):
    static_total_us: float
    expected_total_us: float
    overestimate_ratio: float


class RouteDispatchCost(NamedTuple):
    router_store_us: float
    dispatch_us: float
    total_us: float


def broadcast4_pdma_us(m: Machine, tx_bytes: int, *, static_us: float = 0.0) -> float:
    """Price 4-chip Broadcast PDMA (~27.5 GB/s wire plus launch overhead)."""
    require_nonneg(tx_bytes, static_us)
    if tx_bytes == 0:
        return 0.0
    gbps = 27.5 * (m.pcie_upstream_gbps / 45.90)
    launch = 7.43 * (m.multi_chip_once_us / 5.4)
    return max(static_us, launch + tx_bytes / (gbps * 1000.0))


def broadcast4_tdma_us(m: Machine, tx_bytes: int, *, static_us: float = 0.0) -> float:
    """Price 4-chip Broadcast TDMA (~37.1 GB/s DMA plus MultiChipOnce barrier)."""
    require_nonneg(tx_bytes, static_us)
    if tx_bytes == 0:
        return 0.0
    gbps = 37.1 * (m.pcie_upstream_gbps / 45.90)
    launch = 2.0 * (m.multi_chip_once_us / 5.4)
    return max(static_us, launch + tx_bytes / (gbps * 1000.0))


def broadcast4_tdma_drain_order_us(
    m: Machine,
    pdma_tx_bytes: int,
    tdma_tx_bytes: int,
    local_work_us: float,
    *,
    tdma_before_local: bool = False,
    layers: int = 1,
    base_us: float = 0.0,
) -> BroadcastDrainOrderCost:
    """Price Broadcast TDMA MultiChipOnce draining an in-flight Broadcast PDMA before local work."""
    require_nonneg(pdma_tx_bytes, tdma_tx_bytes, local_work_us, layers - 1, base_us)
    pdma_us = broadcast4_pdma_us(m, pdma_tx_bytes)
    tdma_us = broadcast4_tdma_us(m, tdma_tx_bytes)
    loc_us = local_work_us * (1.005 / m.gather_tbps)
    opt_layer = max(pdma_us, loc_us) + tdma_us
    drained = tdma_before_local and pdma_us > 0.0 and tdma_us > 0.0 and loc_us > 0.0
    wall_layer = (pdma_us + tdma_us + loc_us) if drained else opt_layer
    pen = wall_layer - opt_layer
    tot = base_us * (1.005 / m.gather_tbps) + layers * wall_layer
    return BroadcastDrainOrderCost(pdma_us, tdma_us, opt_layer, wall_layer, pen, tot, drained)


def pipelined_pdma_tdma_bubble_us(
    m: Machine,
    wave0_pdma_us: float,
    wave1_pdma_us: float,
    prep_p1_us: float,
    *,
    intervening_tdma_us: float = 0.0,
    post_serial_tdma_us: float = 0.0,
    layers: int = 1,
    base_us: float = 0.0,
) -> PipelinedPdmaBubbleCost:
    """Price inter-wave PCIe bubble from inserting TDMA between pipelined AllToAll PDMA waves."""
    require_nonneg(
        wave0_pdma_us,
        wave1_pdma_us,
        prep_p1_us,
        intervening_tdma_us,
        post_serial_tdma_us,
        layers - 1,
        base_us,
    )
    p_sc = 45.90 / m.pcie_upstream_gbps
    d_sc = 0.180 / m.sram_tdma_tbps
    w0, w1 = wave0_pdma_us * p_sc, wave1_pdma_us * p_sc
    launch_p1 = (prep_p1_us + intervening_tdma_us) * d_sc
    bubble = max(0.0, launch_p1 - w0)
    wall_layer = w0 + bubble + w1 + post_serial_tdma_us * d_sc
    return PipelinedPdmaBubbleCost(
        launch_p1, bubble, wall_layer, base_us * p_sc + layers * wall_layer, bubble > 0.0
    )


def cluster_prefix_lockstep_us(
    m: Machine,
    group_live_us: Sequence[float],
    *,
    per_cluster_prefix: bool = False,
    repacked_groups: bool = False,
    fixed_main_us: float = 0.0,
    idle_us: float = 0.0,
    layers: int = 1,
) -> ClusterLockstepCost:
    """Price chip-wide scalar commit_prefix lockstep padding across clusters and packed groups."""
    if not group_live_us:
        raise ValueError("group_live_us must be non-empty")
    require_nonneg(*group_live_us, fixed_main_us, idle_us, layers - 1)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc = m.sync_us / 0.75
    live = sum(group_live_us) * m_sc
    lockstep = max(group_live_us) * len(group_live_us) * m_sc
    locked = not (per_cluster_prefix and repacked_groups)
    pad = max(0.0, lockstep - live) if locked else 0.0
    tot_main = live + pad + fixed_main_us * m_sc
    tot = layers * (tot_main + idle_us * s_sc)
    return ClusterLockstepCost(live, pad, tot_main, tot, locked)


def collective_branch_lowering_us(
    m: Machine,
    *,
    zero_trip_bcast_loops: int = 0,
    overlapping_bcast_branches: int = 0,
    fine_tile_splits: int = 0,
    layers: int = 1,
    base_us: float = 0.0,
) -> float:
    """Price 0-trip Broadcast loops, overlapping if/else WAW MultiChipSync, and fine tile splits."""
    require_nonneg(
        zero_trip_bcast_loops,
        overlapping_bcast_branches,
        fine_tile_splits,
        layers - 1,
        base_us,
    )
    z_us = zero_trip_bcast_loops * 2.0 * (m.multi_chip_once_us / 5.4)
    b_us = overlapping_bcast_branches * 4.5 * (m.multi_chip_sync_us / 12.0)
    t_us = fine_tile_splits * 4.9 * (m.sync_us / 0.75)
    return base_us * (m.sync_us / 0.75) + layers * (z_us + b_us + t_us)


def cluster_broadcast_hbm_read_us(
    m: Machine,
    per_cluster_bytes: int,
    cluster_broadcast: int = 2,
    *,
    aligned_256b: bool = True,
    static_us: float = 0.0,
) -> float:
    """Price simultaneous C-cluster broadcast HBM3 read (C * bytes / 1,250 GB/s aligned)."""
    require_nonneg(per_cluster_bytes, cluster_broadcast - 1, static_us)
    if per_cluster_bytes == 0:
        return 0.0
    chip_bytes = per_cluster_bytes * cluster_broadcast
    gbps = (1250.0 if aligned_256b else 750.0) * (m.stream_tbps / 1.40)
    return max(static_us, chip_bytes / (gbps * 1000.0))


def unpacked_fp8_block_expert_us(
    m: Machine,
    hidden: int,
    inter: int,
    *,
    active_experts: int = 1,
    rows_per_expert: int = 1,
    packed: bool = False,
    out_groups: int = 16,
    cluster_broadcast: int = 2,
    per_expert_bytes: int | None = None,
) -> UnpackedFp8ExpertCost:
    """Price single-row un-packed FP8 block 4-row loop overhead (~72-75 us/expert, ~9x HBM)."""
    require_nonneg(
        hidden - 1,
        inter - 1,
        active_experts,
        rows_per_expert - 1,
        out_groups - 1,
        cluster_broadcast - 1,
    )
    raw_wt = 3 * hidden * inter
    wt_b = (
        (raw_wt + math.ceil(raw_wt / 16384) * 4) if per_expert_bytes is None else per_expert_bytes
    )
    require_nonneg(wt_b)
    hbm_us = cluster_broadcast_hbm_read_us(m, wt_b, cluster_broadcast)
    tiles = 2 * math.ceil(inter / (out_groups * 4)) + math.ceil(hidden / (out_groups * 4))
    loop_us = 0.0 if (packed or rows_per_expert >= 4) else tiles * 1.075 * (m.sync_us / 0.75)
    per_exp = hbm_us + loop_us
    amp = per_exp / hbm_us if hbm_us > 0.0 else 1.0
    return UnpackedFp8ExpertCost(hbm_us, loop_us, per_exp, active_experts * per_exp, tiles, amp)


def dynamic_loop_tospm_us(
    m: Machine,
    outer_trips: int,
    inner_trips: int,
    *,
    us_per_iter: float = 3.70,
    body_us: float = 0.0,
) -> DynamicLoopCost:
    """Price runtime-bounded CP to_spm sync loops (~3.7 us/iter * outer * inner)."""
    require_nonneg(outer_trips, inner_trips, us_per_iter, body_us)
    iters = outer_trips * inner_trips
    per_it = us_per_iter * (m.scalar_to_spm_us / 0.48) + body_us * (m.sync_us / 0.75)
    return DynamicLoopCost(iters, per_it, iters * per_it)


def sparse_loop_expected_us(
    m: Machine,
    static_limit: int,
    expected_trips: int,
    body_us: float,
    *,
    fixed_base_us: float = 0.0,
) -> SparseLoopBoundCost:
    """Price expected active-trip loop cost versus static upper-bound overestimation."""
    require_nonneg(static_limit, expected_trips, body_us, fixed_base_us)
    base, body = fixed_base_us * (m.sync_us / 0.75), body_us * (1.005 / m.gather_tbps)
    static_tot, exp_tot = base + static_limit * body, base + expected_trips * body
    return SparseLoopBoundCost(static_tot, exp_tot, static_tot / exp_tot if exp_tot > 0.0 else 1.0)


def route_dispatch_coalesced_us(
    m: Machine,
    experts: int,
    *,
    coalesced_lane2: bool = True,
    dm_vrf_dispatch: bool = True,
    cp_outer_trips: int = 128,
    cp_inner_trips: int = 128,
) -> RouteDispatchCost:
    """Price coalesced Lane=2 router store (3.5 vs 48.1 us) and DM/VRF RouteDispatch (70 us)."""
    require_nonneg(experts - 1, cp_outer_trips, cp_inner_trips)
    store_u = (3.5 if coalesced_lane2 else 48.1) * (1.40 / m.stream_tbps)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    disp_u = (
        70.0 * (experts / 128.0) * m_sc
        if dm_vrf_dispatch
        else dynamic_loop_tospm_us(m, cp_outer_trips, cp_inner_trips).total_us
    )
    return RouteDispatchCost(store_u, disp_u, store_u + disp_u)
