"""Step-level collective split, branch-exit PDMA drain, seam spill, and tiled TDMA laws."""

from __future__ import annotations

from typing import Literal, NamedTuple

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine


class CollectiveSplitCost(NamedTuple):
    unsplit_us: float
    split_us: float
    extra_sync_us: float
    hidden_main_us: float
    net_delta_us: float
    prefer_split: bool


class BranchSeamSpillCost(NamedTuple):
    live_pages: int
    overflow_pages: int
    spill_us: float
    total_us: float
    spills: bool


class MicrobatchBarrierCost(NamedTuple):
    drain_us: float
    weight_reload_us: float
    hbm_bounce_us: float
    branch_overhead_us: float
    overlap_across_branch_exit_us: float
    total_us: float
    code_budget_exceeded: bool


class TiledTdmaPipelineCost(NamedTuple):
    hoisted_us: float
    interleaved_us: float
    dead_gap_us: float
    prefer_hoisted: bool


class RolledChunkPrefixCost(NamedTuple):
    extra_tdma_drains: int
    tdma_drain_us: float
    prefix_loop_us: float
    dm_barrier_us: float
    overhead_us: float
    total_us: float
    prefer_static_chunk: bool
    recommended_chunk_rows: int


def collective_split_us(
    m: Machine,
    payload_bytes: int,
    collectives_per_layer: int,
    hidden_main_us: float,
    *,
    splits: int = 2,
    copy_overhead_us: float = 0.0,
    layers: int = 1,
    base_us: float = 0.0,
) -> CollectiveSplitCost:
    """Price splitting 2-chip PCIe collectives vs the fixed per-launch sync floor."""
    require_nonneg(
        payload_bytes,
        collectives_per_layer,
        hidden_main_us,
        splits - 1,
        copy_overhead_us,
        layers - 1,
        base_us,
    )
    wire_l = collectives_per_layer * (
        m.pcie_pair_sync_us + m.pcie_bidir_us_per_mib * payload_bytes / 1_048_576.0
    )
    unsplit_l = wire_l + hidden_main_us
    if splits <= 1 or collectives_per_layer == 0:
        tot = base_us + layers * unsplit_l
        return CollectiveSplitCost(tot, tot, 0.0, 0.0, 0.0, False)
    extra_sync_l = collectives_per_layer * (splits - 1) * m.pcie_pair_sync_us
    split_wire_l = wire_l + extra_sync_l
    split_l = max(split_wire_l, hidden_main_us) + copy_overhead_us
    hidden_l = min(hidden_main_us, split_wire_l)
    unsplit_tot = base_us + layers * unsplit_l
    split_tot = base_us + layers * split_l
    return CollectiveSplitCost(
        unsplit_tot,
        split_tot,
        layers * extra_sync_l,
        layers * hidden_l,
        split_tot - unsplit_tot,
        split_tot < unsplit_tot,
    )


def branch_seam_spill_us(
    m: Machine,
    branch_a_pages: int,
    branch_b_pages: int,
    *,
    both_branches_active: bool = True,
    layers: int = 1,
    base_us: float = 0.0,
    extra_loop_us: float = 0.0,
) -> BranchSeamSpillCost:
    """Price fixed-scheduler sibling-branch SRAM allocation spill across a runtime seam."""
    require_nonneg(branch_a_pages, branch_b_pages, layers - 1, base_us, extra_loop_us)
    live = (
        branch_a_pages + branch_b_pages
        if both_branches_active
        else max(branch_a_pages, branch_b_pages)
    )
    ovf = max(0, live - m.sram_pages)
    if ovf == 0:
        return BranchSeamSpillCost(live, 0, 0.0, base_us + layers * extra_loop_us, False)
    sb = ovf * m.sram_page_bytes * m.slices_per_chip
    spill_l = sb / (m.burst_tbps * 1e6) + m.gather_start_us + sb / (m.gather_tbps * 1e6)
    spill_tot = layers * spill_l
    return BranchSeamSpillCost(
        live, ovf, spill_tot, base_us + spill_tot + layers * extra_loop_us, True
    )


def microbatch_branch_barrier_cost(
    m: Machine,
    in_flight_pdma_us: float = 0.0,
    *,
    order_mode: Literal["source", "dag"] = "source",
    runtime_branch_guarded: bool = True,
    microbatch_factor: int = 1,
    extra_weight_reload_us: float = 0.0,
    bounce_ops: int = 0,
    branch_guard_pairs: int = 0,
    overlap_work_us: float = 0.0,
    prefix_credit_us: float = 0.0,
    layers: int = 1,
    base_us: float = 0.0,
    code_bytes: int = 0,
) -> MicrobatchBarrierCost:
    """Price fixed-schedule runtime-branch PDMA drain, 2x weight reload, HBM bounce, and guards."""
    require_nonneg(
        in_flight_pdma_us,
        microbatch_factor - 1,
        extra_weight_reload_us,
        bounce_ops,
        branch_guard_pairs,
        overlap_work_us,
        prefix_credit_us,
        layers - 1,
        base_us,
        code_bytes,
    )
    if microbatch_factor not in (1, 2):
        raise ValueError(f"microbatch_factor must be 1 or 2, got {microbatch_factor}")
    pcie_scale = m.pcie_bidir_us_per_mib / 39.35
    dma_scale = 1.005 / m.gather_tbps
    drains = order_mode == "source" and runtime_branch_guarded
    if drains and in_flight_pdma_us > 0.0:
        drain_l = in_flight_pdma_us * pcie_scale + m.branch_exit_drain_us + 1.6 * m.sync_us
        ovl_l = 0.0
    elif in_flight_pdma_us > 0.0:
        ovl_l = min(in_flight_pdma_us * pcie_scale, overlap_work_us)
        drain_l = in_flight_pdma_us * pcie_scale - ovl_l
    else:
        drain_l, ovl_l = 0.0, 0.0
    reload_l = extra_weight_reload_us * dma_scale if microbatch_factor == 2 else 0.0
    bounce_l = bounce_ops * m.pdma_hbm_three_tensor_bounce_us if microbatch_factor == 2 else 0.0
    guard_l = branch_guard_pairs * m.branch_dispatch_sync_us if runtime_branch_guarded else 0.0
    layer_tot = max(0.0, drain_l + reload_l + bounce_l + guard_l - prefix_credit_us)
    return MicrobatchBarrierCost(
        layers * drain_l,
        layers * reload_l,
        layers * bounce_l,
        layers * guard_l,
        layers * ovl_l,
        base_us + layers * layer_tot,
        code_bytes > m.pe_code_budget_bytes,
    )


def tiled_tdma_pipeline_us(
    m: Machine,
    total_tdma_us: float,
    dead_gaps: int,
    dead_gap_us: float,
    *,
    hoist_shuffles: bool = True,
    layers: int = 1,
    base_us: float = 0.0,
) -> TiledTdmaPipelineCost:
    """Price hoisting tiled TDMA shuffles ahead of ChipOnce+add_peer+store vs interleaving."""
    require_nonneg(total_tdma_us, dead_gaps, dead_gap_us, layers - 1, base_us)
    scale = m.tdma_shuffle_us_per_mib / 32.8
    tdma_l = total_tdma_us * scale
    gap_l = dead_gaps * dead_gap_us * (m.sync_us / 0.75)
    hoist_tot = base_us + layers * tdma_l
    inter_tot = base_us + layers * (tdma_l + gap_l)
    return TiledTdmaPipelineCost(
        hoist_tot,
        inter_tot,
        0.0 if hoist_shuffles else layers * gap_l,
        hoist_tot < inter_tot,
    )


def rolled_chunk_prefix_cost(
    m: Machine,
    live_rows: int,
    *,
    compute_tiles: int = 1,
    tdma_iters: int = 1,
    static_tdma_iters: int = 1,
    rolled_prefix_ops: int = 0,
    dm_store_barrier: bool = False,
    layers: int = 1,
    base_us: float = 0.0,
) -> RolledChunkPrefixCost:
    """Price rolled dynamic-prefix loops and split TDMA drains vs static chunk tiers."""
    require_nonneg(
        live_rows,
        compute_tiles - 1,
        tdma_iters,
        static_tdma_iters,
        rolled_prefix_ops,
        layers - 1,
        base_us,
    )
    extra_drains = max(0, tdma_iters - static_tdma_iters)
    tdma_l = extra_drains * m.loop_barrier_drain_us
    prefix_l = rolled_prefix_ops * compute_tiles * m.micro_tile_loop_overhead_us
    barrier_l = (
        (m.if_branch_dma_drain_us if compute_tiles > 1 else m.sync_us) if dm_store_barrier else 0.0
    )
    oh_l = tdma_l + prefix_l + barrier_l
    rec_chunk = 64 if live_rows <= 128 else 256
    return RolledChunkPrefixCost(
        extra_drains,
        layers * tdma_l,
        layers * prefix_l,
        layers * barrier_l,
        layers * oh_l,
        base_us + layers * oh_l,
        oh_l > 0.0,
        rec_chunk,
    )


def rolled_loop_parity_penalty_us(
    m: Machine,
    rolled_trips: int,
    unroll_factor: int,
    tail_dma_collision_us: float,
    units: int = 1,
    *,
    extra_unit_stall_us: float = 0.0,
    base_us: float = 0.0,
) -> float:
    """Price remainder-loop DMA/compute collision when peeling turns an even rolled loop odd."""
    require_nonneg(
        rolled_trips,
        unroll_factor - 1,
        tail_dma_collision_us,
        units,
        extra_unit_stall_us,
        base_us,
    )
    scale = 1.005 / m.gather_tbps
    odd_pen = (
        0.0 if (unroll_factor <= 1 or rolled_trips % unroll_factor == 0) else tail_dma_collision_us
    )
    return base_us + units * (odd_pen + extra_unit_stall_us) * scale
