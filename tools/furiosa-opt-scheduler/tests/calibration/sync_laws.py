"""Sync-merge DramReuse, inline prefix-gather, scatter burst cliff, source-order sync, wave laws."""

from __future__ import annotations

from typing import NamedTuple

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine

INLINE_PREFIX_MAX_ENTRIES = 32


class MergePendingSyncCost(NamedTuple):
    dram_reuse_us: float
    page_update_us: float
    reuse_wait_us: float
    penalty_us: float
    total_us: float
    safe: bool


class InlinePrefixGatherCost(NamedTuple):
    gather_path_us: float
    critical_path_us: float
    wall_us: float
    exposed_saving_us: float
    off_critical_path: bool
    inline_eligible: bool


class DmaScatterBurstCost(NamedTuple):
    effective_gbps: float
    scatter_us: float
    exposed_us: float
    cliff_ratio: float
    hidden_under_tu: bool


class SourceOrderSyncStallCost(NamedTuple):
    stall_per_group_us: float
    total_stall_us: float
    total_us: float
    stall_hidden: bool


class WaveOffsetsExtractCost(NamedTuple):
    extract_us: float
    wave_compaction_us: float
    experts_us: float
    total_us: float


class ControlTableDrainCost(NamedTuple):
    per_layer_drain_us: float
    total_drain_us: float
    total_us: float
    hidden_in_dispatch: bool


class PerClusterPrefixCeilingCost(NamedTuple):
    naive_half_lockstep_us: float
    ideal_inter_cluster_saving_us: float
    dram_reuse_coupling_us: float
    net_saving_per_layer_us: float
    net_saving_total_us: float
    total_us: float


def merge_pending_sync_penalty_us(
    m: Machine,
    *,
    loop_limit: int = 1,
    has_scatter: bool = False,
    merge_attempted: bool = False,
    extra_dram_reuse: int | None = None,
    extra_page_updates: int | None = None,
    extra_reuse_dma_waits: int | None = None,
    base_us: float = 0.0,
) -> MergePendingSyncCost:
    """Price in-loop DramReuse ClusterSync and page-reuse stalls from unsafe pending-sync merge."""
    require_nonneg(loop_limit - 1, base_us)
    s_sc = m.sync_us / 0.75
    base = base_us * s_sc
    unsafe = merge_attempted and (loop_limit > 1 or has_scatter)
    if not unsafe:
        return MergePendingSyncCost(0.0, 0.0, 0.0, 0.0, base, True)
    dr = (
        max(1, min(3, (loop_limit - 1) + int(has_scatter)))
        if extra_dram_reuse is None
        else extra_dram_reuse
    )
    pu = 10 if extra_page_updates is None else extra_page_updates
    rw = 308 if extra_reuse_dma_waits is None else extra_reuse_dma_waits
    require_nonneg(dr, pu, rw)
    dram_reuse_us = dr * m.loop_barrier_drain_us
    page_update_us = pu * 2.50 * s_sc
    reuse_wait_us = rw * 0.168 * (m.cp_cmd_us / 0.075)
    penalty = dram_reuse_us + page_update_us + reuse_wait_us
    return MergePendingSyncCost(
        dram_reuse_us, page_update_us, reuse_wait_us, penalty, base + penalty, False
    )


def inline_prefix_gather_us(
    m: Machine,
    *,
    listed_gathers: int = 0,
    inline_gathers: int = 0,
    entries_per_pe: int = 32,
    critical_path_us: float = 0.0,
    aux_base_us: float = 0.0,
) -> InlinePrefixGatherCost:
    """Price small (<=32-entry/PE) Inline vs Listed prefix gathers under critical-path load."""
    require_nonneg(
        listed_gathers, inline_gathers, entries_per_pe - 1, critical_path_us, aux_base_us
    )
    eligible = entries_per_pe <= INLINE_PREFIX_MAX_ENTRIES
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    per_listed = m.gather_start_us + m.gather_cp_hold_us + entries_per_pe * m.pert_index_us
    per_inline = (
        m.dm_prefix_ctrl_us + entries_per_pe * 0.005 * (m.dm_prefix_ctrl_us / 0.30)
        if eligible
        else per_listed
    )
    total_gathers = listed_gathers + inline_gathers
    base_aux = aux_base_us * d_sc
    baseline_path = base_aux + total_gathers * per_listed
    gather_path = base_aux + listed_gathers * per_listed + inline_gathers * per_inline
    crit = critical_path_us * m_sc
    if crit > 0.0:
        base_wall = max(crit, baseline_path)
        wall = max(crit, gather_path)
        off_crit = baseline_path <= crit
    else:
        base_wall = baseline_path
        wall = gather_path
        off_crit = False
    saving = max(0.0, base_wall - wall)
    return InlinePrefixGatherCost(gather_path, crit, wall, saving, off_crit, eligible)


def dma_scatter_burst_cliff_us(
    m: Machine,
    payload_bytes: int,
    burst_bytes: int,
    *,
    overlap_tu_us: float = 0.0,
) -> DmaScatterBurstCost:
    """Price DmaCommandScatter 32x sub-128B burst cliff (256B: 272 GB/s, 128B: 30.7, 64B: 8.5)."""
    require_nonneg(payload_bytes, burst_bytes - 1, overlap_tu_us)
    if payload_bytes == 0:
        return DmaScatterBurstCost(0.0, 0.0, 0.0, 1.0, True)
    s_sc = m.stream_tbps / 1.40
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    if burst_bytes >= 256:
        base_gbps = 272.2
    elif burst_bytes >= 128:
        base_gbps = 30.72 + (272.2 - 30.72) * (burst_bytes - 128) / 128.0
    elif burst_bytes >= 64:
        base_gbps = 8.52 + (30.72 - 8.52) * (burst_bytes - 64) / 64.0
    else:
        base_gbps = 8.52 * (burst_bytes / 64.0)
    gbps = base_gbps * s_sc
    scat_u = payload_bytes / (gbps * 1000.0)
    base_256 = payload_bytes / (272.2 * s_sc * 1000.0)
    tu_u = overlap_tu_us * m_sc
    exposed = max(0.0, scat_u - tu_u) if tu_u > 0.0 else scat_u
    return DmaScatterBurstCost(
        gbps, scat_u, exposed, scat_u / base_256, tu_u > 0.0 and scat_u <= tu_u
    )


def source_order_cluster_sync_stall_us(
    m: Machine,
    preceding_dma_us: float,
    interleaved_tu_us: float,
    *,
    groups: int = 1,
    base_us: float = 0.0,
) -> SourceOrderSyncStallCost:
    """Price global ClusterSync TU stall under source-graph order when DMA2 precedes TU work."""
    require_nonneg(preceding_dma_us, interleaved_tu_us, groups - 1, base_us)
    d_sc = 1.005 / m.gather_tbps
    s_sc = m.sync_us / 0.75
    stall_grp = max(0.0, preceding_dma_us - interleaved_tu_us) * d_sc
    tot_stall = groups * stall_grp
    base = base_us * s_sc
    return SourceOrderSyncStallCost(stall_grp, tot_stall, base + tot_stall, stall_grp == 0.0)


def wave_offsets_extract_us(
    m: Machine,
    waves: int,
    *,
    active_experts: int = 256,
    per_expert_us: float = 5.15,
    wave_compaction_us: float = 66.3,
    fixed_base_us: float = 0.0,
) -> WaveOffsetsExtractCost:
    """Price linear extract_wave_offsets (~73 us/wave) and super-group pipelined expert waves."""
    require_nonneg(waves - 1, active_experts, per_expert_us, wave_compaction_us, fixed_base_us)
    s_sc = m.sync_us / 0.75
    d_sc = 1.005 / m.gather_tbps
    extract_u = waves * 73.0 * s_sc
    comp_u = waves * wave_compaction_us * s_sc
    exp_u = active_experts * waves * per_expert_us * d_sc
    base_u = fixed_base_us * d_sc
    return WaveOffsetsExtractCost(extract_u, comp_u, exp_u, extract_u + comp_u + exp_u + base_u)


def control_table_prologue_drain_us(
    m: Machine,
    *,
    cluster_syncs: int = 2,
    core_syncs: int = 5,
    extra_dmas: int = 7,
    published_in_dispatch: bool = False,
    layers: int = 40,
    base_us: float = 0.0,
) -> ControlTableDrainCost:
    """Price single-cluster control-table prologue ClusterSync/CoreSync drain vs dispatch fuse."""
    require_nonneg(cluster_syncs, core_syncs, extra_dmas, layers - 1, base_us)
    d_sc = 1.005 / m.gather_tbps
    base = base_us * d_sc
    if published_in_dispatch:
        return ControlTableDrainCost(0.0, 0.0, base, True)
    per_layer = (
        cluster_syncs * m.loop_barrier_drain_us
        + core_syncs * m.core_sync_us
        + extra_dmas * 0.80714 * d_sc
    )
    tot_drain = layers * per_layer
    return ControlTableDrainCost(per_layer, tot_drain, base + tot_drain, False)


def per_cluster_prefix_ceiling_us(
    m: Machine,
    *,
    total_lockstep_us: float,
    main_bound_inter_skew_us: float,
    dram_reuse_scatter_barriers: int = 8,
    per_cluster_enabled: bool = True,
    prologue_drain_us: float = 0.0,
    layers: int = 40,
    baseline_total_us: float = 0.0,
) -> PerClusterPrefixCeilingCost:
    """Price per-cluster prefix savings bounded by Main-only skew and DramReuse scatter syncs."""
    require_nonneg(
        total_lockstep_us,
        main_bound_inter_skew_us,
        dram_reuse_scatter_barriers,
        prologue_drain_us,
        layers - 1,
        baseline_total_us,
    )
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 1.005 / m.gather_tbps
    s_sc = m.sync_us / 0.75
    naive_half = 0.5 * total_lockstep_us * m_sc
    clamped_inter = min(total_lockstep_us, main_bound_inter_skew_us)
    ideal_save = clamped_inter * m_sc if per_cluster_enabled else 0.0
    coupling = (
        min(clamped_inter, dram_reuse_scatter_barriers * 1.10) * (m.loop_barrier_drain_us / 2.20)
        if per_cluster_enabled
        else 0.0
    )
    net_layer = max(0.0, ideal_save - coupling)
    net_tot = layers * net_layer
    non_lockstep = max(0.0, baseline_total_us - layers * total_lockstep_us)
    residual_lock = (
        max(0.0, total_lockstep_us - clamped_inter) * m_sc + coupling
        if per_cluster_enabled
        else total_lockstep_us * m_sc
    )
    total_u = non_lockstep * d_sc + layers * (residual_lock + prologue_drain_us * s_sc)
    return PerClusterPrefixCeilingCost(
        naive_half, ideal_save, coupling, net_layer, net_tot, total_u
    )
