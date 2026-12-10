"""Pure RNGD compute, memory, link, and multi-chip collective physics laws."""

from __future__ import annotations

import math
from typing import NamedTuple

from .contention_laws import (
    check_trf_allocation as check_trf_allocation,
    in_dm_substep_fold_choice as in_dm_substep_fold_choice,
    select_loop_unrolls as select_loop_unrolls,
    small_broadcast_choice as small_broadcast_choice,
    strided_view_transfer_us as strided_view_transfer_us,
    switch_ring_contention_us as switch_ring_contention_us,
    trf_half_contention_us as trf_half_contention_us,
    weight_packing_choice as weight_packing_choice,
)
from .decode_laws import (
    ChunkPenalty as ChunkPenalty,
    ChunkTileCost as ChunkTileCost,
    DmCastPassCost as DmCastPassCost,
    DmSpillCost as DmSpillCost,
    PrefillWindowCost as PrefillWindowCost,
    chunk_tile_cost as chunk_tile_cost,
    dm_cast_pass_us as dm_cast_pass_us,
    dm_spill_cost as dm_spill_cost,
    prefill_window_cost as prefill_window_cost,
    stationary_chunk_penalties as stationary_chunk_penalties,
)
from .dma_laws import (
    SwitchFanout as SwitchFanout,
    binary_tail_pack_us as binary_tail_pack_us,
    broadcast as broadcast,
    burst as burst,
    gather as gather,
    hbm_leaf_chain as hbm_leaf_chain,
    hbm_leaf_linear as hbm_leaf_linear,
    inter_transpose as inter_transpose,
    pe_dm_write_floor_us as pe_dm_write_floor_us,
    store as store,
    strided_sram_to_dram_store as strided_sram_to_dram_store,
    transpose as transpose,
    unaligned_dram_to_sram_read as unaligned_dram_to_sram_read,
)
from .engine_laws import (
    EngineTransferCost as EngineTransferCost,
    GatherPlacementCost as GatherPlacementCost,
    SwitchVsTdmaChoice as SwitchVsTdmaChoice,
    TransferEngine as TransferEngine,
    TransferOp as TransferOp,
    WaveResidencyChoice as WaveResidencyChoice,
    chunk_dma_us as chunk_dma_us,
    dm_strided_transpose_us as dm_strided_transpose_us,
    gather_issuer_stall_us as gather_issuer_stall_us,
    is_switch_bound_transfer as is_switch_bound_transfer,
    single_wave_residency_choice as single_wave_residency_choice,
    slice_tdma_us as slice_tdma_us,
    switch_vs_tdma_choice as switch_vs_tdma_choice,
    te_f8_transpose_us as te_f8_transpose_us,
    transfer_engine_us as transfer_engine_us,
    ve_i32_intra_reduce_us as ve_i32_intra_reduce_us,
)
from .fifo_laws import (
    ChunkedSendLoop as ChunkedSendLoop,
    CollectiveEngine as CollectiveEngine,
    CollectiveEngineOverlap as CollectiveEngineOverlap,
    GatherFifoWindow as GatherFifoWindow,
    RuntimeIfDrain as RuntimeIfDrain,
    pcie_allreduce_algorithm_us as pcie_allreduce_algorithm_us,
    pcie_dram_to_dram_gather_us as pcie_dram_to_dram_gather_us,
    slab_prefetch_hol_stall_us as slab_prefetch_hol_stall_us,
)
from .gather_laws import (
    AttendDmaCost as AttendDmaCost,
    BlockTile as BlockTile,
    GatherCpHoldCost as GatherCpHoldCost,
    IndirectDmaFloor as IndirectDmaFloor,
    VruReplicationChoice as VruReplicationChoice,
    attend_dma_cost as attend_dma_cost,
    gather_cp_hold_asymmetry as gather_cp_hold_asymmetry,
    indirect_dma_floor_overhead as indirect_dma_floor_overhead,
    paged_kv_gather as paged_kv_gather,
    vru_innermost_replication_conservation as vru_innermost_replication_conservation,
)
from .group_laws import (
    dm_weight_scatter_tradeoff as dm_weight_scatter_tradeoff,
    early_gather_short_contraction_us as early_gather_short_contraction_us,
    outer_axis_prefix_fusion_us as outer_axis_prefix_fusion_us,
    to_spm_behind_inflight_gather_us as to_spm_behind_inflight_gather_us,
)
from .link_laws import (
    ShuffleChoice as ShuffleChoice,
    chip_reduce as chip_reduce,
    collective_topology_us as collective_topology_us,
    custom_broadcast as custom_broadcast,
    intra_node_shuffle_us as intra_node_shuffle_us,
    pcie_cross_pair as pcie_cross_pair,
    pcie_p2p as pcie_p2p,
    pcie_pair as pcie_pair,
    pdma_hbm_shuffle as pdma_hbm_shuffle,
    prefer_tdma_chip_shuffle as prefer_tdma_chip_shuffle,
    require_nonneg,
    sp_collective_us as sp_collective_us,
    sp_slab_bytes as sp_slab_bytes,
    sram_tdma_copy as sram_tdma_copy,
    tdma as tdma,
    tdma_chip_shuffle as tdma_chip_shuffle,
)
from .lowering_laws import (
    RolledLoop as RolledLoop,
    closure_branch_exit_3l as closure_branch_exit_3l,
    span_loop_fallback_choice as span_loop_fallback_choice,
    symbolic_loop_lowering as symbolic_loop_lowering,
    zero_trip_clock_artifact as zero_trip_clock_artifact,
)
from .overlap_laws import (
    dma_consumer_priority_us as dma_consumer_priority_us,
    early_gather_round_us as early_gather_round_us,
    interleaved_store_reduce_penalty_us as interleaved_store_reduce_penalty_us,
    main_sub_trf_overlap_us as main_sub_trf_overlap_us,
    multi_gather_order_us as multi_gather_order_us,
    sub_vrf_hoist_overlap_us as sub_vrf_hoist_overlap_us,
)
from .pipeline_laws import (
    ClusterSplitReport as ClusterSplitReport,
    ColdEntryFloor as ColdEntryFloor,
    GatherOverlapReport as GatherOverlapReport,
    SotrfHazardReport as SotrfHazardReport,
    SwitchBroadcastOverlap as SwitchBroadcastOverlap,
    VeStage as VeStage,
    VeStageFusionResult as VeStageFusionResult,
    check_ve_stage_fusion as check_ve_stage_fusion,
    cluster_split_prefix_penalty_us as cluster_split_prefix_penalty_us,
    gather_overlap_placement as gather_overlap_placement,
    short_kernel_cold_entry_floor_us as short_kernel_cold_entry_floor_us,
    sotrf_trf_hazard as sotrf_trf_hazard,
    sto_trf as sto_trf,
    sub_window_compatibility_stall_us as sub_window_compatibility_stall_us,
    switch_broadcast_overlap_us as switch_broadcast_overlap_us,
    ve_stage_rank as ve_stage_rank,
)
from .spec import Machine
from .step_laws import (
    BranchSeamSpillCost as BranchSeamSpillCost,
    CollectiveSplitCost as CollectiveSplitCost,
    MicrobatchBarrierCost as MicrobatchBarrierCost,
    RolledChunkPrefixCost as RolledChunkPrefixCost,
    TiledTdmaPipelineCost as TiledTdmaPipelineCost,
    branch_seam_spill_us as branch_seam_spill_us,
    collective_split_us as collective_split_us,
    microbatch_branch_barrier_cost as microbatch_branch_barrier_cost,
    rolled_chunk_prefix_cost as rolled_chunk_prefix_cost,
    rolled_loop_parity_penalty_us as rolled_loop_parity_penalty_us,
    tiled_tdma_pipeline_us as tiled_tdma_pipeline_us,
)
from .tile_laws import (
    AttentionMassChoice as AttentionMassChoice,
    AttentionMassMode as AttentionMassMode,
    DmSlabBoundary as DmSlabBoundary,
    LoopWarAlias as LoopWarAlias,
    RowTileFloor as RowTileFloor,
    ShadowSplitTile as ShadowSplitTile,
)
from .vpu_laws import (
    StoTrfArbitration as StoTrfArbitration,
    SubBroadcast01Fill as SubBroadcast01Fill,
    SubDmBandwidthGuard as SubDmBandwidthGuard,
    SubDmBandwidthGuardCost as SubDmBandwidthGuardCost,
    TailHeadAccounting as TailHeadAccounting,
    VpuNarrowReduce as VpuNarrowReduce,
)


class DecodeStepCost(NamedTuple):
    dma_us: float
    main_us: float


def mac(
    m: Machine,
    ops: int,
    *,
    fp8: bool = False,
    fp32: bool = False,
    tu_cmds: int = 1,
    inline_switch_us: float = 0.0,
    whole_trf_refill: bool = False,
) -> float:
    require_nonneg(ops, inline_switch_us, tu_cmds - 1)
    scale = 2.0 if fp8 else (0.5 if fp32 else 1.0)
    dpe = ops / (m.macs_per_pe_us * m.engines * scale)
    return tu_cmds * m.tu_start_us + dpe * (2.5 if whole_trf_refill else 1.0) + inline_switch_us


def ve(
    m: Machine,
    per_slice: int,
    *,
    sub: bool = False,
    sfu: bool = False,
    tu_cmds: int = 1,
    repl_factor: int = 1,
    uses_stash: bool = False,
) -> float:
    require_nonneg(per_slice, tu_cmds - 1, repl_factor - 1)
    rate = m.main_values_ns if (sfu or not sub) else m.sub_bytes_ns
    mult = (2.0 if uses_stash else 1.0) * (m.sub_switch_slowdown if sub else 1.0)
    return tu_cmds * m.tu_start_us + (per_slice * repl_factor * mult) / (1000.0 * rate)


def sfu(
    m: Machine, per_slice: int, *, sub: bool = False, tu_cmds: int = 1, repl_factor: int = 1
) -> float:
    return ve(m, per_slice, sub=sub, sfu=True, tu_cmds=tu_cmds, repl_factor=repl_factor)


def fp4_restore(m: Machine, elems: int, *, width: float = 8.0) -> float:
    if elems < 0 or width <= 0.0:
        raise ValueError("elems must be nonnegative and width positive")
    return 0.0 if elems == 0 else elems / (m.slices_per_chip * width * 1000.0) + 0.23


def wy_chunk_recurrence(
    m: Machine, seq_len: int, heads: int = 16, *, head_dim: int = 128, chunk_size: int = 32
) -> float:
    if seq_len < 0 or min(heads, head_dim, chunk_size) <= 0:
        raise ValueError("invalid chunk recurrence geometry")
    if seq_len == 0:
        return 0.0
    chunks, waves = math.ceil(seq_len / chunk_size), max(1, math.ceil(seq_len / 512))
    odd, cs = heads // (heads & -heads), m.slices_per_chip // m.clusters
    ce = (heads / m.clusters) * chunk_size * head_dim / cs
    ie = (heads / m.clusters) * chunk_size * chunk_size / cs
    fl = max(1, math.ceil((ce * 2.0) / m.flit_bytes))
    io_b = heads * (head_dim * head_dim * 4 + seq_len * head_dim * 4)
    dma = chunk_dma_us(m, io_b, chunks, waves=waves)
    pre = waves * (
        (15.0 + 16.0 * (odd - 1)) * m.tu_start_us + (15.0 + 10.0 * (odd - 1)) * m.sync_us
    )
    ops = heads * chunk_size * head_dim * (4 * chunk_size + 3 * head_dim)
    body = mac(m, ops, tu_cmds=8 + (odd - 1)) + ve(m, math.ceil(8.0 * ce + 4.0 * ie), tu_cmds=3)
    body += (2.2 + 0.9 * (odd - 1)) * m.sync_us + broadcast(m, fl, 4, 4)
    return dma + pre + chunks * (body + (ce * 2.0) / (1000.0 * m.sub_bytes_ns))


def gdn_decode_step(
    m: Machine,
    state_bytes: int,
    rows: int,
    *,
    heads: int = 12,
    head_dim: int = 128,
    waves: int = 4,
    fp32: bool = True,
) -> DecodeStepCost:
    if state_bytes < 0 or min(rows, heads, head_dim, waves) < 1:
        raise ValueError("invalid GDN decode geometry")
    dma = gather(m, state_bytes, rows * heads) + store(
        m, state_bytes, 256, active_slices=m.slices_per_chip
    )
    ops = rows * heads * head_dim * head_dim * 2
    per_sl = math.ceil((ops * (2 if fp32 else 1)) / m.slices_per_chip)
    return DecodeStepCost(dma, mac(m, ops, fp32=fp32, tu_cmds=waves) + ve(m, per_sl, tu_cmds=waves))
