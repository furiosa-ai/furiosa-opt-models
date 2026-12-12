"""Layer-1 broadcast SRAM-write, unaligned HBM RMW store, contention, and DP-pair laws."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

BCAST_WIDE_32MIB_CL_GBPS: Final[float] = 543.9201
BCAST_WIDE_8MIB_CL_GBPS: Final[float] = 607.8701
BCAST_STRIDE_128B_CL_GBPS: Final[float] = 314.0624
BCAST_SMALL_UNIQUE_CL_GBPS: Final[float] = 355.2989
BCAST_HIGH_FANOUT_CL_GBPS: Final[float] = 194.2167
GATHER_BCAST_UNROLLED_CL_GBPS: Final[float] = 325.9611
STOS_1_TO_N_READ_PORT_CL_GBPS: Final[float] = 105.9703
REJECT_TR_BCAST_BYTES: Final[int] = 2_097_152

HBM_WRITE_UNIT_BYTES: Final[int] = 256
RMW_REF_RUN_BYTES: Final[int] = 320
RMW_320B_GBPS: Final[float] = 35.9841
ALIGNED_SMALL_BURST_GBPS: Final[float] = 422.8129
ALIGNED_LARGE_BURST_GBPS: Final[float] = 300.6239
GATED_WRITE_B1_US: Final[float] = 8.80
SINKHORN20_WRITE_B1_US: Final[float] = 51.10
GATED_WRITE_B128_NONSTORE_US: Final[float] = 22.05
FP8_TABLE_LOOKUP_DMA_GBPS: Final[float] = 613.6330
BF16_WEIGHT_DMA_GBPS: Final[float] = 655.3600

BURST_SYNC_UNCONTENDED_US: Final[float] = 2.0
STOVRF_GATHER_CONTENTION_FRAC: Final[float] = 0.43
DP_PAIR_WEIGHT_BW_GBPS: Final[float] = 892.3077
ENVELOPE_EXTRA_CHUNK_US_PER_LAYER: Final[float] = 31.65
MEMSET_RAW_PER_WAVE_US: Final[float] = 33.4
MEMSET_EXPOSED_PER_WAVE_US: Final[float] = 6.5

RECURRENCE_LAYER_FIXED_US: Final[float] = 850.20
RECURRENCE_LAYER_PER_ROW_US: Final[float] = 3.0988
SPARSE_ATTN_LAYER_FIXED_US: Final[float] = 1_032.50
SPARSE_ATTN_LAYER_PER_ROW_US: Final[float] = 7.9079

BroadcastMode = Literal["hbm_broadcast", "gather_broadcast", "stos_1_to_n"]
ResidualWriteMode = Literal["none", "gated_b1", "sinkhorn20_b1", "gated_b128"]
WeightShardMode = Literal["dp_pair", "row_tile"]
HybridLayerKind = Literal["none", "linear_recurrence", "sparse_block_attn"]


class BroadcastSramCost(NamedTuple):
    dst_bytes_per_chip: int
    effective_gbps_per_cluster: float
    reject_weight_in_trf: bool
    broadcast_us: float


class StoreRmwAndResidualCost(NamedTuple):
    aligned_256b: bool
    store_us: float
    residual_write_us: float
    weight_dma_us: float
    padding_safe: bool
    total_us: float


class ContentionAndSyncCost(NamedTuple):
    cluster_sync_us: float
    cluster_sync_stall_us: float
    stovrf_stretch_us: float
    stovrf_total_us: float
    per_window_us: float
    total_us: float


class DpPairHybridCost(NamedTuple):
    dp_pair_eligible: bool
    effective_weight_bytes: int
    weight_dma_us: float
    exposed_memset_us: float
    layer_us: float
    total_us: float


def hbm_broadcast_sram_write_us(
    m: Machine,
    dst_dm_bytes_per_cluster: int,
    *,
    mode: BroadcastMode = "hbm_broadcast",
    unique_hbm_bytes: int = 1_048_576,
    inner_row_bytes: int = 512,
    fanout_slices: int = 32,
    clusters: int = 2,
) -> BroadcastSramCost:
    """Price HBM->DM broadcast by destination DM bytes/cluster, stride, gather, and 1->N StoS."""
    require_nonneg(
        dst_dm_bytes_per_cluster,
        unique_hbm_bytes - 1,
        inner_row_bytes - 1,
        fanout_slices - 1,
        clusters - 1,
    )
    d_sc = 1.005 / m.gather_tbps
    match mode:
        case "hbm_broadcast":
            if fanout_slices >= 256:
                bw_cl = BCAST_HIGH_FANOUT_CL_GBPS
            elif unique_hbm_bytes <= 262_144:
                bw_cl = BCAST_SMALL_UNIQUE_CL_GBPS
            elif inner_row_bytes < 512:
                bw_cl = BCAST_STRIDE_128B_CL_GBPS
            elif dst_dm_bytes_per_cluster >= 16_777_216:
                bw_cl = BCAST_WIDE_32MIB_CL_GBPS
            else:
                bw_cl = BCAST_WIDE_8MIB_CL_GBPS
        case "gather_broadcast":
            bw_cl = GATHER_BCAST_UNROLLED_CL_GBPS
        case "stos_1_to_n":
            bw_cl = STOS_1_TO_N_READ_PORT_CL_GBPS
        case unreachable:
            assert_never(unreachable)
    dst_chip = dst_dm_bytes_per_cluster * clusters
    bcast_us = (dst_dm_bytes_per_cluster / (bw_cl * 1_000.0)) * d_sc
    reject = fanout_slices >= 256 and dst_chip > REJECT_TR_BCAST_BYTES
    return BroadcastSramCost(dst_chip, bw_cl / d_sc, reject, bcast_us)


def unaligned_hbm_store_rmw_us(
    m: Machine,
    store_bytes: int,
    slice_run_bytes: int,
    *,
    residual_mode: ResidualWriteMode = "none",
    use_fp8_weight_lookup: bool = True,
    weight_bytes: int = 0,
    live_rows: int = 128,
    envelope_rows: int = 128,
    stateful_full_scan: bool = False,
    sibling_neg_inf: bool = False,
    tail_bitwise_zeroed: bool = True,
    base_us: float = 0.0,
) -> StoreRmwAndResidualCost:
    """Price sub-256B HBM store RMW thrashing, residual write, FP8 lookup, and padding safety."""
    require_nonneg(store_bytes, slice_run_bytes - 1, weight_bytes, live_rows, envelope_rows - 1)
    require_nonneg(base_us)
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    aligned = slice_run_bytes % HBM_WRITE_UNIT_BYTES == 0
    if store_bytes == 0:
        store_u = 0.0
    elif not aligned:
        rmw_bw = RMW_320B_GBPS * (min(slice_run_bytes, RMW_REF_RUN_BYTES) / RMW_REF_RUN_BYTES)
        store_u = (store_bytes / (rmw_bw * 1_000.0)) * d_sc
    else:
        burst_bw = ALIGNED_SMALL_BURST_GBPS if store_bytes <= 262_144 else ALIGNED_LARGE_BURST_GBPS
        store_u = (store_bytes / (burst_bw * 1_000.0)) * d_sc
    match residual_mode:
        case "none":
            res_u = 0.0
        case "gated_b1":
            res_u = GATED_WRITE_B1_US * m_sc
        case "sinkhorn20_b1":
            res_u = SINKHORN20_WRITE_B1_US * m_sc
        case "gated_b128":
            res_u = GATED_WRITE_B128_NONSTORE_US * m_sc + store_u
        case unreachable:
            assert_never(unreachable)
    wt_u = (
        (weight_bytes / (FP8_TABLE_LOOKUP_DMA_GBPS * 1_000.0)) * d_sc
        if use_fp8_weight_lookup
        else ((2 * weight_bytes) / (BF16_WEIGHT_DMA_GBPS * 1_000.0)) * d_sc
    )
    pad_safe = not (
        live_rows < envelope_rows
        and stateful_full_scan
        and sibling_neg_inf
        and not tail_bitwise_zeroed
    )
    core_u = res_u if residual_mode != "none" else store_u
    return StoreRmwAndResidualCost(
        aligned, store_u, res_u, wt_u, pad_safe, base_us * d_sc + core_u + wt_u
    )


def burst_stos_and_gather_contention_us(
    m: Machine,
    *,
    remaining_dram_to_s_us: float = 0.0,
    store_needs_burst: bool = False,
    burst_overlaps_slab: bool = False,
    slab_count: int = 1,
    gather_dma_us: float = 0.0,
    uncontended_stovrf_us: float = 0.0,
    weighted_sum_us: float = 0.0,
    fold_us: float = 0.0,
    stovrf_overlaps_gather: bool = False,
    windows: int = 1,
    active_tiles: int = 1,
    base_us: float = 0.0,
) -> ContentionAndSyncCost:
    """Price BurstDm StoS-vs-DramToS ClusterSync stalls and Sub StoVrf-vs-Gather serialization."""
    require_nonneg(remaining_dram_to_s_us, slab_count, gather_dma_us, uncontended_stovrf_us)
    require_nonneg(weighted_sum_us, fold_us, windows, active_tiles, base_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    stall_u = remaining_dram_to_s_us * d_sc if (store_needs_burst and burst_overlaps_slab) else 0.0
    sync_u = BURST_SYNC_UNCONTENDED_US * s_sc + stall_u
    stretch_u = (
        STOVRF_GATHER_CONTENTION_FRAC * gather_dma_us * d_sc
        if (stovrf_overlaps_gather and gather_dma_us > 0.0)
        else 0.0
    )
    stovrf_tot = uncontended_stovrf_us * m_sc + stretch_u
    g_u, ws_u, f_u = gather_dma_us * d_sc, weighted_sum_us * m_sc, fold_us * m_sc
    per_win = (g_u + ws_u + f_u) if stovrf_overlaps_gather else max(g_u, ws_u + f_u)
    tot_u = base_us * d_sc + slab_count * stall_u + windows * active_tiles * per_win
    return ContentionAndSyncCost(sync_u, stall_u, stretch_u, stovrf_tot, per_win, tot_u)


def dp_pair_and_hybrid_layer_us(
    m: Machine,
    *,
    live_rows: int = 8,
    passes: int = 4,
    clusters: int = 2,
    weight_bytes_per_layer: int = 0,
    sharding: WeightShardMode = "dp_pair",
    layers: int = 1,
    extra_envelope_chunks: int = 0,
    layer_kind: HybridLayerKind = "none",
    rows: int = 256,
    memset_removed: bool = True,
    memset_waves: int = 0,
    base_us: float = 0.0,
) -> DpPairHybridCost:
    """Price 2-cluster DP-pair weight halving, sub-vs-DMA memset overlap, and hybrid layers."""
    require_nonneg(
        live_rows - 1,
        passes - 1,
        clusters - 1,
        weight_bytes_per_layer,
        layers - 1,
        extra_envelope_chunks,
    )
    require_nonneg(rows - 1, memset_waves, base_us)
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    eligible = live_rows <= 32 and clusters >= 2 and passes % 2 == 0
    match sharding:
        case "dp_pair":
            eff_wt = weight_bytes_per_layer // 2 if eligible else weight_bytes_per_layer
        case "row_tile":
            eff_wt = weight_bytes_per_layer
        case unreachable:
            assert_never(unreachable)
    wt_u = layers * (eff_wt / (DP_PAIR_WEIGHT_BW_GBPS * 1_000.0)) * d_sc
    env_u = layers * extra_envelope_chunks * ENVELOPE_EXTRA_CHUNK_US_PER_LAYER * m_sc
    mem_u = 0.0 if memset_removed else memset_waves * MEMSET_EXPOSED_PER_WAVE_US * m_sc
    match layer_kind:
        case "none":
            lay_u = 0.0
        case "linear_recurrence":
            lay_u = (RECURRENCE_LAYER_FIXED_US + RECURRENCE_LAYER_PER_ROW_US * rows) * d_sc
        case "sparse_block_attn":
            lay_u = (SPARSE_ATTN_LAYER_FIXED_US + SPARSE_ATTN_LAYER_PER_ROW_US * rows) * d_sc
        case unreachable:
            assert_never(unreachable)
    tot_u = base_us * d_sc + wt_u + env_u + mem_u + layers * lay_u
    return DpPairHybridCost(eligible, eff_wt, wt_u, mem_u, lay_u, tot_u)
