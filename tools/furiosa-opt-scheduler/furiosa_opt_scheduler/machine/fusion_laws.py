"""Band-outer staging, shared-KV 2-phase TRF, strip widening, sink fusion, and VE/CF laws."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

BAND_XPE_BCAST_US: Final[float] = 291.8125
SLAB_OUTER_STALL_US: Final[float] = 504.60625
HBM_STAGE_MCAST_US: Final[float] = 30.0
SHARED_KV_DMA_2PHASE_US: Final[float] = 151.7
SHARED_KV_MAIN_2PHASE_US: Final[float] = 145.6
SHARED_KV_SUB_2PHASE_US: Final[float] = 6.1
SHARED_KV_OVERLAP_2PHASE_US: Final[float] = 54.65
SHARED_KV_TILE_COPY_US: Final[float] = 115.0
PER_ROW_KV_DMA_US: Final[float] = 612.3
PER_ROW_KV_MAIN_US: Final[float] = 281.7
PER_ROW_KV_SUB_US: Final[float] = 232.2
PER_ROW_KV_AUX_US: Final[float] = 20.2
ROTARY_VRF_LIMIT_BYTES: Final[int] = 8_192
ROTARY_VRF_CACHE_BYTES: Final[int] = 2_048
RAW_STRIP_SYNC_US: Final[float] = 1.36
RAW_STRIP_TABLE_DMA_US: Final[float] = 1.80
EXPOSED_STRIP_SYNC_US: Final[float] = 0.70
EXPOSED_STRIP_DMA_US: Final[float] = 0.80
TRAILING_CLEAR_PER_SPAN_US: Final[float] = 32.0
TRAILING_CLEAR_SINGLE_DMA_US: Final[float] = 4.0
BOUNDARY_COPY_LEGACY_US: Final[float] = 124.0
BOUNDARY_COPY_INWARD_US: Final[float] = 110.16
SOURCE_ORDER_STORE_SYNC_US: Final[float] = 0.3119
SOURCE_ORDER_SUB_SERIAL_US: Final[float] = 0.1510
STANDALONE_PACK_V_US: Final[float] = 232.7
INTER_TASK_GAP_US: Final[float] = 8.0
ISOLATED_BOUNDARY_TASK_US: Final[float] = 43.0
VE_1CMD_MAIN_US: Final[float] = 0.967915
VE_2CMD_MAIN_US: Final[float] = 1.21
VE_SUB_STOVRF_US: Final[float] = 0.42
CF_JOIN_BARRIER_US: Final[float] = 404.5
CROSS_OP_SLAB_SPILL_US: Final[float] = 386.5
CROSS_OP_REF_SLAB_KIB: Final[float] = 196.0

WindowedKvMode = Literal["per_row_gather", "shared_kv_2phase_trf", "shared_kv_direct_views"]


class BandOuterSharedKvCost(NamedTuple):
    logical_broadcasts: int
    cluster_spans: int
    broadcast_us: float
    slab_outer_penalty_us: float
    per_window_dma_us: float
    per_window_main_us: float
    per_window_sub_us: float
    per_window_wall_us: float
    windows_total_us: float
    total_us: float


class RotaryStripCost(NamedTuple):
    vrf_bytes: int
    vrf_fits: bool
    raw_strip_overhead_us: float
    exposed_strip_us: float
    source_order_penalty_us: float
    total_us: float


class SinkFusionTaskCost(NamedTuple):
    exposed_tdma_us: float
    tu_idle_us: float
    standalone_pack_us: float
    inter_task_gap_us: float
    isolated_boundary_us: float
    single_task_safe: bool
    total_us: float


class VeFusionBarrierCost(NamedTuple):
    per_block_ve_us: float
    exposed_sub_us: float
    ve_total_us: float
    cf_barrier_us: float
    cross_op_spill_us: float
    cross_op_sram_safe: bool
    total_us: float


def rotary_strip_vrf_bytes(
    depth_rows: int, head_dim: int, *, vrf_cache_bytes: int = ROTARY_VRF_CACHE_BYTES
) -> int:
    """Total VRF bytes for rotary tile (low + high FP32 tables + internal VRF cache)."""
    require_nonneg(depth_rows - 1, head_dim - 1, vrf_cache_bytes)
    return 2 * depth_rows * head_dim * 4 + vrf_cache_bytes


def band_outer_and_shared_kv_window_us(
    m: Machine,
    *,
    projections: int = 0,
    bands: int = 4,
    passes: int = 3,
    slab_outer: bool = False,
    stage_via_hbm: bool = False,
    bcast_scale: float = 1.0,
    kv_mode: WindowedKvMode = "shared_kv_2phase_trf",
    prefix_windows: int = 0,
    window_scale: float = 1.0,
    base_us: float = 0.0,
) -> BandOuterSharedKvCost:
    """Price band-outer Replicated projections and 2-phase TRF windowed shared-KV sweeps."""
    require_nonneg(projections, bands - 1, passes - 1, bcast_scale, prefix_windows, window_scale)
    require_nonneg(base_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    base_bcasts = projections * bands
    logical_bcasts = base_bcasts * (passes if slab_outer else 1)
    per_bcast = HBM_STAGE_MCAST_US if stage_via_hbm else BAND_XPE_BCAST_US
    bcast_u = base_bcasts * per_bcast * bcast_scale * d_sc
    slab_pen = (
        base_bcasts * (passes - 1) * SLAB_OUTER_STALL_US * bcast_scale * d_sc
        if (slab_outer and passes > 1)
        else 0.0
    )
    match kv_mode:
        case "per_row_gather":
            w_dma = PER_ROW_KV_DMA_US * window_scale * d_sc
            w_main = PER_ROW_KV_MAIN_US * window_scale * m_sc
            w_sub = PER_ROW_KV_SUB_US * window_scale * m_sc
            w_wall = w_dma + w_main + PER_ROW_KV_AUX_US * window_scale * s_sc
        case "shared_kv_2phase_trf":
            w_dma = SHARED_KV_DMA_2PHASE_US * window_scale * d_sc
            w_main = SHARED_KV_MAIN_2PHASE_US * window_scale * m_sc
            w_sub = SHARED_KV_SUB_2PHASE_US * window_scale * m_sc
            w_wall = w_dma + w_main - SHARED_KV_OVERLAP_2PHASE_US * window_scale * m_sc
        case "shared_kv_direct_views":
            w_dma = (SHARED_KV_DMA_2PHASE_US - SHARED_KV_TILE_COPY_US) * window_scale * d_sc
            w_main = SHARED_KV_MAIN_2PHASE_US * window_scale * m_sc
            w_sub = SHARED_KV_SUB_2PHASE_US * window_scale * m_sc
            w_wall = w_dma + w_main - SHARED_KV_OVERLAP_2PHASE_US * window_scale * m_sc
        case unreachable:
            assert_never(unreachable)
    win_tot = prefix_windows * w_wall
    tot_u = base_us * d_sc + bcast_u + slab_pen + win_tot
    return BandOuterSharedKvCost(
        logical_bcasts,
        2 * logical_bcasts,
        bcast_u,
        slab_pen,
        w_dma,
        w_main,
        w_sub,
        w_wall,
        win_tot,
        tot_u,
    )


def rotary_strip_widening_us(
    m: Machine,
    direct_strips: int,
    *,
    depth_rows: int = 4,
    head_dim: int = 128,
    vrf_cache_bytes: int = ROTARY_VRF_CACHE_BYTES,
    zero_all_spans: bool = True,
    inward_short_copy: bool = True,
    store_between_rotates: bool = False,
    operand_before_norm: bool = False,
    base_compute_us: float = 0.0,
) -> RotaryStripCost:
    """Price monotonic strip widening, rotary VRF ceiling, and source-order sync serialization."""
    require_nonneg(direct_strips - 1, depth_rows - 1, head_dim - 1, vrf_cache_bytes)
    require_nonneg(base_compute_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    vrf_b = rotary_strip_vrf_bytes(depth_rows, head_dim, vrf_cache_bytes=vrf_cache_bytes)
    raw_ov = direct_strips * (RAW_STRIP_SYNC_US * s_sc + RAW_STRIP_TABLE_DMA_US * d_sc)
    exp_strip = direct_strips * (EXPOSED_STRIP_SYNC_US * s_sc + EXPOSED_STRIP_DMA_US * d_sc)
    clear_u = (
        TRAILING_CLEAR_SINGLE_DMA_US if zero_all_spans else TRAILING_CLEAR_PER_SPAN_US
    ) * d_sc
    copy_u = (BOUNDARY_COPY_INWARD_US if inward_short_copy else BOUNDARY_COPY_LEGACY_US) * d_sc
    src_pen = direct_strips * (
        (SOURCE_ORDER_STORE_SYNC_US * s_sc if store_between_rotates else 0.0)
        + (SOURCE_ORDER_SUB_SERIAL_US * m_sc if operand_before_norm else 0.0)
    )
    tot_u = base_compute_us * d_sc + exp_strip + clear_u + copy_u + src_pen
    return RotaryStripCost(
        vrf_b, vrf_b <= ROTARY_VRF_LIMIT_BYTES, raw_ov, exp_strip, src_pen, tot_u
    )


def sink_fusion_and_task_split_us(
    m: Machine,
    *,
    blocks: int = 148,
    contraction_us: float = 57.64,
    total_tdma_us: float = 8.0,
    fused_packed_sink: bool = True,
    standalone_pack_us: float = STANDALONE_PACK_V_US,
    task_count: int = 1,
    dead_branch_retained: bool = False,
    isolated_boundary_task: bool = False,
    base_block_us: float = 0.0,
) -> SinkFusionTaskCost:
    """Price branchless TDMA store fusion under TU contraction and multi-task code splits."""
    require_nonneg(blocks - 1, contraction_us, total_tdma_us, standalone_pack_us, task_count - 1)
    require_nonneg(base_block_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    exp_tdma = blocks * max(0.0, total_tdma_us * d_sc - contraction_us * m_sc)
    pack_u = 0.0 if fused_packed_sink else standalone_pack_us * d_sc
    gap_u = (task_count - 1) * INTER_TASK_GAP_US * s_sc
    bnd_u = ISOLATED_BOUNDARY_TASK_US * d_sc if isolated_boundary_task else 0.0
    safe_task = task_count == 1 and not dead_branch_retained
    tot_u = base_block_us * m_sc + exp_tdma + pack_u + gap_u + bnd_u
    return SinkFusionTaskCost(exp_tdma, exp_tdma, pack_u, gap_u, bnd_u, safe_task, tot_u)


def ve_stovrf_and_cf_barrier_us(
    m: Machine,
    blocks: int,
    *,
    use_sub_stovrf: bool = True,
    runtime_if_after_block0: bool = False,
    cross_op_mutable_slab: bool = False,
    slab_kib: float = CROSS_OP_REF_SLAB_KIB,
    base_mlp_us: float = 0.0,
) -> VeFusionBarrierCost:
    """Price Sub-engine VRF staging + 1-cmd VE fusion, runtime if barriers, and cross-op spills."""
    require_nonneg(blocks - 1, slab_kib, base_mlp_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    main_ve = (VE_1CMD_MAIN_US if use_sub_stovrf else VE_2CMD_MAIN_US) * m_sc
    sub_u = VE_SUB_STOVRF_US * m_sc if use_sub_stovrf else 0.0
    exp_sub = max(0.0, sub_u - main_ve)
    per_blk = main_ve + exp_sub
    ve_tot = blocks * per_blk
    cf_u = CF_JOIN_BARRIER_US * s_sc if runtime_if_after_block0 else 0.0
    spill_u = (
        CROSS_OP_SLAB_SPILL_US * (slab_kib / CROSS_OP_REF_SLAB_KIB) * d_sc
        if cross_op_mutable_slab
        else 0.0
    )
    tot_u = base_mlp_us * m_sc + ve_tot + cf_u + spill_u
    return VeFusionBarrierCost(
        per_blk, exp_sub, ve_tot, cf_u, spill_u, not cross_op_mutable_slab, tot_u
    )
