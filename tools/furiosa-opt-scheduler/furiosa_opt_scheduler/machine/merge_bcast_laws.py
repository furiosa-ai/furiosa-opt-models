"""Layer-1 packed-down layout, DM slice-merge cliff, TDMA replica floor, and SuperGroup laws."""

from __future__ import annotations

import math
from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

PACKED_DOWN_BURST_CL_GBPS: Final[float] = 8_388_608.0 / (13.83 * 1_000.0)
UNPACKED_DOWN_STRIDE_CL_GBPS: Final[float] = 8_388_608.0 / (26.71 * 1_000.0)
DM_MERGE_2TO1_US_PER_256KB: Final[float] = 3.43
DM_MERGE_4TO1_US_PER_256KB: Final[float] = 9.00
READ_PARTS32_SETUP_FIXED_US: Final[float] = 13.79
READ_PARTS64_SETUP_US: Final[float] = 14.07
READ_PARTS32_BLK_BODY_US: Final[float] = 11.0475
READ_PARTS64_BLK_BODY_US: Final[float] = 14.72

TDMA_BCAST_REPLICA_LARGE_US: Final[float] = 0.382
TDMA_BCAST_REPLICA_SMALL_US: Final[float] = 0.300
INDEX_SELECT_TU_REF_US: Final[float] = 37.62
INDEX_SELECT_WAVE_FIXED_US: Final[float] = 10.55
INDEX_SELECT_SLICE_SYNC_US: Final[float] = 0.145

PAIR_GROUP_16E_US: Final[float] = 29.50
SUPERGROUP_16PG_FIXED_US: Final[float] = 111.00
FALLBACK_FIXED_US: Final[float] = 148.0
FALLBACK_PER_EXPERT_US: Final[float] = 7.50
FALLBACK_PER_LIVE_ROW_US: Final[float] = 8.50

RECURRENCE_PACKED_FIXED_US: Final[float] = 708.12
RECURRENCE_PACKED_PER_ROW_US: Final[float] = 2.621015625
SPARSE_ATTN_PACKED_FIXED_US: Final[float] = 923.34
SPARSE_ATTN_PACKED_PER_ROW_US: Final[float] = 6.80578125
UNIFORM_DELTA_R256_US: Final[float] = -91.09
UNIFORM_DELTA_R512_US: Final[float] = 27.98
ROLLED_BOUNDARY_OVERLAP_R256_US: Final[float] = 172.2118
ROLLED_BOUNDARY_OVERLAP_R512_US: Final[float] = 156.3100

DECODE_SPARSE_FIXED_US: Final[float] = 31_530.0
DECODE_SPARSE_PER_ROW_US: Final[float] = 109.18
DECODE_SG_FIXED_US: Final[float] = 48_011.0
DECODE_SG_INTRA_CHUNK_PER_ROW_US: Final[float] = 10.93
DECODE_SG_PER_64ROW_CHUNK_US: Final[float] = 4_200.8

HybridBlockKind = Literal["linear_recurrence", "sparse_block_attn", "rolled_hybrid_step"]


class PackedMergeCost(NamedTuple):
    down_load_us: float
    dm_merge_us: float
    setup_us: float
    prefer_parts32_packed: bool
    total_us: float


class TdmaReplicaBcastCost(NamedTuple):
    bw_us: float
    replica_floor_us: float
    replica_bound: bool
    bcast_us: float


class IndexSelectTradeoffCost(NamedTuple):
    q_bcast_us: float
    w_bcast_us: float
    tu_us: float
    wave_us: float
    prefer_low_replica: bool
    total_us: float


class SuperGroupHybridCost(NamedTuple):
    uses_supergroup: bool
    padding_safe: bool
    pair_group_us: float
    moe_layer_us: float
    layer_us: float
    fallback_penalty_us: float
    total_us: float


def packed_down_and_slice_merge_us(
    m: Machine,
    *,
    dst_dm_bytes_per_cluster: int = 8_388_608,
    packed_down: bool = True,
    src_parts: int = 32,
    dst_parts: int = 16,
    merge_bytes_per_cluster: int = 262_144,
    inner_bytes: int = 256,
    rows: int = 256,
    read_parts: int = 32,
    base_us: float = 0.0,
) -> PackedMergeCost:
    """Price packed vs strided down-weight load and 2:1 vs 4:1 DM->DM slice-merge cliffs."""
    require_nonneg(
        dst_dm_bytes_per_cluster, src_parts - 1, dst_parts - 1, merge_bytes_per_cluster, base_us
    )
    require_nonneg(inner_bytes - 1, rows - 1, read_parts - 1)
    d_sc = 1.005 / m.gather_tbps
    down_gbps = PACKED_DOWN_BURST_CL_GBPS if packed_down else UNPACKED_DOWN_STRIDE_CL_GBPS
    down_u = (dst_dm_bytes_per_cluster / (down_gbps * 1_000.0)) * d_sc
    ratio, m_scale = max(1, src_parts // dst_parts), merge_bytes_per_cluster / 262_144.0
    if ratio >= 4 or inner_bytes < 256:
        merge_u = m_scale * DM_MERGE_4TO1_US_PER_256KB * max(1.0, ratio / 4.0) * d_sc
    elif ratio >= 2:
        merge_u = m_scale * DM_MERGE_2TO1_US_PER_256KB * (ratio / 2.0) * d_sc
    else:
        merge_u = 0.0
    blocks = max(1, math.ceil(rows / 64))
    if read_parts >= 64:
        setup_u = READ_PARTS64_SETUP_US * d_sc
        blk_u = (m_scale * DM_MERGE_4TO1_US_PER_256KB + READ_PARTS64_BLK_BODY_US) * d_sc
    else:
        setup_u = down_u + READ_PARTS32_SETUP_FIXED_US * d_sc
        blk_u = (m_scale * DM_MERGE_2TO1_US_PER_256KB + READ_PARTS32_BLK_BODY_US) * d_sc
    tot_u = base_us * d_sc + setup_u + blocks * blk_u
    return PackedMergeCost(down_u, merge_u, setup_u, read_parts <= 32 and packed_down, tot_u)


def tdma_slice_bcast_replica_us(
    m: Machine,
    *,
    src_hbm_bytes: int,
    dst_dm_bytes_per_cluster: int,
    broadcast_replicas: int,
    burst_bytes: int = 32_768,
) -> TdmaReplicaBcastCost:
    """Price HBM->DM slice-broadcast command floor max(dst_bytes / bw, replicas * per_rep_us)."""
    require_nonneg(src_hbm_bytes, dst_dm_bytes_per_cluster, broadcast_replicas - 1, burst_bytes - 1)
    d_sc = 1.005 / m.gather_tbps
    bw_gbps = PACKED_DOWN_BURST_CL_GBPS if burst_bytes >= 256 else UNPACKED_DOWN_STRIDE_CL_GBPS
    bw_u = (dst_dm_bytes_per_cluster / (bw_gbps * 1_000.0)) * d_sc
    per_rep = (
        TDMA_BCAST_REPLICA_LARGE_US if broadcast_replicas >= 16 else TDMA_BCAST_REPLICA_SMALL_US
    )
    rep_u = broadcast_replicas * per_rep * d_sc
    return TdmaReplicaBcastCost(bw_u, rep_u, rep_u >= bw_u, max(bw_u, rep_u))


def index_select_slice_tradeoff_us(
    m: Machine,
    *,
    active_slices: int = 8,
    tokens_per_slice: int = 512,
    rows_per_cluster: int = 32,
    heads: int = 4,
    head_dim: int = 128,
    q_src_bytes: int = 32_768,
    w_src_bytes: int = 1_024,
    waves: int = 1,
) -> IndexSelectTradeoffCost:
    """Price zero-replication 8-slice TU vs 64-slice TDMA broadcast replica-floor tradeoff."""
    require_nonneg(active_slices - 1, tokens_per_slice - 1, rows_per_cluster - 1, heads - 1)
    require_nonneg(head_dim - 1, q_src_bytes, w_src_bytes, waves - 1)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    q_bc = tdma_slice_bcast_replica_us(
        m,
        src_hbm_bytes=q_src_bytes,
        dst_dm_bytes_per_cluster=q_src_bytes * active_slices,
        broadcast_replicas=active_slices,
    ).bcast_us
    w_bc = tdma_slice_bcast_replica_us(
        m,
        src_hbm_bytes=w_src_bytes,
        dst_dm_bytes_per_cluster=w_src_bytes * active_slices,
        broadcast_replicas=active_slices,
    ).bcast_us
    tu_sc = (tokens_per_slice / 512.0) * (rows_per_cluster / 32.0) * (heads / 4.0)
    tu_u = INDEX_SELECT_TU_REF_US * tu_sc * (head_dim / 128.0) * m_sc
    wave_u = q_bc + w_bc + tu_u + INDEX_SELECT_WAVE_FIXED_US * d_sc
    wave_u += active_slices * INDEX_SELECT_SLICE_SYNC_US * s_sc
    return IndexSelectTradeoffCost(q_bc, w_bc, tu_u, wave_u, active_slices <= 8, waves * wave_u)


def cluster_parallel_supergroup_and_hybrid_step_us(
    m: Machine,
    *,
    block_kind: HybridBlockKind = "rolled_hybrid_step",
    rows: int = 256,
    live_rows: int | None = None,
    min_waves: int = 1,
    max_waves: int = 1,
    active_experts: int = 256,
    pair_groups: int = 16,
    monotone_supergroup_guard: bool = True,
    padding_keys_masked: bool = True,
    balanced_routing: bool = True,
    recurrence_layers: int = 30,
    sparse_attn_layers: int = 10,
    rolled_step: bool = True,
) -> SuperGroupHybridCost:
    """Price cluster-parallel SuperGroup, live-row masking guard, and recurrence < sparse order."""
    lr = rows if live_rows is None else live_rows
    require_nonneg(rows - 1, lr - 1, min_waves, max_waves, active_experts, pair_groups - 1)
    require_nonneg(recurrence_layers, sparse_attn_layers)
    d_sc = 1.005 / m.gather_tbps
    pg_u = PAIR_GROUP_16E_US * d_sc
    strict_sg = min_waves >= 1 and max_waves == min_waves
    uses_sg = (
        (max_waves == 1 and (min_waves >= 1 or active_experts >= pair_groups)) or strict_sg
        if monotone_supergroup_guard
        else strict_sg
    )
    pad_safe = (lr >= rows) or padding_keys_masked
    moe_l = (pair_groups * PAIR_GROUP_16E_US + SUPERGROUP_16PG_FIXED_US) * d_sc
    unif_d = (UNIFORM_DELTA_R256_US if rows <= 256 else UNIFORM_DELTA_R512_US) * d_sc
    rec_l = (RECURRENCE_PACKED_FIXED_US + RECURRENCE_PACKED_PER_ROW_US * rows) * d_sc
    qsa_l = (SPARSE_ATTN_PACKED_FIXED_US + SPARSE_ATTN_PACKED_PER_ROW_US * rows) * d_sc
    if not balanced_routing:
        rec_l, qsa_l = rec_l + unif_d, qsa_l + unif_d
    total_layers, fb_pen = recurrence_layers + sparse_attn_layers, 0.0
    if not uses_sg and lr >= 16:
        fb_raw = FALLBACK_FIXED_US + FALLBACK_PER_EXPERT_US * active_experts
        fb_l = (fb_raw + FALLBACK_PER_LIVE_ROW_US * lr) * d_sc
        fb_pen = total_layers * max(0.0, fb_l - moe_l)
    match block_kind:
        case "linear_recurrence":
            return SuperGroupHybridCost(uses_sg, pad_safe, pg_u, moe_l, rec_l, 0.0, rec_l)
        case "sparse_block_attn":
            return SuperGroupHybridCost(uses_sg, pad_safe, pg_u, moe_l, qsa_l, 0.0, qsa_l)
        case "rolled_hybrid_step":
            if lr < rows:
                if lr < 16:
                    step_u = (DECODE_SPARSE_FIXED_US + DECODE_SPARSE_PER_ROW_US * lr) * d_sc
                else:
                    chunks = max(1, math.ceil(lr / 64))
                    step_u = (
                        DECODE_SG_FIXED_US
                        + DECODE_SG_INTRA_CHUNK_PER_ROW_US * min(lr, 64)
                        + DECODE_SG_PER_64ROW_CHUNK_US * (chunks - 1)
                    ) * d_sc
                step_u += fb_pen
            else:
                ov_b = (
                    ROLLED_BOUNDARY_OVERLAP_R256_US
                    if rows <= 256
                    else ROLLED_BOUNDARY_OVERLAP_R512_US
                ) * d_sc
                ov = max(0, total_layers - 1) * ov_b if rolled_step else 0.0
                step_u = recurrence_layers * rec_l + sparse_attn_layers * qsa_l - ov + fb_pen
            return SuperGroupHybridCost(uses_sg, pad_safe, pg_u, moe_l, rec_l, fb_pen, step_u)
        case unreachable:
            assert_never(unreachable)
