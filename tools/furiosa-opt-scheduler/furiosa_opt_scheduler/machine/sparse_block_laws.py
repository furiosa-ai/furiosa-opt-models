"""Block-paged gather, PE/slice HBM occupancy, VAU-vs-TU, small-TRF attend, and shard-reduce."""

from __future__ import annotations

from typing import Final, NamedTuple

from .link_laws import require_nonneg
from .port_laws import BLOCK_POOL_MIN_BYTES, indirect_token_gather_cliff_us
from .spec import Machine

BLOCK_POOL_MULTI_GBPS: Final[float] = 961.3
BLOCK_POOL_256SL_GBPS: Final[float] = 821.6
INDIRECT_GATHER_CLUSTER_FIFO_GBPS: Final[float] = 333.0
OCC_1CL_4PE_GBPS: Final[float] = 652.4
OCC_2CL_4PE_GBPS: Final[float] = 761.3
OCC_2CL_8PE_32SL_GBPS: Final[float] = 962.6
OCC_2CL_8PE_64SL_GBPS: Final[float] = 1212.7
VAU_US_PER_FMA: Final[float] = 32.18 / 51_200.0
DM_A2A_US_PER_SMALL_CHUNK: Final[float] = 31.67 / 16_384.0
TU_CONTRACT_64SL_REDUCE_US: Final[float] = 1.47
SUBUNIT_HBM_STORE_US_PER_SLICE: Final[float] = 12.71 / 128.0
STAGED_1SL_STORE_US: Final[float] = 0.90
ROLLED_KV_TRF_STEP_US: Final[float] = 36.25
TRF_KV_REMOVED_PER_STEP_US: Final[float] = 13.36
SINGLE_STEP_SMALL_TRF_US: Final[float] = 32.23
PACKED_GQA_128R_TILE_US: Final[float] = 63.5
FUSED_SHARD_SAVE_C128_US: Final[float] = 5.595
FUSED_SHARD_SAVE_C512_US: Final[float] = 7.05
STRIDED_SHARD_PENALTY_C1024_US: Final[float] = 1.46
STRIDED_SHARD_MULTIPASS_US: Final[float] = 1.965


class BlockPagedGatherCost(NamedTuple):
    total_bytes: int
    effective_gbps: float
    gather_us: float
    fifo_saturated: bool
    uses_block_pool: bool
    total_us: float


class PeSliceOccupancyHbmCost(NamedTuple):
    active_clusters: int
    active_pes: int
    active_slices_per_pe: int
    effective_gbps: float
    latency_us: float
    full_chip_us: float
    slowdown_ratio: float


class VauVsTuCost(NamedTuple):
    vau_us: float
    dm_transpose_us: float
    tu_contract_us: float
    store_us: float
    prefer_tu: bool
    total_us: float


class TrfSmallOperandAttendCost(NamedTuple):
    step_compute_us: float
    steps_executed: int
    attend_compute_us: float
    packed_gqa_staging_us: float
    kv_gather_us: float
    total_us: float


class FusedShardReduceCost(NamedTuple):
    collective_delta_us: float
    boundary_saved_us: float
    prefer_fused_shard: bool
    total_us: float


def block_paged_gather_bw_us(
    m: Machine,
    block_bytes: int,
    blocks: int,
    *,
    blocks_per_slice: int = 1,
    active_slices: int = 512,
    concurrent_rows: int = 64,
    aux_compute_us: float = 0.0,
    base_layer_us: float = 0.0,
) -> BlockPagedGatherCost:
    """Price 3-tier HBM gather: per-token cliff, 32-KiB FIFO ceiling, and multi-block pool."""
    require_nonneg(
        block_bytes - 1, blocks, blocks_per_slice - 1, active_slices - 1, concurrent_rows - 1
    )
    require_nonneg(aux_compute_us, base_layer_us)
    tot_b, d_sc = block_bytes * blocks, 1.005 / m.gather_tbps
    if block_bytes < BLOCK_POOL_MIN_BYTES:
        ind = indirect_token_gather_cliff_us(
            m,
            block_bytes,
            blocks,
            concurrent_rows=concurrent_rows,
            aux_sparse_us=aux_compute_us,
            base_layer_us=base_layer_us,
        )
        return BlockPagedGatherCost(
            tot_b, ind.effective_gbps, ind.gather_us, True, False, ind.total_us
        )
    if blocks_per_slice >= 2:
        eff_gbps, fifo_sat = BLOCK_POOL_MULTI_GBPS / d_sc, False
    elif active_slices <= 256:
        eff_gbps, fifo_sat = BLOCK_POOL_256SL_GBPS / d_sc, False
    else:
        eff_gbps, fifo_sat = (m.clusters * INDIRECT_GATHER_CLUSTER_FIFO_GBPS) / d_sc, True
    g_u = (tot_b / (eff_gbps * 1000.0)) if tot_b > 0 else 0.0
    return BlockPagedGatherCost(
        tot_b, eff_gbps, g_u, fifo_sat, True, base_layer_us * d_sc + g_u + aux_compute_us * d_sc
    )


def pe_slice_occupancy_hbm_us(
    m: Machine,
    total_bytes: int,
    *,
    active_clusters: int = 2,
    active_pes_per_cluster: int = 4,
    active_slices_per_pe: int = 64,
) -> PeSliceOccupancyHbmCost:
    """Price 4-level HBM3 read bandwidth ladder across clusters, active PEs, and slices/PE."""
    pes_cl, sl_pe = m.engines // m.clusters, m.slices_per_chip // m.engines
    require_nonneg(
        total_bytes, active_clusters - 1, active_pes_per_cluster - 1, active_slices_per_pe - 1
    )
    if (
        active_clusters > m.clusters
        or active_pes_per_cluster > pes_cl
        or active_slices_per_pe > sl_pe
    ):
        raise ValueError("active clusters, PEs, or slices per PE exceed machine limits")
    bw_sc, act_pes = m.gather_tbps / 1.005, active_clusters * active_pes_per_cluster
    p_frac, s_frac = active_pes_per_cluster / pes_cl, active_slices_per_pe / sl_pe
    if active_clusters == 1:
        raw_gbps = OCC_1CL_4PE_GBPS * p_frac * s_frac
    elif active_pes_per_cluster < pes_cl:
        raw_gbps = OCC_2CL_4PE_GBPS * (2.0 * p_frac) * s_frac
    elif active_slices_per_pe <= 32:
        raw_gbps = OCC_2CL_8PE_32SL_GBPS * (active_slices_per_pe / 32.0)
    else:
        f = (active_slices_per_pe - 32.0) / max(1.0, sl_pe - 32.0)
        raw_gbps = OCC_2CL_8PE_32SL_GBPS + (OCC_2CL_8PE_64SL_GBPS - OCC_2CL_8PE_32SL_GBPS) * f
    eff_gbps, full_gbps = raw_gbps * bw_sc, OCC_2CL_8PE_64SL_GBPS * bw_sc
    lat_u = total_bytes / (eff_gbps * 1000.0) if total_bytes > 0 else 0.0
    full_u = total_bytes / (full_gbps * 1000.0) if total_bytes > 0 else 0.0
    ratio = (lat_u / full_u) if full_u > 0.0 else 1.0
    return PeSliceOccupancyHbmCost(
        active_clusters, act_pes, active_slices_per_pe, eff_gbps, lat_u, full_u, ratio
    )


def vau_vs_tu_contraction_us(
    m: Machine,
    *,
    use_tu_contract: bool = True,
    vau_fmas: int = 51_200,
    transpose_chunks: int = 16_384,
    sites: int = 1,
    store_slices: int = 0,
    store_bytes_per_slice: int = 8,
    staged_1slice_store: bool = True,
    base_layer_us: float = 0.0,
) -> VauVsTuCost:
    """Price VAU scalar FMA + all-to-all DM transpose vs TU contract_outer and staged 8-B store."""
    require_nonneg(
        vau_fmas,
        transpose_chunks,
        sites,
        store_slices,
        store_bytes_per_slice - 1,
        base_layer_us,
    )
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc, d_sc = 0.180 / m.sram_tdma_tbps, 1.005 / m.gather_tbps
    vau_u, xpose_u = (
        vau_fmas * VAU_US_PER_FMA * m_sc,
        transpose_chunks * DM_A2A_US_PER_SMALL_CHUNK * s_sc,
    )
    tu_u = TU_CONTRACT_64SL_REDUCE_US * m_sc
    comp_u = sites * (tu_u if use_tu_contract else (vau_u + xpose_u))
    st_u = (
        0.0
        if store_slices == 0
        else (
            STAGED_1SL_STORE_US
            if (staged_1slice_store or store_bytes_per_slice >= 256)
            else store_slices * SUBUNIT_HBM_STORE_US_PER_SLICE
        )
        * d_sc
    )
    return VauVsTuCost(
        vau_u, xpose_u, tu_u, st_u, tu_u < (vau_u + xpose_u), base_layer_us * m_sc + comp_u + st_u
    )


def trf_small_operand_attend_us(
    m: Machine,
    steps: int,
    *,
    small_operand_in_trf: bool = True,
    kv_gather_bytes: int = 0,
    kv_gather_blocks: int = 0,
    active_slices: int = 512,
    packed_gqa_tiles: int = 0,
    base_layer_us: float = 0.0,
) -> TrfSmallOperandAttendCost:
    """Price rolled attention step floor, TRF-small-operand placement, and packed GQA staging."""
    require_nonneg(
        steps, kv_gather_bytes, kv_gather_blocks, active_slices - 1, packed_gqa_tiles, base_layer_us
    )
    m_sc, d_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us, 1.005 / m.gather_tbps
    trf_step = (
        SINGLE_STEP_SMALL_TRF_US
        if steps <= 1
        else (ROLLED_KV_TRF_STEP_US - TRF_KV_REMOVED_PER_STEP_US)
    )
    step_u = (trf_step if small_operand_in_trf else ROLLED_KV_TRF_STEP_US) * m_sc
    att_u, gqa_u = steps * step_u, packed_gqa_tiles * PACKED_GQA_128R_TILE_US * d_sc
    kv_u = (
        block_paged_gather_bw_us(
            m, kv_gather_bytes // kv_gather_blocks, kv_gather_blocks, active_slices=active_slices
        ).gather_us
        if kv_gather_bytes > 0 and kv_gather_blocks > 0
        else 0.0
    )
    return TrfSmallOperandAttendCost(
        step_u, steps, att_u, gqa_u, kv_u, base_layer_us * d_sc + att_u + gqa_u + kv_u
    )


def fused_shard_reduce_crossover_us(
    m: Machine,
    *,
    fused_shard_reduce: bool = True,
    passes: int = 1,
    chunk_elems: int = 128,
    calls: int = 2,
    layers: int = 1,
    continuous_streams: bool = False,
    live_rows: int = 1,
    aux_saved_us: float = 0.0,
    base_step_us: float = 0.0,
) -> FusedShardReduceCost:
    """Price fused Shard<N> collective crossover and cross-layer continuous residual streams."""
    require_nonneg(
        passes - 1, chunk_elems - 1, calls, layers - 1, live_rows - 1, aux_saved_us, base_step_us
    )
    c_sc, d_sc = m.pcie_bidir_us_per_mib / 39.35, 1.005 / m.gather_tbps
    prefer_fused = passes == 1 and chunk_elems <= 512
    if not fused_shard_reduce:
        coll_d = 0.0
    elif prefer_fused:
        f = min(1.0, max(0.0, (chunk_elems - 128.0) / 384.0))
        save_c = (
            FUSED_SHARD_SAVE_C128_US + (FUSED_SHARD_SAVE_C512_US - FUSED_SHARD_SAVE_C128_US) * f
        )
        coll_d = -(calls * save_c + aux_saved_us) * c_sc
    else:
        coll_d = (
            calls
            * (STRIDED_SHARD_MULTIPASS_US if passes > 1 else STRIDED_SHARD_PENALTY_C1024_US)
            * d_sc
        )
    per_bnd = 35.9 + 0.285 * min(live_rows, 64) + 0.204 * max(0, live_rows - 64)
    bnd_sav = (layers - 1) * per_bnd * d_sc if (continuous_streams and layers > 1) else 0.0
    return FusedShardReduceCost(
        coll_d, bnd_sav, prefer_fused, base_step_us * d_sc + coll_d - bnd_sav
    )
