"""64-KiB alignment, DM tx wall, TRF-db W8A8, store order, SP2 collective, and gather/scatter."""

from __future__ import annotations

from typing import Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

HBM_ALIGN_BYTES = 65_536
UNALIGNED_64KIB_CLIFF = 2.55
SCALE_8B_SLICE_US = 4.00
DM_TX_ISSUE_US = 20.28 / 2048.0
ROLLED_PASS_BARRIER_US = 15.4
SUB_SCALE_VRF_CONTENTION_US = 8.9
BURST_STORE_BLOCK_US = 7.94
SP2_AG_US_PER_MIB = 29.8
SCALES_PDMA_FLOOR_US = 5.33
GATHER_ADDR_ISSUE_FLOOR_CY = 4_246.0
GATHER_STREAM_CY_PER_2KB = 1_741.0
SW2_MAIN_TILE_FLOOR_US = 18.5
SCATTER_128B_BASE_CY = 5_673.0
SCATTER_64B_CLIFF_RATIO = 7_967.0 / 5_673.0

ActDmaLayout = Literal["kblocked_fp8", "strided_bf16"]


class HbmAlignmentCost(NamedTuple):
    aligned_64kib: bool
    aligned_dma_us: float
    selected_dma_us: float
    cliff_ratio: float
    scale_dma_us: float
    total_us: float


class DmTxWallCost(NamedTuple):
    tx_bound: bool
    tx_floor_us: float
    bw_us: float
    stage_us: float
    total_us: float


class TrfDbLoopCost(NamedTuple):
    unrolled_trf_db: bool
    pass_barrier_us: float
    vrf_contention_us: float
    penalty_us: float
    total_us: float


class StoreOrderCost(NamedTuple):
    serialized: bool
    exposed_per_block_us: float
    total_stall_us: float
    total_us: float


class Sp2CollectiveCost(NamedTuple):
    ag_us: float
    scales_ag_us: float
    rsnorm_roundtrip_us: float
    bf16_speedup_ratio: float
    total_us: float


class GatherAffineFloorCost(NamedTuple):
    fixed_issue_cy: float
    stream_cy: float
    gather_cy: float
    fixed_share: float
    tile_dma_us: float
    tile_wall_us: float
    main_bound: bool
    table_lookup_overhead_cy: float
    total_us: float


class Sub128bScatterCost(NamedTuple):
    sub_sector_cliff: bool
    base_cy: float
    scatter_cy: float
    cliff_ratio: float
    scatter_us: float
    exposed_net_delta_us: float
    total_us: float


def hbm_kblocked_64kib_alignment_us(
    m: Machine,
    payload_bytes: int,
    chunk_stride_bytes: int = 655_360,
    *,
    layout: ActDmaLayout = "kblocked_fp8",
    linear_loads: int = 1,
    scale_loads: int = 0,
    base_layer_us: float = 0.0,
) -> HbmAlignmentCost:
    """Price 64-KiB aligned K-blocked FP8 HBM DMA vs 65-chunk cliff and strided BF16."""
    require_nonneg(
        payload_bytes - 1, chunk_stride_bytes - 1, linear_loads - 1, scale_loads, base_layer_us
    )
    d_sc = 1.005 / m.gather_tbps
    if payload_bytes <= 5_242_880:
        frac = payload_bytes / 5_242_880.0
        al_base, st_base = 2.11 * frac, 22.55 * frac
    else:
        extra = (payload_bytes - 5_242_880.0) / (8_912_896.0 - 5_242_880.0)
        al_base, st_base = 2.11 + (9.05 - 2.11) * extra, 22.55 + (29.18 - 22.55) * extra
    al_u = al_base * d_sc
    aligned = (chunk_stride_bytes % HBM_ALIGN_BYTES) == 0
    if layout == "kblocked_fp8":
        sel_u = al_u if aligned else al_u * UNALIGNED_64KIB_CLIFF
    elif layout == "strided_bf16":
        sel_u, aligned = st_base * d_sc, False
    else:
        assert_never(layout)
    scale_u = scale_loads * SCALE_8B_SLICE_US * d_sc
    ratio = sel_u / al_u if al_u > 0.0 else 1.0
    return HbmAlignmentCost(
        aligned, al_u, sel_u, ratio, scale_u, base_layer_us * d_sc + linear_loads * sel_u + scale_u
    )


def dm_cross_pe_tx_wall_us(
    m: Machine,
    transfers_per_cluster: int,
    bytes_per_transfer: int,
    *,
    direct_bypass: bool = False,
    quant_overhead_us: float = 0.0,
    tiles: int = 1,
    base_layer_us: float = 0.0,
) -> DmTxWallCost:
    """Price cross-PE DM-to-DM transaction-count wall below 256 B vs direct bypass."""
    require_nonneg(
        transfers_per_cluster, bytes_per_transfer - 1, quant_overhead_us, tiles - 1, base_layer_us
    )
    s_sc, m_sc = 0.180 / m.sram_tdma_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    tx_floor = transfers_per_cluster * DM_TX_ISSUE_US * s_sc
    bw_u = (transfers_per_cluster * bytes_per_transfer) / (m.sram_tdma_tbps * 1e6)
    tx_bound = bytes_per_transfer < 256 and tx_floor >= bw_u and transfers_per_cluster > 0
    stage_u = 0.0 if direct_bypass else (max(tx_floor, bw_u) + quant_overhead_us * m_sc)
    return DmTxWallCost(tx_bound, tx_floor, bw_u, stage_u, base_layer_us * m_sc + tiles * stage_u)


def rolled_trf_db_w8a8_us(
    m: Machine,
    passes: int,
    blocks: int,
    *,
    unrolled_trf_db: bool = True,
    base_layer_us: float = 0.0,
) -> TrfDbLoopCost:
    """Price rolled-loop pass barrier + Sub scale VRF contention vs unrolled TRF-db W8A8."""
    require_nonneg(passes, blocks, base_layer_us)
    s_sc, m_sc = m.sync_us / 0.75, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    pb_u = 0.0 if unrolled_trf_db else passes * ROLLED_PASS_BARRIER_US * s_sc
    vc_u = 0.0 if unrolled_trf_db else blocks * SUB_SCALE_VRF_CONTENTION_US * m_sc
    pen_u = pb_u + vc_u
    return TrfDbLoopCost(unrolled_trf_db, pb_u, vc_u, pen_u, base_layer_us * m_sc + pen_u)


def burst_store_contract_order_us(
    m: Machine,
    blocks: int,
    store_us: float = BURST_STORE_BLOCK_US,
    *,
    store_before_contract: bool = True,
    source_graph_order: bool = True,
    base_layer_us: float = 0.0,
) -> StoreOrderCost:
    """Price source-order BurstDm store before contract serializing Main per block."""
    require_nonneg(blocks - 1, store_us, base_layer_us)
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    ser = store_before_contract and source_graph_order and store_us > 0.0
    exp_b = store_us * d_sc if ser else 0.0
    tot_st = blocks * exp_b
    return StoreOrderCost(ser, exp_b, tot_st, base_layer_us * m_sc + tot_st)


def sp2_fp8_allgather_rsnorm_us(
    m: Machine,
    bf16_payload_bytes: int,
    rows: int = 256,
    *,
    fp8_allgather: bool = True,
    separate_scales_ag: bool = True,
    fused_rsnorm: bool = True,
    allgathers_per_layer: int = 1,
    base_layer_us: float = 0.0,
) -> Sp2CollectiveCost:
    """Price 2-chip SP2 FP8 AllGather (2x), 5.33-us scales PDMA floor, and ReduceScatterNorm."""
    require_nonneg(bf16_payload_bytes - 1, rows - 1, allgathers_per_layer - 1, base_layer_us)
    c_sc, d_sc = m.pcie_bidir_us_per_mib / 39.35, 1.005 / m.gather_tbps
    bf16_ag = (bf16_payload_bytes / 1_048_576.0) * SP2_AG_US_PER_MIB * c_sc
    ag_u = (0.5 * bf16_ag) if fp8_allgather else bf16_ag
    scales_u = (
        (SCALES_PDMA_FLOOR_US + 1.40) * c_sc if (fp8_allgather and separate_scales_ag) else 0.0
    )
    rsnorm_u = 0.0 if fused_rsnorm else (4.6667 + 11.3333 * (rows / 256.0)) * d_sc
    speedup = bf16_ag / ag_u if ag_u > 0.0 else 1.0
    tot_u = base_layer_us * d_sc + allgathers_per_layer * (ag_u + scales_u) + rsnorm_u
    return Sp2CollectiveCost(ag_u, scales_u, rsnorm_u, speedup, tot_u)


def dma_gather_affine_floor_us(
    m: Machine,
    elem_bytes: int,
    *,
    silicon_tile_scale: float = 1.0,
    main_tile_floor_us: float = 0.0,
    full_tiles: int = 1,
    layers: int = 1,
    in_flight_table_lookup: bool = True,
    base_step_us: float = 0.0,
) -> GatherAffineFloorCost:
    """Price affine DmaCommandGather issue floor, Main crossover, and in-flight table lookup."""
    require_nonneg(
        elem_bytes - 1,
        silicon_tile_scale,
        main_tile_floor_us,
        full_tiles - 1,
        layers - 1,
        base_step_us,
    )
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    cyc_per_us = m.clock_ghz * 1000.0
    fix_cy = GATHER_ADDR_ISSUE_FLOOR_CY * d_sc
    stm_cy = GATHER_STREAM_CY_PER_2KB * (elem_bytes / 2048.0) * d_sc
    g_cy = fix_cy + stm_cy
    tile_dma, main_u = (g_cy / cyc_per_us) * silicon_tile_scale, main_tile_floor_us * m_sc
    tile_wall = max(tile_dma, main_u)
    lut_cy = 0.0 if in_flight_table_lookup else 43.0 * cyc_per_us * m_sc
    tot_u = base_step_us * m_sc + layers * (full_tiles * tile_wall + lut_cy / cyc_per_us)
    return GatherAffineFloorCost(
        fix_cy,
        stm_cy,
        g_cy,
        fix_cy / g_cy if g_cy > 0.0 else 0.0,
        tile_dma,
        tile_wall,
        main_u >= tile_dma and main_tile_floor_us > 0.0,
        lut_cy,
        tot_u,
    )


def sub_128b_scatter_cliff_us(
    m: Machine,
    record_bytes: int,
    *,
    base_scatter_cy: float = SCATTER_128B_BASE_CY,
    exposed_gather_save_us: float = 0.0,
    scatters_per_layer: int = 1,
    layers: int = 1,
    base_step_us: float = 0.0,
) -> Sub128bScatterCost:
    """Price sub-128-B HBM DmaCommandScatter +40% sector cliff vs exposed gather savings."""
    require_nonneg(
        record_bytes - 1,
        base_scatter_cy,
        exposed_gather_save_us,
        scatters_per_layer - 1,
        layers - 1,
        base_step_us,
    )
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    cyc_per_us = m.clock_ghz * 1000.0
    is_sub = record_bytes < 128
    ratio = SCATTER_64B_CLIFF_RATIO * (64.0 / min(64, record_bytes)) if is_sub else 1.0
    b_cy, s_cy = base_scatter_cy * d_sc, base_scatter_cy * d_sc * ratio
    s_u = s_cy / cyc_per_us
    pen_u = layers * scatters_per_layer * max(0.0, s_cy - b_cy) / cyc_per_us
    net_u = pen_u - (layers * exposed_gather_save_us * d_sc if is_sub else 0.0)
    tot_u = base_step_us * m_sc + net_u if base_step_us > 0.0 else layers * scatters_per_layer * s_u
    return Sub128bScatterCost(is_sub, b_cy, s_cy, ratio, s_u, net_u, tot_u)
