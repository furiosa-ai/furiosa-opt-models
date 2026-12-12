"""Layer-1 PDMA/TDMA shared FIFO, CustomBroadcast ring, hidden consumer, and 4-chip routing laws."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

CUSTOM_BCAST_US_PER_PKT_R256: Final[float] = 33.87 / 128.0
STOS_512KB_CL_GBPS: Final[float] = 524_288.0 / (4.66 * 1_000.0)
SUSTAINED_HBM_WEIGHT_GBPS: Final[float] = 8_388_608.0 / (13.69 * 1_000.0)
HBM_BURST_BYTES: Final[int] = 256
SUBBURST_GATHER_EFF_GBPS: Final[float] = (64.0 * 256.0) / (3.90 * 1_000.0)
ALIGNED_GATHER_2KB_GBPS: Final[float] = (64.0 * 2_048.0) / (2.88 * 1_000.0)
PDMA_HALF_DUPLEX_EFF_GBPS: Final[float] = 524_288.0 / (12.78 * 1_000.0)
PDMA_HALF1_RATIO: Final[float] = 12.55 / 12.78
PDMA_SPLIT_OVERHEAD_US: Final[float] = 7.60
TWO_CLUSTER_DM_COPY_SAVE_US: Final[float] = 5.77
UNALIGNED_BURST_DM_PER_HALF_US: Final[float] = 7.60
QUANT32_GATE_MUL_NET_TAX_US: Final[float] = 10.13
ROUTED_4CHIP_FIXED_US: Final[float] = 1_500.67
ROUTED_4CHIP_PER_LIVE_GROUP_US: Final[float] = 135.635
DENSE_HISTORY_SAVE_US: Final[float] = 259.36
WINDOW_TABLE_SAVE_US: Final[float] = 396.59
ROLLED_STEP_OVERLAP_PER_BOUNDARY_US: Final[float] = 46.9381

RoutedAttentionMode = Literal["sparse_index", "dense_history", "window_table"]


class SwitchRingBroadcastCost(NamedTuple):
    custom_broadcast_us: float
    tdma_stos_us: float
    prefer_tdma_stos: bool
    selected_group_us: float
    total_us: float


class HiddenContractionGatherCost(NamedTuple):
    weight_load_us: float
    contraction_hidden: bool
    exposed_contraction_us: float
    gather_us: float
    scale_gather_us: float
    aux_quant_us: float
    total_us: float


class PdmaSharedFifoCost(NamedTuple):
    pdma_half_us: float
    overlapped_main_us: float
    fifo_stall_us: float
    window_us: float
    total_us: float


class SharedBcastBurstTileCost(NamedTuple):
    hbm_bcast_gain_us: float
    dm_copy_gain_us: float
    burst_aligned_256b: bool
    burst_staging_us: float
    quant_gate_tax_us: float
    total_us: float


class FourChipRoutedCost(NamedTuple):
    per_layer_us: float
    linear_sum_us: float
    rolled_overlap_us: float
    total_us: float


def switch_ring_broadcast_vs_stos_us(
    m: Machine,
    payload_bytes: int,
    *,
    ring_size: int = 256,
    packets: int = 128,
    use_custom_broadcast: bool = True,
    groups_per_layer: float = 1.0,
    layers: int = 1,
    base_us: float = 0.0,
) -> SwitchRingBroadcastCost:
    """Price O(packets * ring_size) CustomBroadcast against TDMA StoS copy."""
    require_nonneg(payload_bytes, ring_size - 1, packets, groups_per_layer, layers - 1, base_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    custom_u = (packets * ring_size / 256.0) * CUSTOM_BCAST_US_PER_PKT_R256 * s_sc
    stos_u = (payload_bytes / (STOS_512KB_CL_GBPS * 1_000.0)) * d_sc if payload_bytes > 0 else 0.0
    prefer_stos = (ring_size >= 64 and payload_bytes >= 262_144) or (stos_u < custom_u)
    sel_u = custom_u if use_custom_broadcast else stos_u
    tot_u = base_us * d_sc + layers * groups_per_layer * sel_u
    return SwitchRingBroadcastCost(custom_u, stos_u, prefer_stos, sel_u, tot_u)


def subburst_gather_us(m: Machine, rows: int, row_bytes: int) -> float:
    """Price strided HBM gather with full 256-B burst amplification for sub-256B rows."""
    require_nonneg(rows, row_bytes)
    if rows == 0 or row_bytes == 0:
        return 0.0
    d_sc = 1.005 / m.gather_tbps
    if row_bytes < HBM_BURST_BYTES:
        eff_bytes = rows * HBM_BURST_BYTES
        return (eff_bytes / (SUBBURST_GATHER_EFF_GBPS * 1_000.0)) * d_sc
    return ((rows * row_bytes) / (ALIGNED_GATHER_2KB_GBPS * 1_000.0)) * d_sc


def hidden_contraction_and_subburst_gather_us(
    m: Machine,
    *,
    weight_bytes: int = 8_388_608,
    contraction_us: float = 4.81,
    gather_rows: int = 64,
    row_bytes: int = 2_048,
    prequant_dm_copy_us: float = 0.0,
    scale_gather_rows: int = 0,
    scale_row_bytes: int = 32,
    groups_per_layer: float = 1.0,
    base_us: float = 0.0,
) -> HiddenContractionGatherCost:
    """Price hidden contraction inside overlapping weight DMA plus auxiliary quant/scale gathers."""
    require_nonneg(
        weight_bytes,
        contraction_us,
        gather_rows,
        row_bytes,
        prequant_dm_copy_us,
        scale_gather_rows,
        scale_row_bytes,
        groups_per_layer,
        base_us,
    )
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    wt_u = (
        (weight_bytes / (SUSTAINED_HBM_WEIGHT_GBPS * 1_000.0)) * d_sc if weight_bytes > 0 else 0.0
    )
    c_u = contraction_us * m_sc
    hidden = c_u < wt_u
    exp_u = max(0.0, c_u - wt_u)
    g_u = subburst_gather_us(m, gather_rows, row_bytes)
    sg_u = subburst_gather_us(m, scale_gather_rows, scale_row_bytes)
    aux_u = prequant_dm_copy_us * d_sc + sg_u
    tot_u = base_us * d_sc + groups_per_layer * (wt_u + exp_u + g_u + aux_u)
    return HiddenContractionGatherCost(wt_u, hidden, exp_u, g_u, sg_u, aux_u, tot_u)


def pdma_shared_tdma_fifo_us(
    m: Machine,
    *,
    pdma_bytes_per_dir: int = 524_288,
    preloaded_main_us: float = 11.22,
    post_pdma_tdma_us: float = 9.82,
    half_streamed: bool = True,
    preload_before_pdma: bool = True,
    layers: int = 1,
    base_us: float = 0.0,
) -> PdmaSharedFifoCost:
    """Price cross-chip PDMA sharing the single TDMA FIFO (overlaps preloaded Main, stalls TDMA)."""
    require_nonneg(pdma_bytes_per_dir, preloaded_main_us, post_pdma_tdma_us, layers - 1, base_us)
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    p_sc = 16.3 / m.pcie_send_dir_gbps
    p0_u = (pdma_bytes_per_dir / (PDMA_HALF_DUPLEX_EFF_GBPS * 1_000.0)) * p_sc
    p1_u = p0_u * PDMA_HALF1_RATIO
    main_u, tdma_u = preloaded_main_us * m_sc, post_pdma_tdma_us * d_sc
    if not preload_before_pdma:
        ov_u, stall_u = 0.0, p0_u
        win_u = p0_u + main_u + tdma_u
    elif half_streamed:
        ov_u, stall_u = min(p0_u, main_u), tdma_u
        win_u = max(p0_u, main_u) + tdma_u + p1_u
    else:
        ov_u, stall_u = 0.0, 0.0
        full_p_u = p0_u + max(0.0, p1_u - PDMA_SPLIT_OVERHEAD_US * p_sc)
        win_u = main_u + tdma_u + full_p_u
    return PdmaSharedFifoCost(p0_u, ov_u, stall_u, win_u, base_us * d_sc + layers * win_u)


def shared_hbm_bcast_and_burst_tile_us(
    m: Machine,
    *,
    metadata_clusters: int = 1,
    kept_cols: int = 128,
    dtype_bytes: int = 2,
    pass_halves: int = 4,
    quantized_gate_mul: bool = False,
    base_us: float = 0.0,
) -> SharedBcastBurstTileCost:
    """Price shared-HBM 2-cluster metadata broadcast, 256-B tile alignment, and quantized gate."""
    require_nonneg(metadata_clusters - 1, kept_cols - 1, dtype_bytes - 1, pass_halves, base_us)
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    dm_save_u = TWO_CLUSTER_DM_COPY_SAVE_US * d_sc if metadata_clusters >= 2 else 0.0
    aligned = (kept_cols * dtype_bytes) % HBM_BURST_BYTES == 0
    stage_u = 0.0 if aligned else pass_halves * UNALIGNED_BURST_DM_PER_HALF_US * d_sc
    q_tax_u = QUANT32_GATE_MUL_NET_TAX_US * m_sc if quantized_gate_mul else 0.0
    tot_u = max(0.0, base_us * d_sc - dm_save_u) + stage_u + q_tax_u
    return SharedBcastBurstTileCost(0.0, dm_save_u, aligned, stage_u, q_tax_u, tot_u)


def four_chip_routed_layer_scaling_us(
    m: Machine,
    *,
    live_groups_per_chip: int = 16,
    router_mode: RoutedAttentionMode = "sparse_index",
    total_layers: int = 1,
    dense_history_layers: int = 0,
    window_table_layers: int = 0,
    rolled_step: bool = False,
) -> FourChipRoutedCost:
    """Price 4-chip live-group scaling, dense-history/table routers, and rolled-step overlap."""
    require_nonneg(
        live_groups_per_chip,
        total_layers - 1,
        dense_history_layers,
        window_table_layers,
    )
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    sparse_u = (
        ROUTED_4CHIP_FIXED_US * m_sc + live_groups_per_chip * ROUTED_4CHIP_PER_LIVE_GROUP_US * d_sc
    )
    dense_u = sparse_u - DENSE_HISTORY_SAVE_US * d_sc
    win_u = sparse_u - WINDOW_TABLE_SAVE_US * d_sc
    match router_mode:
        case "sparse_index":
            per_l = sparse_u
        case "dense_history":
            per_l = dense_u
        case "window_table":
            per_l = win_u
        case unreachable:
            assert_never(unreachable)
    if total_layers == 1:
        return FourChipRoutedCost(per_l, per_l, 0.0, per_l)
    sparse_n = max(0, total_layers - dense_history_layers - window_table_layers)
    lin_u = sparse_n * sparse_u + dense_history_layers * dense_u + window_table_layers * win_u
    ov_u = (total_layers - 1) * ROLLED_STEP_OVERLAP_PER_BOUNDARY_US * d_sc if rolled_step else 0.0
    return FourChipRoutedCost(per_l, lin_u, ov_u, lin_u - ov_u)


def pcie_prefix_bcast4_us(
    m: Machine,
    payload_bytes: int,
    *,
    live_rows: int = 1,
    concurrent_ic_tdma_us: float = 0.0,
) -> float:
    """Price single-command runtime-length 4-chip pdma Broadcast<4> (to_hbm_prefix)."""
    require_nonneg(payload_bytes, live_rows, concurrent_ic_tdma_us)
    clk = 2.0 / m.clock_ghz
    if live_rows == 0 or payload_bytes == 0:
        return 5.30 * clk
    sc = m.pcie_upstream_gbps / 45.90
    base = 11.30 * clk + (3.0 * payload_bytes) / (42.3 * sc * 1_000.0)
    if concurrent_ic_tdma_us > 0.0:
        base += 0.55 * concurrent_ic_tdma_us + 4.50 * clk
    return base


def sram_pe_bcast_us(
    m: Machine,
    nbytes: int,
    *,
    src_pes: int = 1,
    cross_cluster: bool = False,
) -> float:
    """Price DM->DM fan-out capped by n_src_pes * per-PE SRAM read bandwidth (~105 GB/s/PE)."""
    require_nonneg(nbytes, src_pes - 1)
    if nbytes == 0:
        return 0.0
    bw_sc = m.stream_tbps / 1.40
    eff_tbps = min(1.0 * bw_sc, src_pes * 0.105 * bw_sc)
    return nbytes / (eff_tbps * 1e6) + (m.sync_us if cross_cluster else 0.0)
