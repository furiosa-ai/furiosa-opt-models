"""Per-cluster HBM3 cap, W8A8 PacketK, min-burst, K-grouped DMA, null-gather storm, band-pool."""

from __future__ import annotations

import math
from typing import NamedTuple

from .link_laws import require_nonneg
from .spec import Machine

PER_CLUSTER_HBM_GBPS = 652.4
DUAL_CLUSTER_HBM_GBPS = 1190.0
CHIP_AGGREGATE_HBM_GBPS = 1200.0
MIN_CONTIGUOUS_BURST_BYTES = 1024
MAX_HEALTHY_BURST_PARTS = 4


class PerClusterHbmCost(NamedTuple):
    active_clusters: int
    effective_gbps: float
    latency_us: float
    chip_aggregate_us: float
    miss_ratio: float
    requires_dual_cluster_shard: bool


class W8A8PacketKCost(NamedTuple):
    native_w8a8: bool
    w8a16_main_us: float
    main_us: float
    exposed_lut_us: float
    exposed_quant_us: float
    total_us: float
    speedup: float
    quant_hidden: bool


class MinBurstCost(NamedTuple):
    dma_us: float
    cliff_us: float
    total_us: float
    below_min_burst: bool
    healthy: bool


class KGroupedActCost(NamedTuple):
    k_grouped_us: float
    row_major_us: float
    latency_us: float
    speedup: float
    contiguous_burst_bytes: int


class NullGatherStormCost(NamedTuple):
    modeled_delta_us: float
    bank_conflict_mult: float
    per_layer_delta_us: float
    total_delta_us: float
    total_us: float
    storm_triggered: bool


class BandPoolCapacity(NamedTuple):
    fits_shared_band: bool
    required_entries: int
    pool_entries: int
    max_fast_rows: int
    forced_tail_tiles: int
    straggler_blocks_step: bool


class HybridBatchLayerCost(NamedTuple):
    base_us: float
    penalty_us: float
    total_us: float


def per_cluster_hbm_read_us(
    m: Machine,
    total_bytes: int,
    active_clusters: int = 1,
) -> PerClusterHbmCost:
    """Price single-cluster HBM3 read cap (~652 GB/s) vs dual-cluster aggregate (~1,190 GB/s)."""
    require_nonneg(total_bytes, active_clusters - 1)
    active = min(m.clusters, max(1, active_clusters))
    d_sc = m.gather_tbps / 1.005
    if total_bytes == 0:
        return PerClusterHbmCost(active, 0.0, 0.0, 0.0, 1.0, False)
    nom_gbps = (
        PER_CLUSTER_HBM_GBPS
        if active == 1
        else min(DUAL_CLUSTER_HBM_GBPS, PER_CLUSTER_HBM_GBPS * active)
    )
    eff_gbps = nom_gbps * d_sc
    lat_us = total_bytes / (eff_gbps * 1000.0)
    agg_us = total_bytes / (CHIP_AGGREGATE_HBM_GBPS * d_sc * 1000.0)
    needs_dual = active == 1 and m.clusters >= 2
    return PerClusterHbmCost(active, eff_gbps, lat_us, agg_us, lat_us / agg_us, needs_dual)


def w8a8_packet_k_main_us(
    m: Machine,
    rows: int,
    k: int,
    n: int,
    *,
    packet_k: int = 8,
    weight_dma_us: float = 26.1,
    quant_us: float = 20.5,
    lut_load_us: float = 17.6,
) -> W8A8PacketKCost:
    """Price native W8A8 FP8 (PacketK=8, 1.91x Main, 0 LUT, hidden dynamic quant) vs W8A16."""
    require_nonneg(rows - 1, k - 1, n - 1, packet_k - 1, weight_dma_us, quant_us, lut_load_us)
    native = packet_k >= 8 and k % packet_k == 0
    macs = rows * k * n
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 1.005 / m.gather_tbps
    t_sc = m.tu_start_us / 0.6
    w8a16_us = macs / (m.macs_per_pe_us * m.engines) + 0.863 * t_sc
    main_us = (macs / (2.0 * m.macs_per_pe_us * m.engines) + 0.812 * t_sc) if native else w8a16_us
    lut_us = 0.0 if native else lut_load_us * d_sc
    exposed_q = max(0.0, quant_us - weight_dma_us) * m_sc if native else 0.0
    quant_hidden = native and weight_dma_us >= quant_us
    return W8A8PacketKCost(
        native,
        w8a16_us,
        main_us,
        lut_us,
        exposed_q,
        main_us + lut_us + exposed_q,
        w8a16_us / main_us,
        quant_hidden,
    )


def min_contiguous_burst_us(
    m: Machine,
    total_bytes: int,
    burst_bytes: int,
    parts: int = 1,
    *,
    single_wave_main_us: float = 0.0,
    single_wave_dma_us: float = 0.0,
    fixed_overhead_us: float = 0.0,
) -> MinBurstCost:
    """Price sub-1,024 B TDMA descriptor cliff (parts > 4) and healthy <=4-part wave splitting."""
    require_nonneg(
        total_bytes,
        burst_bytes - 1,
        parts - 1,
        single_wave_main_us,
        single_wave_dma_us,
        fixed_overhead_us,
    )
    if total_bytes == 0 and single_wave_main_us == 0.0 and single_wave_dma_us == 0.0:
        return MinBurstCost(0.0, 0.0, 0.0, False, True)
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc = m.sync_us / 0.75
    floor_dma = m.store_launch_us + total_bytes / (m.gather_tbps * 1e6)
    below = burst_bytes < MIN_CONTIGUOUS_BURST_BYTES
    bursts = math.ceil(total_bytes / burst_bytes) if (below and total_bytes > 0) else 0
    cliff_us = (4.127 + bursts * 0.00340625) * d_sc if below else 0.0
    dma_us = floor_dma + cliff_us
    if single_wave_main_us > 0.0 or single_wave_dma_us > 0.0:
        eff_p = min(parts, MAX_HEALTHY_BURST_PARTS)
        main_u = (single_wave_main_us / eff_p) * m_sc
        wave_dma_u = (single_wave_dma_us / (1.0 + 0.496 * (eff_p - 1))) * d_sc
        total_u = main_u + wave_dma_u + fixed_overhead_us * s_sc + cliff_us
    else:
        total_u = dma_us
    return MinBurstCost(
        dma_us, cliff_us, total_u, below, parts <= MAX_HEALTHY_BURST_PARTS and not below
    )


def k_grouped_activation_dma_us(
    m: Machine,
    k_groups: int,
    rows: int,
    group_k: int,
    *,
    dtype_bytes: int = 2,
    k_grouped: bool = True,
) -> KGroupedActCost:
    """Price K-grouped contiguous HBM [I/Ks, R, Ks] broadcast vs strided row-major [R, I]."""
    require_nonneg(k_groups - 1, rows - 1, group_k - 1, dtype_bytes - 1)
    total_bytes = k_groups * rows * group_k * dtype_bytes
    row_seg_bytes = group_k * dtype_bytes
    contig_bytes = rows * row_seg_bytes
    s_sc = m.sync_us / 0.75
    kgrp_us = (6.86 + 0.073 * k_groups) * s_sc + total_bytes / (m.gather_tbps * 1e6)
    shortfall = max(0.0, 1.0 - row_seg_bytes / float(MIN_CONTIGUOUS_BURST_BYTES))
    stride_mult = 1.0 + (269.0 * shortfall) / row_seg_bytes
    row_major_us = kgrp_us * stride_mult
    lat_us = kgrp_us if k_grouped else row_major_us
    return KGroupedActCost(kgrp_us, row_major_us, lat_us, row_major_us / kgrp_us, contig_bytes)


def null_record_gather_storm_us(
    m: Machine,
    modeled_delta_us: float,
    null_record_frac: float = 0.0,
    *,
    unique_null_pages: int = 2,
    layers: int = 1,
    base_us: float = 0.0,
) -> NullGatherStormCost:
    """Price HBM bank-conflict storm (~3.71x) when widened gather indexes <=4 null pages."""
    require_nonneg(modeled_delta_us, null_record_frac, unique_null_pages - 1, layers - 1, base_us)
    d_sc = 1.005 / m.gather_tbps
    storm = null_record_frac > 0.0 and unique_null_pages <= 4
    sat = min(1.0, null_record_frac / 0.33) if storm else 0.0
    mult = 1.0 + 2.714 * (2.0 / max(1, unique_null_pages)) * sat if storm else 1.0
    per_layer = modeled_delta_us * mult * d_sc
    tot_delta = layers * per_layer
    return NullGatherStormCost(
        modeled_delta_us * d_sc,
        mult,
        per_layer,
        tot_delta,
        base_us * d_sc + tot_delta,
        storm,
    )


def band_pool_capacity_check(
    rows: int,
    band_rows: int = 6,
    pool_entries: int = 208,
    *,
    pieces_at_min_pos: int = 1,
    piece_min_pos: int = 128,
    tail_tile_rows: int = 64,
    chips_with_tail: int = 0,
) -> BandPoolCapacity:
    """Check multi-piece band-pool pigeonhole bound (pieces * min_pos <= pool_entries)."""
    require_nonneg(
        rows,
        band_rows - 1,
        pool_entries - 1,
        pieces_at_min_pos - 1,
        piece_min_pos,
        tail_tile_rows - 1,
        chips_with_tail,
    )
    req = pieces_at_min_pos * piece_min_pos
    fits = req <= pool_entries
    if fits or pieces_at_min_pos <= 1 or rows == 0:
        forced = 0
        max_fast = rows
    else:
        rem = rows % band_rows or band_rows
        forced = max(1, math.ceil(rem / tail_tile_rows))
        max_fast = max(0, rows - forced * tail_tile_rows)
    return BandPoolCapacity(
        fits, req, pool_entries, max_fast, forced, forced > 0 or chips_with_tail > 0
    )


def hybrid_batch_layer_us(
    m: Machine,
    live_rows: int,
    *,
    w8a8: bool = True,
    k_grouped: bool = True,
    burst_parts: int = 4,
    prefix_sliced: bool = True,
) -> HybridBatchLayerCost:
    """Price 4-chip hybrid layer across batch sizes by W8A8, K-grouped DMA, burst parts, slicing."""
    require_nonneg(live_rows - 1, burst_parts - 1)
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    eff = float(live_rows) if prefix_sliced else live_rows + 0.75 * max(0, 128 - live_rows)
    if eff <= 8.0:
        base_u = 480.0 * d_sc + (133.26 if eff <= 1.0 else 126.27) * m_sc
    else:
        base_u = (480.0 + (eff - 8.0) * 1.45) * d_sc + (126.27 + (eff - 8.0) * 1.56025) * m_sc
    pen = (0.0 if k_grouped else 15.53 * d_sc) + (0.0 if w8a8 else 37.51 * m_sc)
    pen += (10.18 * d_sc) if burst_parts > 4 else ((18.51 * m_sc) if burst_parts == 1 else 0.0)
    return HybridBatchLayerCost(base_u, pen, base_u + pen)
