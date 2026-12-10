"""Strided DMA split, gather dest-rate, inter-slice reduce, dual-cluster VE, and recurrence laws."""

from __future__ import annotations

import math
from typing import NamedTuple

from .link_laws import require_nonneg
from .spec import Machine


class StridedRowReadCost(NamedTuple):
    slice_reads: int
    bursts_per_read: int
    baseline_sub256b_us: float
    latency_us: float
    split_ratio: float


class FeatureSplitDmaCost(NamedTuple):
    dma_us: float
    main_us: float
    total_us: float
    dma_ratio: float
    prefer_single_wave: bool


class DmaGatherDestCost(NamedTuple):
    dest_bytes: int
    effective_gbps: float
    latency_us: float


class InterSliceReduceCost(NamedTuple):
    reduce_us: float
    sparse_mac_us: float
    total_us: float
    cross_pe: bool


class SubCustomBcastChoice(NamedTuple):
    custom_bcast_us: float
    custom_total_us: float
    dm_copy_us: float
    dm_total_us: float
    prefer_dm_copy: bool


class DualClusterPointwiseCost(NamedTuple):
    serial_windows: int
    one_pass_eligible: bool
    latency_us: float
    serial_c0_us: float
    speedup: float


class ChunkWyCost(NamedTuple):
    per_chunk_us: float
    recurrence_us: float
    multicast_saving_us: float
    total_us: float


class WindowedGqaCost(NamedTuple):
    slice_utilization: float
    gather_per_pass_us: float
    total_per_pass_us: float
    attention_us: float
    live_total_us: float
    static_total_us: float


def hbm_strided_row_read_us(
    m: Machine,
    rows_per_cluster: int,
    slices: int,
    run_bytes: int,
    *,
    static_us: float = 0.0,
) -> StridedRowReadCost:
    """Price strided row-major HBM->DM activation loads with >256-B 1.41x burst-split cliff."""
    require_nonneg(rows_per_cluster - 1, slices - 1, run_bytes - 1, static_us)
    reads = rows_per_cluster * slices
    bursts = max(1, math.ceil(run_bytes / 256))
    d_sc = 1.005 / m.gather_tbps
    base_sub = reads * 0.0006421 * d_sc
    split = 1.0 + 0.412 * (bursts - 1)
    bw_floor = (reads * run_bytes) / (m.gather_tbps * 1e6)
    lat = max(static_us, base_sub * split, bw_floor)
    return StridedRowReadCost(
        reads, bursts, base_sub, lat, lat / base_sub if base_sub > 0.0 else 1.0
    )


def feature_split_stride_dma_us(
    m: Machine,
    total_bytes: int,
    burst_bytes: int,
    feature_slices: int,
    *,
    main_single_wave_us: float = 13.0,
) -> FeatureSplitDmaCost:
    """Price contiguous single_wave vs feature-split strided DMA and Main compute tradeoff."""
    require_nonneg(total_bytes, burst_bytes - 1, feature_slices - 1, main_single_wave_us)
    if total_bytes == 0:
        return FeatureSplitDmaCost(0.0, 0.0, 0.0, 1.0, True)
    d_sc = m.gather_tbps / 1.005
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    contig_dma = total_bytes / (364.0 * d_sc * 1000.0)
    if feature_slices <= 1 or burst_bytes >= 2048:
        dma_us = contig_dma
        main_us = main_single_wave_us * m_sc
    else:
        unaligned = burst_bytes % 256 != 0
        pen = 1.0 + 0.559 * (feature_slices - 1) * (1.14 if unaligned else 0.70)
        dma_us = contig_dma * pen
        scale = 0.508 if feature_slices >= 8 else 1.0 / math.sqrt(feature_slices)
        main_us = main_single_wave_us * scale * m_sc
    sw_tot = contig_dma + main_single_wave_us * m_sc
    tot = dma_us + main_us
    return FeatureSplitDmaCost(dma_us, main_us, tot, dma_us / contig_dma, sw_tot < tot)


def dma_gather_dest_rate_us(
    m: Machine,
    dest_bytes: int,
    burst_bytes: int,
    *,
    static_us: float = 0.0,
) -> DmaGatherDestCost:
    """Price DmaCommandGather by destination SRAM bytes (~52 GB/s 32-B vs ~93.5 GB/s 256-B)."""
    require_nonneg(dest_bytes, burst_bytes - 1, static_us)
    if dest_bytes == 0:
        return DmaGatherDestCost(0, 0.0, 0.0)
    frac = min(1.0, max(0.0, (burst_bytes - 32) / 224.0))
    gbps = (52.0 + 41.5 * frac) * (m.gather_tbps / 1.005)
    lat = max(static_us, dest_bytes / (gbps * 1000.0))
    eff = dest_bytes / (lat * 1000.0) if lat > 0.0 else 0.0
    return DmaGatherDestCost(dest_bytes, eff, lat)


def inter_slice_reduce_main_us(
    m: Machine,
    reduce_slices: int,
    *,
    active_slices: int = 512,
    rows: int = 8,
    base_mac_us: float = 0.0,
) -> InterSliceReduceCost:
    """Price inter-slice reduce depth (K=1..128) and sparse active-slice Main slowdown."""
    require_nonneg(reduce_slices - 1, active_slices - 1, rows - 1, base_mac_us)
    s_sc = m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    intra = 0.032 * (min(reduce_slices, 16) - 1)
    cross_pe = reduce_slices > 16
    xpe = (0.84 + 0.155 * math.log2(reduce_slices / 16.0)) if cross_pe else 0.0
    red_u = (0.26 + intra + xpe) * s_sc
    sl_ratio = m.slices_per_chip / min(m.slices_per_chip, active_slices)
    sparse_u = (base_mac_us + 0.538 * (sl_ratio - 1.0)) * (rows / 8.0) * m_sc
    return InterSliceReduceCost(red_u, sparse_u, red_u + sparse_u, cross_pe)


def sub_custom_broadcast_vs_dm_us(
    m: Machine,
    source_slices: int,
    rows: int,
    *,
    dm_source_bytes: int = 4096,
    dm_fanout: int = 8,
) -> SubCustomBcastChoice:
    """Compare Sub CustomBroadcast(ring=256) against direct 8x cross-cluster DM->DM + StoTrf."""
    require_nonneg(source_slices - 1, rows - 1, dm_source_bytes, dm_fanout - 1)
    b_sc = m.broadcast_tick_us / 0.001
    s_sc = m.sync_us / 0.75
    d_sc = 0.180 / m.sram_tdma_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    cb_u = (0.73 + 0.25625 * rows) * (source_slices / 16.0) * b_sc
    cb_tot = cb_u + 1.69 * s_sc
    dm_bytes = dm_source_bytes * dm_fanout
    dm_u = (0.98 + dm_bytes / 16_384.0) * d_sc
    dm_tot = dm_u + 0.88 * s_sc + 0.20 * m_sc
    return SubCustomBcastChoice(cb_u, cb_tot, dm_u, dm_tot, dm_tot < cb_tot)


def dual_cluster_pointwise_add_us(
    m: Machine,
    elements: int,
    *,
    dual_cluster: bool = True,
    dtype_bytes: int = 2,
) -> DualClusterPointwiseCost:
    """Price dual-cluster 1-pass pointwise Add (<=1024 elem/slice) vs serial Cluster-0 windows."""
    require_nonneg(elements, dtype_bytes - 1)
    if elements == 0:
        return DualClusterPointwiseCost(0, True, 0.0, 0.0, 1.0)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc = m.sync_us / 0.75
    eligible = (elements % (m.slices_per_chip * 8) == 0) and (
        (elements // m.slices_per_chip) <= 1024
    )
    wins = max(1, math.ceil((elements * dtype_bytes) / 131_072))
    per_win = 3.25 * m_sc + 0.75 * s_sc
    serial_u = wins * per_win
    lat = per_win if (dual_cluster and eligible) else serial_u
    return DualClusterPointwiseCost(wins, eligible, lat, serial_u, serial_u / lat)


def chunk_wy_recurrence_us(
    m: Machine,
    chunks: int,
    chunk_len: int = 32,
    *,
    k_heads: int = 8,
    groups: int = 3,
    dk: int = 128,
    dv: int = 128,
    hbm_multicast: bool = True,
    layer_base_us: float = 0.0,
) -> ChunkWyCost:
    """Price ChunkWy linear-recurrence over 4-KiB FP32 state with 48x HBM multicast savings."""
    require_nonneg(chunks, chunk_len - 1, k_heads - 1, groups - 1, dk - 1, dv - 1, layer_base_us)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 1.005 / m.gather_tbps
    work_scale = (chunk_len / 32.0) * ((k_heads * groups * dk * dv) / (8.0 * 3.0 * 128.0 * 128.0))
    base_chunk = (22.0 * m_sc + 14.51 * d_sc) * work_scale
    mcast_save = chunks * 25.32 * work_scale * d_sc
    per_chunk = base_chunk if hbm_multicast else base_chunk + (25.32 * work_scale * d_sc)
    rec_u = chunks * per_chunk
    return ChunkWyCost(
        per_chunk, rec_u, mcast_save if hbm_multicast else 0.0, layer_base_us * d_sc + rec_u
    )


def windowed_gqa_head_slice_us(
    m: Machine,
    kv_heads: int,
    groups: int,
    head_dim: int,
    passes: int,
    *,
    live_windows: int = 1,
    static_windows: int = 4,
    layer_base_us: float = 0.0,
) -> WindowedGqaCost:
    """Price windowed paged GQA with explicit KvHeads/8 slice utilization and live window count."""
    require_nonneg(
        kv_heads - 1, groups - 1, head_dim - 1, passes, live_windows, static_windows, layer_base_us
    )
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    util = min(1.0, kv_heads / 8.0)
    hd_scale = (groups * head_dim) / (6.0 * 256.0)
    gather_p = 28.12 * hd_scale * d_sc
    comp_p = 42.72 * hd_scale * (0.25 / util) * m_sc
    per_pass = gather_p + comp_p
    attn_u = passes * per_pass
    base = layer_base_us * d_sc
    live_tot = base + live_windows * attn_u
    extra_win = max(0, static_windows - live_windows) * (396.92 * hd_scale * d_sc)
    return WindowedGqaCost(util, gather_p, per_pass, attn_u, live_tot, live_tot + extra_win)


def batched_vau_swiglu_us(
    m: Machine,
    rows: int,
    active_slices_per_cluster: int,
    *,
    invocations: int = 1,
) -> float:
    """Price batched in-slice VAU SwiGLU amortizing TU startup across a super-group."""
    require_nonneg(rows - 1, active_slices_per_cluster - 1, invocations - 1)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc = m.sync_us / 0.75
    work = 0.357 * (rows / 64.0) * (8.0 / active_slices_per_cluster) * m_sc
    return invocations * (m.tu_start_us + (0.60 * s_sc if invocations > 1 else 0.0)) + work


def dm_xcluster_exchange_us(m: Machine, bytes_per_dir: int, *, static_us: float = 0.0) -> float:
    """Price 1-to-1 cross-cluster DM->DM partial-sum exchange (~82.6 GB/s per direction)."""
    require_nonneg(bytes_per_dir, static_us)
    if bytes_per_dir == 0:
        return 0.0
    gbps = 82.6 * (m.dm_crosscluster_tbps / 0.160)
    return max(static_us, bytes_per_dir / (gbps * 1000.0))
