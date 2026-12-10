"""Contraction routing, contiguous DMA, FP8 packet read, BurstDm store, and DM contention laws."""

from __future__ import annotations

from typing import Literal, NamedTuple

from .dma_laws import gather
from .link_laws import require_nonneg
from .spec import Machine

RING_MAX_IN = 4096
RoutingMode = Literal["Replicated", "Ring", "Chunk", "Transposed"]


class ContractionRoutingCost(NamedTuple):
    fanout_us: float
    ring_us: float
    compute_us: float
    total_us: float
    legal: bool


class MainTdmaContentionCost(NamedTuple):
    stretched_main_us: float
    wall_us: float
    hidden_dma_us: float
    stretch_ratio: float


class CustomBroadcastRingCost(NamedTuple):
    switch_us: float
    pre_copy_us: float
    total_us: float
    intra_pe_ring: bool


def spread_chunk(width: int) -> int:
    """Return smallest multiple of 16 dividing width into at most 256 slices."""
    require_nonneg(width - 1)
    if width % 16 != 0:
        return max(16, width // 256)
    chunk = 16
    while width // chunk > 256 or width % chunk != 0:
        chunk += 16
    return chunk


def dm_to_dm_fanout_us(
    m: Machine,
    act_bytes: int,
    blocks: int,
    *,
    chunk_spread: int = 16,
    source_slices: int = 256,
) -> float:
    """Price DM->DM Spread->Replicated TDMA fanout by Chunk and source-slice occupancy."""
    require_nonneg(act_bytes, blocks - 1, chunk_spread - 1, source_slices - 1)
    if act_bytes == 0 or blocks <= 1:
        return 0.0
    scale = min(4.0, chunk_spread / 16.0)
    is_aligned = chunk_spread >= 64 or (chunk_spread & (chunk_spread - 1)) == 0
    chunk_gain = scale if is_aligned else max(min(1.0, scale), 0.80 * scale)
    src_occ = min(1.0, (source_slices / 160.0) ** 0.55)
    gbps = 24.85 * chunk_gain * src_occ * (m.sram_tdma_tbps / 0.180)
    return (act_bytes * blocks) / (gbps * 1000.0)


def ring_broadcast_us(
    m: Machine,
    chunk: int,
    *,
    rows: int = 64,
    source_slices: int = 256,
    weight_dma_us: float = 0.0,
) -> float:
    """Price SwitchConfig CustomBroadcast(ring_size=256) for In <= 4096 by source-slice count."""
    require_nonneg(chunk, rows - 1, source_slices - 1, weight_dma_us)
    if chunk == 0:
        return 0.0
    src_scale = min(1.0, source_slices / 256.0)
    raw = 2.6 * (m.broadcast_tick_us / 0.001) * (rows / 64.0) * (chunk / 16.0) * src_scale
    return max(0.0, raw - weight_dma_us) if weight_dma_us > 0.0 else raw


def custom_broadcast_ring_us(
    m: Machine,
    ring_size: int,
    rows: int,
    *,
    source_slices: int = 8,
    pre_copy_bytes: int = 0,
) -> CustomBroadcastRingCost:
    """Price SwitchConfig CustomBroadcast by ring hop diameter (ring=256 vs intra-PE ring=32)."""
    require_nonneg(ring_size - 1, rows - 1, source_slices - 1, pre_copy_bytes)
    b_sc = m.broadcast_tick_us / 0.001
    d_sc = 0.180 / m.sram_tdma_tbps
    switch_u = (0.101 + 0.01123 * ring_size) * (rows / 8.0) * b_sc
    pre_u = (pre_copy_bytes / (180.0 * 1000.0)) * d_sc
    return CustomBroadcastRingCost(switch_u, pre_u, switch_u + pre_u, ring_size <= 32)


def contraction_routing_cost(
    m: Machine,
    inp: int,
    out: int,
    parts: int,
    blocks: int,
    passes: int,
    routing: RoutingMode,
    *,
    rows: int = 64,
    dtype_bytes: int = 2,
) -> ContractionRoutingCost:
    """Price DM-resident linear projection under Replicated, Ring, Chunk, or Transposed routing."""
    require_nonneg(inp - 1, out - 1, parts - 1, blocks - 1, passes - 1, rows - 1, dtype_bytes - 1)
    if routing == "Ring" and inp > RING_MAX_IN:
        return ContractionRoutingCost(0.0, float("inf"), 0.0, float("inf"), False)
    act_b, wt_b = rows * inp * dtype_bytes, inp * out * dtype_bytes
    chunk, cs = max(1, inp // parts), spread_chunk(inp)
    src_sl = max(1, inp // cs)
    active_sl = min(256, parts * blocks)
    wt_us = gather(m, wt_b)
    mac_us = (rows * inp * out) / (
        m.macs_per_pe_us * m.engines * (active_sl / 256.0)
    ) + passes * m.tu_start_us
    k_red = (
        0.0
        if parts <= 1
        else passes * (m.tu_start_us + 0.12 * parts * (m.broadcast_tick_us / 0.001))
    )
    if routing == "Ring":
        ring_us = ring_broadcast_us(m, chunk, rows=rows, source_slices=src_sl)
        pass_us = (passes - 1) * 18.0 * (m.sync_us / 0.75)
        comp = max(wt_us, mac_us, ring_us) + k_red + pass_us
        return ContractionRoutingCost(0.0, ring_us, comp, comp, True)
    if routing == "Chunk":
        ring_us = ring_broadcast_us(m, chunk, rows=rows, source_slices=src_sl)
        comp = max(wt_us, mac_us, ring_us) + k_red
        return ContractionRoutingCost(0.0, ring_us, comp, comp, True)
    fan_us = (
        dm_to_dm_fanout_us(m, act_b, blocks, chunk_spread=cs, source_slices=src_sl)
        if routing == "Replicated"
        else 0.0
    )
    half_pass_us = 22.0 * passes * max(0.0, 1.0 - active_sl / 256.0)
    pass_us = ((passes - 1) * 5.0 if inp <= RING_MAX_IN else (passes - 1) * 20.0 + half_pass_us) * (
        m.sync_us / 0.75
    )
    comp = max(wt_us, mac_us) + k_red + pass_us
    return ContractionRoutingCost(fan_us, 0.0, comp, fan_us + comp, True)


def contiguous_dma_us(m: Machine, nbytes: int, *, active_slices: int = 256) -> float:
    """Price contiguous HBM<->DM DMA (~775 GB/s + 0.50 us launch, zero indirect gather hold)."""
    require_nonneg(nbytes, active_slices - 1)
    if nbytes == 0:
        return 0.0
    sl_frac = min(1.0, active_slices / 256.0)
    tbps = 0.775 * (m.gather_tbps / 1.005) * sl_frac
    return m.store_launch_us + nbytes / (tbps * 1e6)


def packets_fp8_hbm_read_us(
    m: Machine,
    total_bytes: int,
    burst_bytes: int,
    *,
    aligned_256b: bool | None = None,
    active_slices: int | None = None,
    static_us: float = 0.0,
) -> float:
    """Price Packets FP8 HBM->DM reads with 256-B alignment and optional active-slice scaling."""
    require_nonneg(total_bytes, burst_bytes - 1, static_us)
    if active_slices is not None:
        require_nonneg(active_slices - 1)
    if total_bytes == 0:
        return 0.0
    is_aligned = (
        burst_bytes >= 256 and burst_bytes % 256 == 0 if aligned_256b is None else aligned_256b
    )
    if active_slices is not None:
        sl_frac = min(1.0, active_slices / m.slices_per_chip)
        base_gbps = 352.3 + 381.7 * sl_frac
        if not is_aligned:
            base_gbps *= 408.0 / 602.0
    else:
        base_gbps = 602.0 if is_aligned else 408.0
    gbps = base_gbps * (m.gather_tbps / 1.005)
    return max(static_us, total_bytes / (gbps * 1000.0))


def main_tdma_dm_contention_us(
    m: Machine, isolated_main_us: float, concurrent_dma_us: float
) -> MainTdmaContentionCost:
    """Price Main DM-port contention stretch (~1.34-1.39x) when overlapping TDMA DM writes."""
    require_nonneg(isolated_main_us, concurrent_dma_us)
    main_scale = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    dma_scale = 1.005 / m.gather_tbps
    base_main = isolated_main_us * main_scale
    dma_scaled = concurrent_dma_us * dma_scale
    if isolated_main_us == 0.0 or concurrent_dma_us == 0.0:
        wall = max(base_main, dma_scaled)
        return MainTdmaContentionCost(base_main, wall, 0.0, 1.0)
    overlap_dma = min(concurrent_dma_us, 1.45 * isolated_main_us)
    stretch = 0.268 * overlap_dma * dma_scale
    stretched = base_main + stretch
    wall = max(stretched, dma_scaled)
    hidden = max(0.0, dma_scaled - (wall - base_main))
    return MainTdmaContentionCost(stretched, wall, hidden, stretched / base_main)


def w8a8_main_tdma_stretch_us(
    m: Machine,
    isolated_main_us: float,
    *,
    concurrent_wt_dma: bool = False,
    concurrent_store_dma: bool = False,
    concurrent_dma_us: float = 0.0,
) -> MainTdmaContentionCost:
    """Price W8A8 FP8 Main stretch under concurrent weight DMA (1.67x) and store+weight (1.94x)."""
    require_nonneg(isolated_main_us, concurrent_dma_us)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 1.005 / m.gather_tbps
    s_sc = 1.40 / m.stream_tbps
    base_main = isolated_main_us * m_sc
    dma_scaled = concurrent_dma_us * d_sc
    if isolated_main_us == 0.0:
        return MainTdmaContentionCost(0.0, dma_scaled, 0.0, 1.0)
    wt_pen = (0.67 * isolated_main_us * d_sc) if concurrent_wt_dma else 0.0
    st_pen = (0.27 * isolated_main_us * s_sc) if concurrent_store_dma else 0.0
    stretched = base_main + wt_pen + st_pen
    wall = max(stretched, dma_scaled)
    hidden = max(0.0, dma_scaled - (wall - base_main))
    return MainTdmaContentionCost(stretched, wall, hidden, stretched / base_main)


def burstdm_hbm_store_us(
    m: Machine,
    pass_bytes: int,
    burst_bytes: int,
    *,
    dm_stage_us: float = 0.0,
    static_us: float = 0.0,
) -> float:
    """Price 256-B aligned BurstDm HBM store (430-810 GB/s) plus optional DM-to-DM staging."""
    require_nonneg(pass_bytes, burst_bytes - 1, dm_stage_us, static_us)
    if pass_bytes == 0:
        return 0.0
    base_gbps = 810.0 if burst_bytes % 1024 == 0 else (650.0 if burst_bytes <= 2048 else 430.0)
    gbps = base_gbps * (m.stream_tbps / 1.40)
    hbm_us = max(m.store_launch_us, pass_bytes / (gbps * 1000.0))
    stage_us = dm_stage_us * (0.180 / m.sram_tdma_tbps)
    return max(static_us, stage_us + hbm_us)


def pcie_hbm_broadcast_us(
    m: Machine, payload_bytes: int, *, chips: int = 2, static_us: float = 0.0
) -> float:
    """Price multi-chip PCIe HBM broadcast/gather (~36.5 GB/s per 1.28 MiB on 2 chips)."""
    require_nonneg(payload_bytes, chips - 1, static_us)
    if payload_bytes == 0 or chips < 2:
        return 0.0
    gbps = 36.5 * (m.pcie_upstream_gbps / 45.90)
    return max(static_us, payload_bytes / (gbps * 1000.0))
