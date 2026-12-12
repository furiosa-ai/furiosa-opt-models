"""Cross-PE DM redistribute, HBM multicast, SRAM contention, gather backpressure, and W8A8 laws."""

from __future__ import annotations

from typing import NamedTuple

from .link_laws import require_nonneg
from .spec import Machine


class DmRedistributeCost(NamedTuple):
    dest_bytes: int
    effective_gbps: float
    latency_us: float
    hbm_multicast_us: float
    prefer_hbm_multicast: bool


class SramContentionCost(NamedTuple):
    stretched_main_us: float
    bounce_copy_us: float
    wall_us: float
    stretch_ratio: float


class GatherBackpressureCost(NamedTuple):
    cp_hold_us: float
    drain_penalty_us: float
    alloc_penalty_us: float
    layer_us: float
    total_us: float


class W8A8MainCost(NamedTuple):
    main_us: float
    exposed_quant_us: float
    total_us: float
    bf16_speedup: float


class KeptDmCommitCost(NamedTuple):
    store_us: float
    redistribute_us: float
    net_delta_us: float
    total_us: float
    kept_dm: bool


class StackedMoeWindowCost(NamedTuple):
    router_us: float
    compaction_us: float
    experts_us: float
    total_us: float


def hbm_multicast_load_us(
    m: Machine,
    src_bytes: int,
    fanout: int = 1,
    *,
    clusters: int = 2,
    run_bytes: int | None = None,
    static_us: float = 0.0,
) -> float:
    """Price direct HBM->DM hardware multicast/broadcast load across fanout and cluster counts."""
    require_nonneg(src_bytes, fanout - 1, clusters - 1, static_us)
    if run_bytes is not None:
        require_nonneg(run_bytes - 1)
    if src_bytes == 0:
        return 0.0
    if fanout == 1:
        raw = m.store_launch_us + src_bytes / (m.burst_tbps * 1e6)
    elif fanout < 16:
        eff_bytes = src_bytes * (1.0 + m.burst_fanout_slope * (fanout - 1)) * clusters
        raw = eff_bytes / (1.04 * m.burst_tbps * 1e6)
    elif run_bytes is not None and run_bytes >= 256:
        gbps = 336.75 * clusters * (m.burst_tbps / 0.512)
        raw = m.broadcast_load_start_us + (src_bytes * fanout) / (gbps * 1000.0)
    else:
        bcast_setup = m.tdma_bcast_all_slices_us + (fanout / 16.0 - 1.0) * 1.48 * (
            m.broadcast_load_slice_64k_us / 1.4
        )
        raw = bcast_setup + (src_bytes * fanout) / (400.0 * (m.burst_tbps / 0.512) * 1000.0)
    return max(static_us, raw)


def dm_cross_pe_redistribute_us(
    m: Machine,
    src_bytes: int,
    fanout: int,
    k_slices: int,
    run_bytes: int,
    *,
    clusters: int = 2,
    static_us: float = 0.0,
) -> DmRedistributeCost:
    """Price cross-PE/cross-cluster DM->DM transpose and high-fanout SRAM crossbar redistribute."""
    require_nonneg(src_bytes, fanout - 1, k_slices - 1, run_bytes - 1, clusters - 1, static_us)
    if src_bytes == 0:
        return DmRedistributeCost(0, 0.0, 0.0, 0.0, False)
    dest_bytes = src_bytes * fanout
    if fanout >= 16:
        if run_bytes >= 256:
            gbps = 121.2 * clusters * (m.sram_tdma_tbps / 0.180)
        else:
            active_clusters = 2 if fanout >= 64 else 1
            gbps = 25.5 * active_clusters * (m.sram_tdma_tbps / 0.180)
        raw = dest_bytes / (gbps * 1000.0)
    else:
        dm_scale = m.dm_crosscluster_tbps / 0.160
        wide_bcast = fanout >= 4 and run_bytes >= 256
        bw_gbps = 204.0 if wide_bcast else 260.0
        bw_us = dest_bytes / (bw_gbps * dm_scale * 1000.0)
        if run_bytes < 256:
            arb = 1.34 if (fanout >= 8 or k_slices >= 128) else 1.0
            burst_us = (dest_bytes / run_bytes) * (0.000745 * arb) / dm_scale
        else:
            burst_us = 2.25 * static_us / dm_scale if (wide_bcast and static_us > 0.0) else 0.0
        raw = max(bw_us, burst_us)
    lat = max(static_us, raw)
    hbm_run = run_bytes if (fanout >= 16 and run_bytes >= 256) else None
    hbm_us = hbm_multicast_load_us(m, src_bytes, fanout, clusters=clusters, run_bytes=hbm_run)
    eff_gbps = dest_bytes / (lat * 1000.0) if lat > 0.0 else 0.0
    return DmRedistributeCost(dest_bytes, eff_gbps, lat, hbm_us, hbm_us < lat)


def sram_to_sram_main_contention_us(
    m: Machine,
    isolated_main_us: float,
    sram_transfer_us: float,
    *,
    slice_tile_offset: int = 0,
    bounce_tensor_us: float = 4.97,
) -> SramContentionCost:
    """Price 5-6x Main DM-port throttle under cross-cluster sram->sram and slice_tile(>0) bounce."""
    require_nonneg(isolated_main_us, sram_transfer_us, slice_tile_offset, bounce_tensor_us)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 0.160 / m.dm_crosscluster_tbps
    base_main = isolated_main_us * m_sc
    bounce = (2.0 * bounce_tensor_us * d_sc) if slice_tile_offset > 0 else 0.0
    active_sram = sram_transfer_us * d_sc + bounce
    stretched = (
        base_main + 0.98 * active_sram if (base_main > 0.0 and active_sram > 0.0) else base_main
    )
    wall = max(stretched, active_sram)
    ratio = stretched / base_main if base_main > 0.0 else 1.0
    return SramContentionCost(stretched, bounce, wall, ratio)


def listed_gather_backpressure_us(
    m: Machine,
    base_cp_hold_us: float,
    queued_tdma_ahead_us: float = 0.0,
    *,
    branch_exit_store_drain_us: float = 0.0,
    hoisted_dm_alloc_loss_us: float = 0.0,
    tiles: int = 1,
    layers: int = 1,
    base_us: float = 0.0,
) -> GatherBackpressureCost:
    """Price Listed DmaCommandGather CP-hold backpressure, branch-exit store drain, and DM hoist."""
    require_nonneg(
        base_cp_hold_us,
        queued_tdma_ahead_us,
        branch_exit_store_drain_us,
        hoisted_dm_alloc_loss_us,
        tiles - 1,
        layers - 1,
        base_us,
    )
    g_sc = m.gather_cp_hold_us / 4.0
    d_sc = 1.005 / m.gather_tbps
    cp_hold = base_cp_hold_us * g_sc + queued_tdma_ahead_us * d_sc
    drain = branch_exit_store_drain_us * d_sc
    alloc = hoisted_dm_alloc_loss_us * d_sc
    layer = tiles * cp_hold + drain + alloc
    return GatherBackpressureCost(cp_hold, drain, alloc, layer, base_us * d_sc + layers * layer)


def w8a8_fp8_rowtile_main_us(
    m: Machine,
    rows: int,
    k: int,
    n: int,
    *,
    static_us: float = 0.0,
    quant_overhead_us: float = 0.0,
    pass0_weight_dma_us: float = 0.0,
) -> W8A8MainCost:
    """Price native W8A8 f8e4m3 RowTile Main (~1.93x BF16) with pass-0 dynamic quant overlap."""
    require_nonneg(rows - 1, k - 1, n - 1, static_us, quant_overhead_us, pass0_weight_dma_us)
    macs = rows * k * n
    bf16_us = macs / (m.macs_per_pe_us * m.engines) + 2.0 * m.tu_start_us
    raw_main = macs / (2.0 * m.macs_per_pe_us * m.engines) + 2.0 * m.tu_start_us
    main_us = max(static_us, raw_main)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 1.005 / m.gather_tbps
    exposed_q = max(0.0, quant_overhead_us * m_sc - pass0_weight_dma_us * d_sc)
    tot = main_us + exposed_q
    return W8A8MainCost(main_us, exposed_q, tot, bf16_us / main_us if main_us > 0.0 else 1.0)


def kept_dm_commit_us(
    m: Machine,
    passes: int,
    pass_store_us: float,
    *,
    kept_dm: bool = True,
    consumer_redist_us: float = 0.0,
    peeled_norm_save_us: float = 0.0,
    base_us: float = 0.0,
) -> KeptDmCommitCost:
    """Price direct per-pass KeptDm commit (zero store TDMA) vs per-pass RowDm store TDMA."""
    require_nonneg(passes - 1, pass_store_us, consumer_redist_us, peeled_norm_save_us, base_us)
    s_sc = 1.40 / m.stream_tbps
    d_sc = 0.160 / m.dm_crosscluster_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    alt_store = passes * pass_store_us * s_sc
    store_u = 0.0 if kept_dm else alt_store
    redist_u = consumer_redist_us * d_sc if kept_dm else 0.0
    norm_save = peeled_norm_save_us * m_sc if kept_dm else 0.0
    net_delta = (store_u + redist_u - norm_save) - alt_store
    tot = base_us * s_sc + store_u + redist_u - norm_save
    return KeptDmCommitCost(store_u, redist_u, net_delta, tot, kept_dm)


def softmax_topk_router_us(
    m: Machine,
    rows: int,
    experts: int,
    top_k: int,
    *,
    hidden: int = 2048,
    chips: int = 2,
) -> float:
    """Price MoE SoftmaxTopKRouter: gate projection plus FP32 softmax and top-k selection."""
    require_nonneg(rows - 1, experts - 1, top_k - 1, hidden - 1, chips - 1)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc = m.sync_us / 0.75
    gate_mac = (rows * hidden * experts) / (m.macs_per_pe_us * m.engines)
    gate_dma = (hidden * experts * 2) / (m.gather_tbps * 1e6)
    gate_sync = 20.94 * s_sc * (rows / 256.0) * (experts / 256.0) * (chips / 2.0)
    select_us = (rows / 256.0) * (experts / 256.0) * (5.14 + 3.00 * top_k) * m_sc
    return gate_mac + gate_dma + gate_sync + select_us


def stacked_moe_active_window_us(
    m: Machine,
    active_experts: int,
    waves: int,
    per_expert_us: float,
    *,
    router_us: float = 0.0,
    compaction_per_wave_us: float = 0.0,
    aux_us: float = 0.0,
) -> StackedMoeWindowCost:
    """Price stacked-expert GroupedMoe window by active expert cardinality and wave count."""
    require_nonneg(
        active_experts, waves - 1, per_expert_us, router_us, compaction_per_wave_us, aux_us
    )
    d_sc = 1.005 / m.gather_tbps
    s_sc = m.sync_us / 0.75
    r_u = router_us * s_sc
    c_u = waves * compaction_per_wave_us * s_sc
    e_u = active_experts * waves * per_expert_us * d_sc
    a_u = aux_us * d_sc
    return StackedMoeWindowCost(r_u, c_u, e_u, r_u + c_u + e_u + a_u)
