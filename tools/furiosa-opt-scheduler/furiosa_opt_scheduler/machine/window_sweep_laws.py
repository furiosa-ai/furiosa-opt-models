"""Per-PE TDMA fanout occupancy, multi-pass staging, windowed sweep, and C0 shard-reduce laws."""

from __future__ import annotations

import math
from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

FANOUT_BASE_GIBS: Final[float] = 24.0
FANOUT_PE_EXP: Final[float] = 0.38
FANOUT_OVERHEAD_US: Final[float] = 12.0
RING_INPUT_MAX_DIM: Final[int] = 4_096
ADAPTIVE_MOD_ALU_US: Final[float] = 6.5
ADAPTIVE_MOD_SYNC_US: Final[float] = 1.375
XPE_MCAST_160_US: Final[float] = 420.8
XPE_MCAST_224_US: Final[float] = 134.01
WIN_PREFIX_DMA_256_US: Final[float] = 612.26
WIN_PREFIX_MAIN_256_US: Final[float] = 281.74
WIN_PREFIX_SYNC_256_US: Final[float] = 8.30
WIN_PREFIX_AUX_256_US: Final[float] = 21.88
NARROW_WIN_DMA_US: Final[float] = 14.98
NARROW_WIN_MAIN_US: Final[float] = 15.63
NARROW_WIN_SYNC_US: Final[float] = 0.13
NARROW_LEAF_WIN_US: Final[float] = 6.7
SHARD_FUSED_MAX_BYTES: Final[int] = 131_072
SHARD_SAVE_LOW_US: Final[float] = 5.60
SHARD_SAVE_HIGH_US: Final[float] = 7.05
SHARD_OVER_LIMIT_PEN_US: Final[float] = 1.39
FULL_CHIP_HBM3_GBPS: Final[float] = 1_212.7
C0_8_LINEAR_US: Final[float] = 11.24
C0_32_LINEAR_US: Final[float] = 16.37
C0_ACCUM_8PE_US: Final[float] = 0.78
C0_ACCUM_16SL_US: Final[float] = 7.65
C0_ROUND_8PE_US: Final[float] = 0.24
FALLBACK_128_B1_US: Final[float] = 63.322
FALLBACK_128_B64_US: Final[float] = 33.333

RoutingKind = Literal["ring", "replicated"]
WindowSweepMode = Literal[
    "shared_prefix_per_row",
    "shared_prefix_fused",
    "narrow_rolled_pass8",
    "narrow_overlapped_leaf",
    "static_envelope_256",
]


class TdmaFanoutCost(NamedTuple):
    src_slices: int
    active_pes: int
    bw_gibs: float
    fanout_us: float
    staging_us: float
    conditioning_us: float
    ring_eligible: bool
    total_us: float


class WindowSweepCost(NamedTuple):
    per_window_dma_us: float
    per_window_main_us: float
    per_window_wall_us: float
    windows_total_us: float
    vrf_live_range_safe: bool
    total_us: float


class ShardC0EnvelopeCost(NamedTuple):
    prefer_fused_shard: bool
    shard_delta_us: float
    effective_c0: int
    linear_c0_us: float
    epilogue_op_us: float
    epilogue_saved_us: float
    hbm_roundtrip_floor_us: float
    fallback_penalty_us: float
    total_us: float


def tdma_replicated_fanout_us(
    m: Machine,
    input_dim: int,
    chunk: int,
    fanout_mib: float,
    *,
    routing: RoutingKind = "replicated",
    fanout_ops: int = 1,
    passes: int = 1,
    bands: int = 1,
    slab_outer: bool = False,
    xpe_stage_us: float = 0.0,
    conditioning_sites: int = 0,
    base_block_us: float = 0.0,
) -> TdmaFanoutCost:
    """Price per-PE TDMA DM->DM fanout in binary GiB/s, slab-outer staging, and mod ALU."""
    require_nonneg(input_dim - 1, chunk - 1, fanout_mib, fanout_ops, passes - 1, bands - 1)
    require_nonneg(xpe_stage_us, conditioning_sites, base_block_us)
    src_sl = math.ceil(input_dim / chunk)
    act_pes = min(m.engines, max(1, math.ceil(src_sl / 32)))
    d_sc, s_sc = m.sram_tdma_tbps / 0.180, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    bw_gibs = (
        FANOUT_BASE_GIBS
        * min(4.0, max(1.0, chunk / 16.0))
        * ((act_pes / float(m.engines)) ** FANOUT_PE_EXP)
        * d_sc
    )
    match routing:
        case "ring":
            fan_u, stage_u = 0.0, 0.0
        case "replicated":
            single = (FANOUT_OVERHEAD_US / d_sc + fanout_mib * 1e3 / bw_gibs) if fanout_mib else 0.0
            fan_u = fanout_ops * single
            trips = passes * bands if slab_outer else bands
            per_st = (
                xpe_stage_us
                if xpe_stage_us > 0.0
                else (XPE_MCAST_160_US if src_sl <= 160 else XPE_MCAST_224_US)
            ) / d_sc
            stage_u = trips * per_st if (bands > 1 or xpe_stage_us > 0.0) else 0.0
        case unreachable:
            assert_never(unreachable)
    cond_u = conditioning_sites * (ADAPTIVE_MOD_ALU_US * m_sc + ADAPTIVE_MOD_SYNC_US * s_sc)
    tot_u = base_block_us * (1.005 / m.gather_tbps) + fan_u + stage_u + cond_u
    return TdmaFanoutCost(
        src_sl, act_pes, bw_gibs, fan_u, stage_u, cond_u, input_dim <= RING_INPUT_MAX_DIM, tot_u
    )


def windowed_prefix_and_narrow_sweep_us(
    m: Machine,
    mode: WindowSweepMode,
    prefix_windows: int,
    *,
    chunk_rows: int = 1,
    vrf_small_consts_live: int = 0,
    vrf_large_reductions: int = 0,
    base_layer_us: float = 0.0,
) -> WindowSweepCost:
    """Price shared-prefix 256x gather, narrow 0%-overlap rolled loop, and VRF live-range."""
    require_nonneg(
        prefix_windows, chunk_rows - 1, vrf_small_consts_live, vrf_large_reductions, base_layer_us
    )
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    cf = chunk_rows / 256.0
    match mode:
        case "shared_prefix_per_row":
            w_dma = WIN_PREFIX_DMA_256_US * cf * d_sc
            w_main = WIN_PREFIX_MAIN_256_US * cf * m_sc
            w_wall = (
                w_dma + w_main + (WIN_PREFIX_SYNC_256_US * s_sc + WIN_PREFIX_AUX_256_US * d_sc) * cf
            )
        case "shared_prefix_fused":
            w_dma, w_main = 3.0 * d_sc, 12.0 * cf * m_sc
            w_wall = w_dma + w_main + 1.5 * s_sc
        case "narrow_rolled_pass8":
            w_dma, w_main = NARROW_WIN_DMA_US * d_sc, NARROW_WIN_MAIN_US * m_sc
            w_wall = w_dma + w_main + NARROW_WIN_SYNC_US * s_sc
        case "narrow_overlapped_leaf":
            w_dma, w_main, w_wall = 4.5 * d_sc, 5.2 * m_sc, NARROW_LEAF_WIN_US * d_sc
        case "static_envelope_256":
            w_dma, w_main = 285.0 * d_sc, 155.0 * m_sc
            w_wall = w_dma + w_main + 13.75 * s_sc
        case unreachable:
            assert_never(unreachable)
    win_tot = prefix_windows * w_wall
    vrf_ok = not (vrf_small_consts_live >= 3 and vrf_large_reductions >= 2)
    return WindowSweepCost(w_dma, w_main, w_wall, win_tot, vrf_ok, base_layer_us * d_sc + win_tot)


def shard_reduce_and_c0_envelope_us(
    m: Machine,
    *,
    passes: int = 1,
    shard_elems: int = 5_120,
    elem_bytes: int = 2,
    fused_shard_reduce: bool = True,
    calls: int = 2,
    c0_rows: int = 8,
    chunked_k: int = 192,
    epilogue_old_us: float = C0_ACCUM_16SL_US,
    epilogue_new_us: float = C0_ACCUM_8PE_US,
    shadow_us: float = 6.7,
    epilogue_iters: int = 0,
    eliminated_hbm_bytes: int = 0,
    adaptive_c0: bool = True,
    layers: int = 1,
    live_rows: int = 1,
    base_step_us: float = 0.0,
) -> ShardC0EnvelopeCost:
    """Price per-shard 128 KiB collective gate, overlapped-tail shadow, HBM floor, C0 fallback."""
    require_nonneg(passes - 1, shard_elems - 1, elem_bytes - 1, calls, c0_rows - 1, chunked_k - 1)
    require_nonneg(
        epilogue_old_us,
        epilogue_new_us,
        shadow_us,
        epilogue_iters,
        eliminated_hbm_bytes,
        layers - 1,
        live_rows - 1,
        base_step_us,
    )
    d_sc, c_sc = 1.005 / m.gather_tbps, m.pcie_bidir_us_per_mib / 39.35
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    sh_b = shard_elems * elem_bytes
    prefer = passes == 1 and sh_b <= SHARD_FUSED_MAX_BYTES
    if not fused_shard_reduce:
        sh_delta = 0.0
    elif prefer:
        f = min(1.0, max(0.0, (sh_b - 10_240.0) / float(SHARD_FUSED_MAX_BYTES - 10_240)))
        sh_delta = (
            -calls * (SHARD_SAVE_LOW_US + (SHARD_SAVE_HIGH_US - SHARD_SAVE_LOW_US) * f) * c_sc
        )
    else:
        sh_delta = calls * SHARD_OVER_LIMIT_PEN_US * layers * d_sc
    eff_c0 = c0_rows if (c0_rows >= 32 or chunked_k % 32 == 0) else 32
    lin_c0 = (C0_8_LINEAR_US if eff_c0 <= 8 else C0_32_LINEAR_US) * d_sc
    epi_op = epilogue_new_us * m_sc
    epi_sav = (
        epilogue_iters
        * (max(0.0, epilogue_old_us - shadow_us) - max(0.0, epilogue_new_us - shadow_us))
        * m_sc
    )
    hbm_fl = (
        (2.0 * eliminated_hbm_bytes) / (FULL_CHIP_HBM3_GBPS * (m.gather_tbps / 1.005) * 1e3)
        if eliminated_hbm_bytes > 0
        else 0.0
    )
    per_l = FALLBACK_128_B1_US if live_rows <= 16 else FALLBACK_128_B64_US
    fb_pen = 0.0 if adaptive_c0 else layers * per_l * d_sc
    tot_u = base_step_us * d_sc + sh_delta - epi_sav - hbm_fl + fb_pen
    return ShardC0EnvelopeCost(
        prefer, sh_delta, eff_c0, lin_c0, epi_op, epi_sav, hbm_fl, fb_pen, tot_u
    )
