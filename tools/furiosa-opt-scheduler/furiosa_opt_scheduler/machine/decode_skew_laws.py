"""Layer-1 TP2 small-batch decode, gather-drain/Split-K, 8x StoS, and Passes==2 laws."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

TP2_AR_1HOP_BF16_US: Final[float] = 2.90
TP2_AR_FP32_DOUBLING_US: Final[float] = 23.60
TP2_FUSED_AR_NORM_2X_US: Final[float] = 23.60
TP2_UNFUSED_AR_NORM_2X_US: Final[float] = 48.20
TP2_SMALL_RMSNORM_2X_US: Final[float] = 12.00
TP2_GENERIC_RMSNORM_2X_US: Final[float] = 90.00
TP2_PREFILL_SHARED_H0_US: Final[float] = 75_092.0
TP2_PREFILL_SHARED_SLOPE_PER_L_1K_US: Final[float] = 372.06
TP2_PREFILL_BASE_H0_US: Final[float] = 85_270.0
TP2_PREFILL_BASE_SLOPE_PER_L_1K_US: Final[float] = 849.85

LSE_UNCONTENDED_US: Final[float] = 0.40
SPLITK_WINQUAD4_US_PER_WIN: Final[float] = 14.20
SPLITK_WINPAIR2_US_PER_WIN: Final[float] = 24.00
SPLITK_SERIAL_US_PER_WIN: Final[float] = 42.60

DIRECT_P32_HBM_LINEAR_US: Final[float] = 2.28
DIRECT_STRIDED_HBM_LINEAR_US: Final[float] = 6.78
STOS_32_TO_256_8X_LINEAR_US: Final[float] = 27.26
SWIGLU_ALIGNED_4352B_US: Final[float] = 6.00
SWIGLU_UNALIGNED_2176B_STORE_US: Final[float] = 17.47
PASSES2_R1024_LAYER_US: Final[float] = 1_900.91

Tp2Workload = Literal["decode", "prefill"]
InDmLoadMode = Literal["direct_p32", "direct_strided", "stos_32_to_256_8x"]


class Tp2DecodeCost(NamedTuple):
    chip_once_ar_us: float
    ar_norm_layer_us: float
    rms_norm_2x_layer_us: float
    uses_zero_cycle_lut: bool
    total_us: float


class GatherDrainSplitKCost(NamedTuple):
    lse_stretch_us: float
    lse_total_us: float
    tile_us: float
    defer_load_packed_harmful: bool
    kv_us_per_win: float
    total_us: float


class Stos8xPasses2Cost(NamedTuple):
    in_dm_linear_us: float
    swiglu_aligned_256b: bool
    swiglu_store_us: float
    passes2_tdma_invariant: bool
    passes2_reorder_delta_us: float
    r1024_layer_us: float
    step_64l_us: float


def tp2_small_batch_collective_and_items_us(
    m: Machine,
    *,
    workload: Tp2Workload = "decode",
    live_rows: int = 1,
    context_len: int = 1_536,
    use_1hop_bf16_reduce: bool = True,
    use_fused_ar_norm: bool = True,
    use_small_rms_norm: bool = True,
    use_paged_items_lut: bool = True,
    use_c0_dp_small: bool = True,
    layers: int = 40,
) -> Tp2DecodeCost:
    """Price 2-chip TP2 1-hop BF16 DM-to-DM reduce, SmallRmsNorm, C0Dp, and FP8-KV PagedItems."""
    require_nonneg(live_rows - 1, context_len, layers - 1)
    d_sc, mc_sc = 1.005 / m.gather_tbps, m.multi_chip_sync_us / 12.0
    ar_u = (TP2_AR_1HOP_BF16_US if use_1hop_bf16_reduce else TP2_AR_FP32_DOUBLING_US) * mc_sc
    ar_n = TP2_FUSED_AR_NORM_2X_US if use_fused_ar_norm else TP2_UNFUSED_AR_NORM_2X_US
    ar_norm_u = ar_n * mc_sc
    rms_u = (TP2_SMALL_RMSNORM_2X_US if use_small_rms_norm else TP2_GENERIC_RMSNORM_2X_US) * d_sc
    l_sc = layers / 40.0
    match workload:
        case "prefill":
            pfx_k = context_len / 1_024.0
            if use_paged_items_lut:
                tot_u = (
                    TP2_PREFILL_SHARED_H0_US + layers * TP2_PREFILL_SHARED_SLOPE_PER_L_1K_US * pfx_k
                ) * d_sc
            else:
                tot_u = (
                    TP2_PREFILL_BASE_H0_US + layers * TP2_PREFILL_BASE_SLOPE_PER_L_1K_US * pfx_k
                ) * d_sc
        case "decode":
            ctx_k = context_len / 1_024.0
            if not use_paged_items_lut:
                if live_rows <= 8:
                    tot_u = (29_515.0 + 16_990.0 * ctx_k + 30.0 * (live_rows - 1)) * l_sc * d_sc
                else:
                    base_15 = 35_600.0 + 120.0 * live_rows
                    slope_k = 6_724.0 + 39.6 * max(0, live_rows - 32)
                    tot_u = (base_15 + slope_k * max(0.0, ctx_k - 1.5)) * l_sc * d_sc
            elif live_rows <= 8:
                if use_c0_dp_small and use_fused_ar_norm:
                    tot_u = (7_840.0 + 66.7 * ctx_k + 63.4 * (live_rows - 1)) * l_sc * d_sc
                else:
                    tot_u = (9_075.0 + 62.9 * ctx_k + 63.4 * (live_rows - 1)) * l_sc * d_sc
            else:
                base_15 = (
                    8_018.0 + 151.625 * live_rows
                    if live_rows <= 64
                    else 19_970.0 + 89.109375 * live_rows
                )
                kv_extra = 56.71 * live_rows * max(0.0, ctx_k - 1.5)
                tot_u = (base_15 + kv_extra) * l_sc * d_sc
            if not use_1hop_bf16_reduce and use_paged_items_lut:
                tot_u += layers * 2.0 * (TP2_AR_FP32_DOUBLING_US - TP2_AR_1HOP_BF16_US) * mc_sc
            if not use_small_rms_norm and use_paged_items_lut:
                tot_u += layers * (TP2_GENERIC_RMSNORM_2X_US - TP2_SMALL_RMSNORM_2X_US) * d_sc
        case unreachable:
            assert_never(unreachable)
    return Tp2DecodeCost(ar_u, ar_norm_u, rms_u, use_paged_items_lut, tot_u)


def fixed_schedule_gather_drain_and_splitk_us(
    m: Machine,
    *,
    gather_plus_bias_us: float = 61.41,
    qk_softmax_prefix_us: float = 20.30,
    weighted_sum_us: float = 12.0,
    fold_us: float = 2.0,
    sub_stovrf_present: bool = False,
    defer_load_packed: bool = False,
    order_source_graph: bool = True,
    live_rows: int = 128,
    rest_windows: int = 7,
    win_slot: int = 1,
    layers: int = 64,
) -> GatherDrainSplitKCost:
    """Price fixed-schedule Main-vs-gather drain barrier (refuting Sub::StoVrf) and Split-K GQA."""
    require_nonneg(gather_plus_bias_us, qk_softmax_prefix_us, weighted_sum_us, fold_us)
    require_nonneg(live_rows - 1, rest_windows, win_slot - 1, layers - 1)
    del sub_stovrf_present  # Drain barrier is identical with zero Sub::StoVrf spans.
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc = m.sync_us / 0.75
    dma_u, pre_u = gather_plus_bias_us * d_sc, qk_softmax_prefix_us * m_sc
    tail_u = (weighted_sum_us + fold_us) * m_sc
    lse_stretch = max(0.0, dma_u - pre_u) if order_source_graph else 0.0
    lse_tot = LSE_UNCONTENDED_US * m_sc + lse_stretch
    if order_source_graph and defer_load_packed:
        tile_u = pre_u + dma_u + tail_u + m.core_sync_us
    else:
        tile_u = max(dma_u, pre_u) + tail_u
    eff_slot = min(4, max(1, win_slot))
    if eff_slot >= 4:
        kv_win_u = SPLITK_WINQUAD4_US_PER_WIN * d_sc
    elif eff_slot >= 2:
        kv_win_u = SPLITK_WINPAIR2_US_PER_WIN * d_sc
    else:
        kv_win_u = SPLITK_SERIAL_US_PER_WIN * d_sc
    l_sc = layers / 64.0
    if live_rows <= 8 and rest_windows >= 1:
        non_kv_u = (18_380.0 if eff_slot >= 2 else 23_070.0) * d_sc
        tot_u = (non_kv_u + 16.0 * max(1, rest_windows - 1) * kv_win_u) * l_sc
    else:
        per_win = (3_489.8 if (order_source_graph and defer_load_packed) else 3_161.0) * d_sc
        def_fix = (238.0 * s_sc) if (order_source_graph and defer_load_packed) else 0.0
        tot_u = (46_990.0 * d_sc + rest_windows * per_win + def_fix) * l_sc
    return GatherDrainSplitKCost(lse_stretch, lse_tot, tile_u, order_source_graph, kv_win_u, tot_u)


def broadcast_stos_8x_and_passes2_invariance_us(
    m: Machine,
    *,
    in_dm_mode: InDmLoadMode = "direct_p32",
    swiglu_slice_bytes: int = 4_352,
    use_1hop_ar_norm: bool = True,
    passes: int = 2,
    reorder_store_half_before_slab1: bool = False,
    live_rows: int = 1,
    layers: int = 64,
) -> Stos8xPasses2Cost:
    """Price 32->256 8x StoS bank serialization, 256B SwiGlu alignment, and Passes==2 invariance."""
    require_nonneg(swiglu_slice_bytes - 1, passes - 1, live_rows - 1, layers - 1)
    d_sc, mc_sc = 1.005 / m.gather_tbps, m.multi_chip_sync_us / 12.0
    match in_dm_mode:
        case "direct_p32":
            in_dm_u = DIRECT_P32_HBM_LINEAR_US * d_sc
        case "direct_strided":
            in_dm_u = DIRECT_STRIDED_HBM_LINEAR_US * d_sc
        case "stos_32_to_256_8x":
            in_dm_u = STOS_32_TO_256_8X_LINEAR_US * d_sc
        case unreachable:
            assert_never(unreachable)
    aligned = (swiglu_slice_bytes % 256) == 0
    swiglu_u = (SWIGLU_ALIGNED_4352B_US if aligned else SWIGLU_UNALIGNED_2176B_STORE_US) * d_sc
    inv = passes == 2
    reord_delta = 0.0 if inv else (-18.5 * d_sc if reorder_store_half_before_slab1 else 0.0)
    r1024_u = PASSES2_R1024_LAYER_US * d_sc + reord_delta
    l_sc = layers / 64.0
    base_64l = (18_601.14 if live_rows <= 1 else 18_349.36) * d_sc
    if in_dm_mode == "stos_32_to_256_8x":
        step_u = (base_64l + 9_371.46 * d_sc) * l_sc
    elif in_dm_mode == "direct_strided" or not aligned or not use_1hop_ar_norm:
        extra_sw = 0.0 if aligned else 1_116.16 * d_sc
        extra_ar = 0.0 if use_1hop_ar_norm else 1_574.40 * mc_sc
        extra_dm = 2_042.71 * d_sc if in_dm_mode == "direct_strided" else 0.0
        step_u = (base_64l + extra_sw + extra_ar + extra_dm) * l_sc
    else:
        step_u = base_64l * l_sc
    return Stos8xPasses2Cost(in_dm_u, aligned, swiglu_u, inv, reord_delta, r1024_u, step_u)
