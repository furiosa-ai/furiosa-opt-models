"""Batched TU dispatch, inner-pad burst cliffs, source-order stalls, and build-profile gates."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

VRF_PER_SLICE_LIMIT_BYTES: Final[int] = 8_192
SUB_US_BACKPRESSURE_THRESHOLD: Final[int] = 4
FIRST4_DOWN_CALL_US: Final[float] = 0.628
BACKPRESSURE_DOWN_CALL_US: Final[float] = 2.1745
PINGPONG_DM_PORT_STALL_US: Final[float] = 0.96
SHARED_BATCH_DOWN_SUB_US: Final[float] = 0.412
SHARED_BATCH_DOWN_MAIN_US: Final[float] = 1.816
GROUP_BATCH_DOWN_SUB_US: Final[float] = 0.410
GROUP_BATCH_DOWN_MAIN_US: Final[float] = 2.120
SEQ_GU_8X_US: Final[float] = 14.50
PINGPONG_GU_8X_US: Final[float] = 12.33
SHARED_BATCH_GU_SUB_US: Final[float] = 0.411
SHARED_BATCH_GU_MAIN_US: Final[float] = 1.608
GROUP_BATCH_GU_SUB_US: Final[float] = 0.410
GROUP_BATCH_GU_MAIN_US: Final[float] = 1.590
EPILOGUE_BASE_US: Final[float] = 0.33
EPILOGUE_SLOPE_8SL_US: Final[float] = 5.04
QUANT_SHADOW_GAP_US: Final[float] = 3.11
FANIN_256_I32_US: Final[float] = 19.02
FANIN_256_F32_US: Final[float] = 28.72
FANIN_CONTIG_STORE_US: Final[float] = 2.11
DIRECT_256_64B_HBM_US: Final[float] = 47.55
INNER_PAD_128SL_US: Final[float] = 43.65
INNER_PAD_1SL_2K_US: Final[float] = 27.92
DM_128_TO_256_XPOSE_US: Final[float] = 46.4
STRIDED_32B_NARROW_K_US: Final[float] = 24.5
KBLOCKED_QUANT_SAVED_US: Final[float] = 16.0
DOUBLE_BUF_CLAMP_RELOAD_US: Final[float] = 23.0
MACRO_CLOSURE_BYTES_PER_SITE: Final[float] = 35_456.0 / 26.0

BatchTuMode = Literal["sequential_8x", "pingpong_8x", "batched_shared", "batched_group"]
ContractionKind = Literal["down_w8a16", "gate_up_w8a8"]
BurstCliffMode = Literal[
    "dense",
    "inner_pad_1of2",
    "fanin_256_to_1",
    "direct_256_64b_hbm",
    "indexed_gather_64b",
    "indexed_gather_512b",
    "strided_bf16_narrow_k",
    "dm_128_to_256_transpose",
    "kblocked_quant_producer",
    "double_buf_exact",
    "double_buf_clamped_reload",
]


class BatchedTuCost(NamedTuple):
    contraction_us: float
    epilogue_us: float
    quant_exposed_us: float
    switch_boundary_us: float
    gather_scatter_us: float
    trf_fits_batch: bool
    vrf_feasible: bool
    total_us: float


class InnerPadBurstCost(NamedTuple):
    transfer_us: float
    sub_unpack_us: float
    effective_run_bytes: int
    avoid_staging: bool
    total_us: float


class SourceOrderBarrierCost(NamedTuple):
    sub_after_dma_stall_us: float
    loop_if_drain_us: float
    total_stall_us: float
    total_us: float


class ProfileGateCodeSizeCost(NamedTuple):
    applied_savings_us: float
    effective_step_us: float
    code_bytes: int
    delta_code_bytes: int
    exceeds_code_gate: bool


def batched_tu_contraction_us(
    m: Machine,
    mode: BatchTuMode,
    *,
    op_kind: ContractionKind = "down_w8a16",
    calls: int = 8,
    groups: int = 1,
    wave: int = 8,
    k_slice_bytes: int = 32,
    epilogue_slices: int = 64,
    quantize_overlapped: bool = True,
    vrf_per_slice_bytes: int = 4_096,
    per_group_us: float = 0.0,
    rows: int = 256,
    expert_switches: int = 0,
    include_gather_scatter: bool = False,
    base_prefix_us: float = 0.0,
) -> BatchedTuCost:
    """Price batched vs sequential sub-us TU contractions, epilogue width, and switch overhead."""
    require_nonneg(
        calls - 1,
        groups - 1,
        wave - 1,
        k_slice_bytes,
        epilogue_slices - 1,
        vrf_per_slice_bytes,
        per_group_us,
        rows - 1,
        expert_switches,
        base_prefix_us,
    )
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 1.005 / m.gather_tbps
    match (op_kind, mode):
        case ("down_w8a16", "sequential_8x"):
            c_raw = (
                min(calls, SUB_US_BACKPRESSURE_THRESHOLD) * FIRST4_DOWN_CALL_US
                + max(0, calls - SUB_US_BACKPRESSURE_THRESHOLD) * BACKPRESSURE_DOWN_CALL_US
            )
        case ("down_w8a16", "pingpong_8x"):
            c_raw = (
                min(calls, SUB_US_BACKPRESSURE_THRESHOLD) * FIRST4_DOWN_CALL_US
                + max(0, calls - SUB_US_BACKPRESSURE_THRESHOLD) * BACKPRESSURE_DOWN_CALL_US
                + PINGPONG_DM_PORT_STALL_US
            )
        case ("down_w8a16", "batched_shared"):
            c_raw = SHARED_BATCH_DOWN_SUB_US + SHARED_BATCH_DOWN_MAIN_US
        case ("down_w8a16", "batched_group"):
            c_raw = GROUP_BATCH_DOWN_SUB_US + GROUP_BATCH_DOWN_MAIN_US
        case ("gate_up_w8a8", "sequential_8x"):
            c_raw = SEQ_GU_8X_US * (calls / 8.0)
        case ("gate_up_w8a8", "pingpong_8x"):
            c_raw = PINGPONG_GU_8X_US * (calls / 8.0)
        case ("gate_up_w8a8", "batched_shared"):
            c_raw = SHARED_BATCH_GU_SUB_US + SHARED_BATCH_GU_MAIN_US
        case ("gate_up_w8a8", "batched_group"):
            c_raw = GROUP_BATCH_GU_SUB_US + GROUP_BATCH_GU_MAIN_US
        case unreachable:
            assert_never(unreachable)
    c_u = c_raw * m_sc
    epi_u = (EPILOGUE_BASE_US + EPILOGUE_SLOPE_8SL_US * (8.0 / epilogue_slices)) * m_sc
    q_u = 0.0 if quantize_overlapped else QUANT_SHADOW_GAP_US * m_sc
    sw_u = expert_switches * 9.7 * (rows / 256.0) * d_sc
    gs_u = (47.6 + 4.4 * max(0.0, (rows - 256.0) / 256.0)) * d_sc if include_gather_scatter else 0.0
    trf_ok = (groups * wave * k_slice_bytes) <= m.trf_half_kib * 1024
    vrf_ok = vrf_per_slice_bytes < VRF_PER_SLICE_LIMIT_BYTES
    body_u = groups * per_group_us * d_sc if per_group_us > 0.0 else groups * (c_u + q_u)
    tot_u = base_prefix_us * d_sc + body_u + sw_u + gs_u
    return BatchedTuCost(c_u, epi_u, q_u, sw_u, gs_u, trf_ok, vrf_ok, tot_u)


def inner_pad_burst_cliff_us(
    m: Machine,
    mode: BurstCliffMode,
    *,
    slices: int = 128,
    bytes_per_slice: int = 256,
    tensors: int = 1,
    blocks: int = 1,
    base_layer_us: float = 0.0,
) -> InnerPadBurstCost:
    """Price inner 1#2 burst fragmentation, 256->1 fan-in, narrow-K staging, and reload cliffs."""
    require_nonneg(slices - 1, bytes_per_slice - 1, tensors - 1, blocks - 1, base_layer_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, 0.180 / m.sram_tdma_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    sub_u, run_b, avoid = 0.0, bytes_per_slice, False
    match mode:
        case "dense":
            x_u = (
                0.5 * (bytes_per_slice / 2048.0) * d_sc
                if slices == 1
                else tensors * (0.5 + 1.5 * (slices / 128.0)) * (bytes_per_slice / 256.0) * d_sc
            )
        case "inner_pad_1of2":
            run_b, avoid = 4, True
            if slices == 1:
                x_u = INNER_PAD_1SL_2K_US * (bytes_per_slice / 2048.0) * d_sc
            else:
                ov = 1.0 if tensors == 1 else (0.96 if slices <= 64 else 0.925)
                per_t = (2.5 + 41.15 * (slices / 128.0)) * (bytes_per_slice / 256.0)
                x_u = tensors * per_t * ov * d_sc
        case "fanin_256_to_1":
            avoid = True
            fan_u = FANIN_256_I32_US if tensors == 1 else (FANIN_256_I32_US + FANIN_256_F32_US)
            x_u = (fan_u + (FANIN_CONTIG_STORE_US if tensors > 1 else 0.0)) * s_sc
        case "direct_256_64b_hbm":
            x_u = DIRECT_256_64B_HBM_US * (tensors / 2.0) * d_sc
        case "indexed_gather_64b":
            run_b, x_u = 64, 9.85 * blocks * d_sc
        case "indexed_gather_512b":
            run_b, x_u, sub_u = 512, 3.38 * blocks * d_sc, 1.70 * blocks * m_sc
        case "strided_bf16_narrow_k":
            run_b, x_u = 32, STRIDED_32B_NARROW_K_US * blocks * d_sc
        case "dm_128_to_256_transpose":
            avoid, x_u = True, DM_128_TO_256_XPOSE_US * blocks * s_sc
        case "kblocked_quant_producer":
            run_b, x_u = 2048, (STRIDED_32B_NARROW_K_US - KBLOCKED_QUANT_SAVED_US) * blocks * d_sc
        case "double_buf_exact":
            x_u = 40.0 * blocks * d_sc
        case "double_buf_clamped_reload":
            avoid, x_u = True, (40.0 + DOUBLE_BUF_CLAMP_RELOAD_US) * blocks * d_sc
        case unreachable:
            assert_never(unreachable)
    return InnerPadBurstCost(x_u, sub_u, run_b, avoid, base_layer_us * d_sc + x_u + sub_u)


def source_order_barrier_us(
    m: Machine,
    rows: int,
    *,
    sub_before_main_after_dma: bool = False,
    loop_interior_if_drain: bool = False,
    base_layer_us: float = 0.0,
) -> SourceOrderBarrierCost:
    """Price source-graph Sub-after-DMA stalls and loop-interior runtime-if DMA drains."""
    require_nonneg(rows - 1, base_layer_us)
    d_sc = 1.005 / m.gather_tbps
    frac = max(0.0, (rows - 256.0) / 256.0)
    sub_st = (49.0 + 45.0 * frac) * d_sc if sub_before_main_after_dma else 0.0
    if_st = (56.0 + 81.0 * frac) * d_sc if loop_interior_if_drain else 0.0
    tot_st = sub_st + if_st
    return SourceOrderBarrierCost(sub_st, if_st, tot_st, base_layer_us * d_sc + tot_st)


def feature_gate_and_macro_codesize_us(
    m: Machine,
    base_step_us: float,
    *,
    cfg_gate_enabled: bool = True,
    profile_overhead_us: float = 0.0,
    gated_opt_savings_us: float = 0.0,
    base_code_bytes: int = 2_439_648,
    code_gate_bytes: int = 2_460_000,
    macro_call_sites: int = 26,
    runtime_closure_in_macro: bool = False,
) -> ProfileGateCodeSizeCost:
    """Verify build-profile feature-gate transfer and macro runtime-closure code-size growth."""
    require_nonneg(
        base_step_us,
        profile_overhead_us,
        gated_opt_savings_us,
        base_code_bytes,
        code_gate_bytes,
        macro_call_sites,
    )
    d_sc = 1.005 / m.gather_tbps
    app_sav = gated_opt_savings_us if cfg_gate_enabled else 0.0
    eff_u = (base_step_us + profile_overhead_us - app_sav) * d_sc
    delta_b = (
        round(macro_call_sites * MACRO_CLOSURE_BYTES_PER_SITE) if runtime_closure_in_macro else 0
    )
    tot_b = base_code_bytes + delta_b
    return ProfileGateCodeSizeCost(app_sav * d_sc, eff_u, tot_b, delta_b, tot_b > code_gate_bytes)
