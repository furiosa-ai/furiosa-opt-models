"""Layer-1 FP8 DPE output-rate, half-TRF bank, switch ring-hop, and StoS fanout laws."""

from __future__ import annotations

import math
from typing import Final, NamedTuple

from .link_laws import require_nonneg
from .spec import Machine

FP8_DPE_PEAK_MACS_PER_SLICE_CYCLE: Final[float] = 512.0
FP8_DPE_OUTPUT_WIDTH: Final[float] = 8.0
FP8_DPE_K64_REUSE2_STALL_FACTOR: Final[float] = 1.1976
FP8_DPE_K64_PEAK_EFF: Final[float] = 0.985
HALF_TRF_HOLD_EXPOSED_R192_US: Final[float] = 5.97
HALF_TRF_HOLD_EXPOSED_R384_US: Final[float] = 12.62
LAND_GATHER_64B_R192_US: Final[float] = 24.00
LAND_GATHER_64B_R384_US: Final[float] = 57.40
LAND_GATHER_256B_R192_US: Final[float] = 8.86
LAND_GATHER_256B_R384_US: Final[float] = 15.28
RESTORE_GU_GROUP_US: Final[float] = 16.93
RESTORE_DN_GROUP_US: Final[float] = 8.74
PIPESTATE_BUBBLE_R192_US_PER_LAYER: Final[float] = 58.925
PIPESTATE_BUBBLE_R384_US_PER_LAYER: Final[float] = 83.500
PIPESTATE_BASE_40L_FIXED_US: Final[float] = 9_724.0
PIPESTATE_BASE_40L_PER_ROW_US: Final[float] = 39.5052
PIPESTATE_BASE_40L_HIGH_PER_ROW_US: Final[float] = 67.34375

SWITCH_SLICE0_64_NS_PER_FLIT: Final[float] = 58.854
SWITCH_SLICE0_1_US_PER_100_FLITS: Final[float] = 0.41

STOS_FANOUT_PER_EXPERT_B16_US: Final[float] = 19.28
STOS_FANOUT_PER_EXPERT_B128_US: Final[float] = 17.76
HBM_MULTICAST_1280B_PER_EXPERT_US: Final[float] = 4.85
SPARSE_MOE_B16_BASE_NON_MID_US: Final[float] = 52_004.84
SPARSE_MOE_PF1K_BASE_NON_MID_US: Final[float] = 763_767.36


class Fp8DpeTrfCost(NamedTuple):
    eff_macs_per_slice_cycle: float
    contraction_us: float
    half_trf_co_resident: bool
    exposed_trf_hold_us: float
    land_gather_us: float
    restore_us: float
    layer_us: float
    total_us: float


class SwitchSlice0Cost(NamedTuple):
    flits: int
    ns_per_flit: float
    high_ring_hop_cliff: bool
    commit_prefix_truncates: bool
    switch_us: float
    total_us: float


class StosFanoutCost(NamedTuple):
    stos_fanout_us: float
    hbm_multicast_us: float
    prefer_hbm_multicast: bool
    selected_expert_us: float
    total_us: float


def fp8_dpe_rate_and_trf_bank_us(
    m: Machine,
    *,
    k_slice: int = 64,
    rows: int = 192,
    trf_reuse: int = 4,
    trf_a_kib: float = 24.0,
    trf_b_kib: float = 24.0,
    land_burst_bytes: int = 256,
    is_down_proj: bool = False,
    use_pipe_state: bool = True,
    groups_per_layer: int = 4,
    layers: int = 40,
) -> Fp8DpeTrfCost:
    """Price FP8 DPE K_slice output cap, Kq=64 reuse stall, half-TRF bank, and PipeState."""
    require_nonneg(k_slice - 1, rows - 1, trf_reuse - 1, trf_a_kib, trf_b_kib)
    require_nonneg(land_burst_bytes - 1, groups_per_layer - 1, layers - 1)
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    eff_macs = min(FP8_DPE_PEAK_MACS_PER_SLICE_CYCLE, FP8_DPE_OUTPUT_WIDTH * float(k_slice))
    rate_ratio = FP8_DPE_PEAK_MACS_PER_SLICE_CYCLE / eff_macs
    stall = FP8_DPE_K64_REUSE2_STALL_FACTOR if (k_slice == 64 and trf_reuse < 4) else 1.0
    is_low = rows <= 208
    r_ref = 192.0 if is_low else 384.0
    r_sc = rows / r_ref
    if is_down_proj:
        base_c = 25.85 * (rows / 176.0) if is_low else 53.05 * r_sc
        contr_u = base_c * rate_ratio * m_sc
    elif k_slice <= 32:
        contr_u = 26.25 * (rows / 192.0) * (32.0 / max(1.0, float(k_slice))) * m_sc
    else:
        floor_u = (49.15 / FP8_DPE_K64_PEAK_EFF) * (rows / 192.0)
        contr_u = floor_u * rate_ratio * stall * m_sc
    co_res = trf_a_kib <= float(m.trf_half_kib) and trf_b_kib <= float(m.trf_half_kib)
    hold_ref = HALF_TRF_HOLD_EXPOSED_R192_US if is_low else HALF_TRF_HOLD_EXPOSED_R384_US
    hold_u = 0.0 if co_res else hold_ref * r_sc * d_sc
    land256_u = (LAND_GATHER_256B_R192_US if is_low else LAND_GATHER_256B_R384_US) * r_sc * d_sc
    land64_u = (LAND_GATHER_64B_R192_US if is_low else LAND_GATHER_64B_R384_US) * r_sc * d_sc
    land_u = land256_u if land_burst_bytes >= 256 else land64_u
    rest_u = (RESTORE_GU_GROUP_US + RESTORE_DN_GROUP_US) * m_sc
    if rows <= 192:
        piped_40l = (PIPESTATE_BASE_40L_FIXED_US + rows * PIPESTATE_BASE_40L_PER_ROW_US) * m_sc
    else:
        piped_40l = (17_309.0 + (rows - 192) * PIPESTATE_BASE_40L_HIGH_PER_ROW_US) * m_sc
    if k_slice <= 32:
        extra_c = (152.55 if is_low else 274.11) * r_sc * m_sc
    elif not is_down_proj and k_slice >= 64:
        extra_c = max(0.0, contr_u - (49.15 / FP8_DPE_K64_PEAK_EFF) * (rows / 192.0) * m_sc)
    else:
        extra_c = 0.0
    land_extra = max(0.0, land_u - land256_u)
    layer_piped = (piped_40l / 40.0) + groups_per_layer * (extra_c + hold_u + land_extra)
    bub_ref = PIPESTATE_BUBBLE_R192_US_PER_LAYER if is_low else PIPESTATE_BUBBLE_R384_US_PER_LAYER
    layer_u = layer_piped if use_pipe_state else (layer_piped + bub_ref * d_sc)
    return Fp8DpeTrfCost(
        eff_macs, contr_u, co_res, hold_u, land_u, rest_u, layer_u, layers * layer_u
    )


def switch_slice0_ring_hop_us(
    m: Machine,
    payload_bytes: int,
    *,
    slice0: int = 1,
    groups_per_layer: int = 4,
    layers: int = 1,
    base_us: float = 0.0,
) -> SwitchSlice0Cost:
    """Price SwitchConfig slice0>=32 ring-hop cliff (~59 cyc/flit) vs slice0=1."""
    require_nonneg(payload_bytes, slice0 - 1, groups_per_layer - 1, layers - 1, base_us)
    s_sc, d_sc = m.sync_us / 0.75, 1.005 / m.gather_tbps
    flits = max(1, math.ceil(payload_bytes / m.flit_bytes)) if payload_bytes > 0 else 0
    cliff = slice0 >= 32
    if cliff:
        ns_flit = SWITCH_SLICE0_64_NS_PER_FLIT * (slice0 / 64.0) * s_sc
        sw_u = (flits * ns_flit) / 1_000.0
    else:
        ns_flit = SWITCH_SLICE0_1_US_PER_100_FLITS * 10.0 * s_sc
        sw_u = (flits / 100.0) * SWITCH_SLICE0_1_US_PER_100_FLITS * s_sc
    tot_u = base_us * d_sc + layers * groups_per_layer * sw_u
    return SwitchSlice0Cost(flits, ns_flit, cliff, False, sw_u, tot_u)


def stos_fanout_vs_hbm_multicast_us(
    m: Machine,
    *,
    fanout: int = 32,
    src_slices: int = 32,
    live_rows: int = 16,
    active_experts: int = 38,
    use_hbm_multicast: bool = True,
    layers: int = 48,
) -> StosFanoutCost:
    """Price L20 on-chip StoS multi-replica fanout cliff vs 1,280-B HBM multicast."""
    require_nonneg(fanout - 1, src_slices - 1, live_rows - 1, active_experts, layers - 1)
    d_sc = 1.005 / m.gather_tbps
    stos_ref = STOS_FANOUT_PER_EXPERT_B16_US if live_rows <= 64 else STOS_FANOUT_PER_EXPERT_B128_US
    fan_scale = max(1.0, fanout / 32.0) if (fanout >= 16 and src_slices <= 32) else 0.25
    stos_u = stos_ref * fan_scale * d_sc
    hbm_u = HBM_MULTICAST_1280B_PER_EXPERT_US * d_sc
    prefer_hbm = (fanout >= 16 and src_slices <= 32) or (hbm_u < stos_u)
    sel_u = hbm_u if use_hbm_multicast else stos_u
    base_non_mid = (
        SPARSE_MOE_B16_BASE_NON_MID_US if live_rows <= 64 else SPARSE_MOE_PF1K_BASE_NON_MID_US
    )
    tot_u = base_non_mid * (layers / 48.0) * d_sc + layers * active_experts * sel_u
    return StosFanoutCost(stos_u, hbm_u, prefer_hbm, sel_u, tot_u)
