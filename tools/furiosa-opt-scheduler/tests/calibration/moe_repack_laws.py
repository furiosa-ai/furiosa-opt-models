"""Layer-1 zero-repack routed MoE, SuperGroup cliff, PCIe mirage, and compressor-wave laws."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine

F_SPLIT_FULL_INTERCEPT_US: Final[float] = 100.0
F_SPLIT_FULL_SLOPE_US: Final[float] = 0.31455
F_SPLIT_FULL_REF_ROWS: Final[int] = 560
F_SPLIT_HYBRID_BASE_US: Final[float] = 72.42
F_SPLIT_HYBRID_SLOPE_US: Final[float] = 0.0843
WIDEN_HOIST_US_PER_LAYER: Final[float] = 12.025
INTERLEAVE_GU_LOSS_US_PER_LAYER: Final[float] = 16.50
SPLIT_WA_SYNC_US_PER_LAYER: Final[float] = 3.20
IF_GUARD_TAIL_DRAIN_US_PER_LAYER: Final[float] = 3.00
PEER_HOIST_US_PER_LAYER: Final[float] = 2.00
SINGLE_SLICE_PREFIX_US_PER_LAYER: Final[float] = 50.0
CODE_REGION_BUDGET_BYTES: Final[int] = 2_460_000

SUPERGROUP_MOE_US_PER_LAYER: Final[float] = 748.0
FALLBACK_EXPERT_FIXED_US: Final[float] = 148.0
FALLBACK_PER_EXPERT_US: Final[float] = 7.50
FALLBACK_PER_LIVE_ROW_US: Final[float] = 8.50
UNIFORM_VS_BALANCED_US_PER_LAYER: Final[float] = 155.191

PCIE_DECOUPLE_CONTENTION_US_PER_LAYER: Final[float] = 99.333
EARLY_SHARED_PROLOGUE_OVERFLOW_US_PER_LAYER: Final[float] = 216.667
EARLY_SHARED_NET_CTX_US_PER_LAYER: Final[float] = 135.667
RELAY_HOIST_SYNC_US: Final[float] = 298.0
WIDE_COMP_WAVE1_US_PER_LAYER: Final[float] = 33.7
NARROW_COMP_FRONT_US_PER_LAYER: Final[float] = 27.8
NARROW_COMP_SELECT_US_PER_LAYER: Final[float] = 7.8
SWA_SKIP_AND_PREWIDEN_SAVING_US: Final[float] = 521.0

MoeRepackMode = Literal["group8_full", "group4_f_split_full", "group8_bulk_group4_tail"]


class ZeroRepackMoeCost(NamedTuple):
    f_split_penalty_us: float
    widen_and_interleave_us: float
    extra_sync_us: float
    if_drain_us: float
    hash_prefix_net_us: float
    coloring_safe: bool
    code_budget_fits: bool
    ulp_row_order_safe: bool
    total_us: float


class SuperGroupCliffCost(NamedTuple):
    uses_supergroup: bool
    moe_us_per_layer: float
    fallback_penalty_us: float
    routing_imbalance_us: float
    total_us: float


class PrologueAndCompressorCost(NamedTuple):
    pcie_decouple_credit_us: float
    pcie_contention_penalty_us: float
    early_shared_penalty_us: float
    relay_hoist_penalty_us: float
    live_gap_us: float
    swa_prewiden_saving_us: float
    total_us: float


def zero_repack_moe_and_sync_us(
    m: Machine,
    *,
    routed_layers: int = 40,
    decode_rows: int = 1280,
    k256_waves: int = 1,
    group_mode: MoeRepackMode = "group8_full",
    hoist_widen_past_k256: bool = False,
    interleave_gu: bool = True,
    split_wa_broadcast: bool = False,
    if_guarded_peer_tail: bool = False,
    hoist_peer_index: bool = False,
    hash_layers: int = 0,
    single_slice_hash_prefix: bool = False,
    route_hidden_packed: bool = False,
    packed_reload_saving_us_per_layer: float = 21.333,
    local_down_no_params: bool = False,
    code_bytes: int = 2_421_024,
    crosses_768_row_boundary: bool = False,
    base_us: float = 0.0,
) -> ZeroRepackMoeCost:
    """Price zero-repack routed MoE F-split, interleave_gu, MultiChipSync, and if-exit drains."""
    require_nonneg(routed_layers, decode_rows - 1, k256_waves - 1, hash_layers, code_bytes)
    require_nonneg(packed_reload_saving_us_per_layer, base_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    match group_mode:
        case "group8_full":
            f_pen_l = 0.0
        case "group4_f_split_full":
            f_pen_l = F_SPLIT_FULL_INTERCEPT_US + F_SPLIT_FULL_SLOPE_US * max(
                0, decode_rows - F_SPLIT_FULL_REF_ROWS
            )
        case "group8_bulk_group4_tail":
            f_pen_l = F_SPLIT_HYBRID_BASE_US + F_SPLIT_HYBRID_SLOPE_US * decode_rows
        case unreachable:
            assert_never(unreachable)
    f_pen = routed_layers * f_pen_l * d_sc
    w_pen_l = (WIDEN_HOIST_US_PER_LAYER if hoist_widen_past_k256 else 0.0) + (
        INTERLEAVE_GU_LOSS_US_PER_LAYER if (k256_waves >= 2 and not interleave_gu) else 0.0
    )
    w_pen = routed_layers * w_pen_l * m_sc
    sync_pen = (routed_layers * SPLIT_WA_SYNC_US_PER_LAYER * s_sc) if split_wa_broadcast else 0.0
    drain_l = (
        IF_GUARD_TAIL_DRAIN_US_PER_LAYER if (if_guarded_peer_tail and k256_waves >= 2) else 0.0
    ) + (PEER_HOIST_US_PER_LAYER if hoist_peer_index else 0.0)
    drain_pen = routed_layers * drain_l * d_sc
    hash_net = 0.0
    if hash_layers > 0:
        if single_slice_hash_prefix:
            hash_net += hash_layers * SINGLE_SLICE_PREFIX_US_PER_LAYER * m_sc
        if route_hidden_packed:
            hash_net -= hash_layers * packed_reload_saving_us_per_layer * d_sc
    coloring_ok = not (
        local_down_no_params or (route_hidden_packed and not single_slice_hash_prefix)
    )
    code_ok = code_bytes <= CODE_REGION_BUDGET_BYTES
    ulp_ok = not crosses_768_row_boundary
    tot = base_us * d_sc + f_pen + w_pen + sync_pen + drain_pen + hash_net
    return ZeroRepackMoeCost(
        f_pen, w_pen, sync_pen, drain_pen, hash_net, coloring_ok, code_ok, ulp_ok, tot
    )


def moe_supergroup_cliff_us(
    m: Machine,
    *,
    min_waves: int,
    max_waves: int,
    active_experts: int,
    live_rows: int,
    layers: int = 40,
    balanced_routing: bool = True,
    base_step_us: float = 72_882.35,
) -> SuperGroupCliffCost:
    """Price non-monotone min_waves==0 SuperGroup fallback cliff and balanced vs uniform routing."""
    require_nonneg(min_waves, max_waves, active_experts, live_rows, layers - 1, base_step_us)
    d_sc = 1.005 / m.gather_tbps
    uses_sg = min_waves >= 1 and max_waves == min_waves
    if uses_sg:
        moe_l = SUPERGROUP_MOE_US_PER_LAYER * min_waves * d_sc
        fb_pen = 0.0
    else:
        moe_l = (
            FALLBACK_EXPERT_FIXED_US
            + FALLBACK_PER_EXPERT_US * active_experts
            + FALLBACK_PER_LIVE_ROW_US * live_rows
        ) * d_sc
        fb_pen = layers * (moe_l - SUPERGROUP_MOE_US_PER_LAYER * d_sc)
    imb_pen = 0.0 if balanced_routing else layers * UNIFORM_VS_BALANCED_US_PER_LAYER * d_sc
    tot = base_step_us * d_sc + fb_pen + imb_pen
    return SuperGroupCliffCost(uses_sg, moe_l, fb_pen, imb_pen, tot)


def pcie_prologue_and_compressor_wave_us(
    m: Machine,
    *,
    hash_layers: int = 3,
    decouple_paired_pcie: bool = False,
    has_pcie_wait: bool = False,
    early_shared_in_prologue: bool = False,
    use_ctx_net_delta: bool = False,
    hoist_prompt_relay_before_fold: bool = False,
    wide_comp_wave1_layers: int = 0,
    narrow_comp_layers: int = 0,
    skip_swa_wave1_and_prewiden: bool = False,
    base_us: float = 0.0,
) -> PrologueAndCompressorCost:
    """Price async PCIe overlap mirage, early shared prologue overflow, and compressor live gap."""
    require_nonneg(hash_layers, wide_comp_wave1_layers, narrow_comp_layers, base_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    credit = 0.0
    pcie_pen = (
        hash_layers * PCIE_DECOUPLE_CONTENTION_US_PER_LAYER * d_sc
        if (decouple_paired_pcie and not has_pcie_wait)
        else 0.0
    )
    early_l = (
        EARLY_SHARED_NET_CTX_US_PER_LAYER
        if use_ctx_net_delta
        else EARLY_SHARED_PROLOGUE_OVERFLOW_US_PER_LAYER
    )
    early_pen = (hash_layers * early_l * d_sc) if early_shared_in_prologue else 0.0
    relay_pen = (RELAY_HOIST_SYNC_US * s_sc) if hoist_prompt_relay_before_fold else 0.0
    gap = (
        wide_comp_wave1_layers * WIDE_COMP_WAVE1_US_PER_LAYER * d_sc
        + narrow_comp_layers
        * (NARROW_COMP_FRONT_US_PER_LAYER + NARROW_COMP_SELECT_US_PER_LAYER)
        * m_sc
    )
    swa_save = (SWA_SKIP_AND_PREWIDEN_SAVING_US * d_sc) if skip_swa_wave1_and_prewiden else 0.0
    tot = base_us * d_sc + pcie_pen + early_pen + relay_pen + gap - swa_save
    return PrologueAndCompressorCost(credit, pcie_pen, early_pen, relay_pen, gap, swa_save, tot)
