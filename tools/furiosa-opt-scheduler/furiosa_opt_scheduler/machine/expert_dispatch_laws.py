"""Layer-1 row-group duplication, single-expert dispatch, prefix-tier, and EP4 skew laws."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

ROWGROUP_WT_1X_SITE_US: Final[float] = 10.80
ROWGROUP_WT_2X_SITE_US: Final[float] = 21.40
ROWGROUP_B128_1X_SITE_US: Final[float] = 131.50
ROWGROUP_B128_2X_SITE_US: Final[float] = 61.30
ROWGROUP_B1_STEP48L_1X_US: Final[float] = 18_538.33
ROWGROUP_B1_STEP48L_2X_DELTA_US: Final[float] = 1_406.97

SINGLE_EXPERT_TOSPM_US: Final[float] = 2.00
SINGLE_EXPERT_KEPT_DM_US: Final[float] = 33.30
SINGLE_EXPERT_C0_PAIR_EXTRA_US: Final[float] = 8.80
SINGLE_EXPERT_C0_PAIR_MID_BCAST_US: Final[float] = 15.61
SINGLE_EXPERT_C0_PAIR_SYNC_US: Final[float] = 4.82
STACKED_SUPERGROUP_PER_EXPERT_US: Final[float] = 5.00
COMPACTED_W32_PF1K_48L_US: Final[float] = 793_565.76
DENSE_R512_PF1K_48L_US: Final[float] = 2_433_619.00
SHARED_TRF_QSA_LAYER_US: Final[float] = 135.52
DM_BCAST_QSA_LAYER_US: Final[float] = 849.14

SKEW_LPT_FACTOR: Final[float] = 1.0005
SKEW_STRIDED_16E_FACTOR: Final[float] = 1.485
SKEW_CONTIG_16E_FACTOR: Final[float] = 1.571
STANDALONE_1L_BUBBLE_4D_US: Final[float] = 2_357.0
STANDALONE_1L_BUBBLE_4P_US: Final[float] = 3_340.0
WAVE_I8_12SLOT_EXTRA_4D_US: Final[float] = 1_203.0
DUAL_SWITCH_PCIE_INGRESS_US: Final[float] = 7_600.0
DUAL_SWITCH_PCIE_RETURN_US: Final[float] = 6_060.0
DUAL_SWITCH_PCIE_OWNER_US: Final[float] = 920.0

ExpertDispatchMode = Literal[
    "single_expert_kept_dm",
    "single_expert_c0_pair",
    "compacted_c0_wave",
    "dense_r512_base",
    "stacked_supergroup",
]
MoeShardingMode = Literal["tp4_e8", "ep4_e4", "tp2x2_e4_w256", "tp2x2_e4_w512"]
SkewRegime = Literal["decode_4d", "prefill_4p"]
EpPlacement = Literal["uniform", "lpt_balanced", "strided", "contiguous"]


class RowGroupDupCost(NamedTuple):
    wt_dma_us: float
    act_bcast_saved_us: float
    site_us: float
    prefer_multi_row_group: bool
    total_us: float


class ExpertDispatchCost(NamedTuple):
    per_expert_us: float
    qsa_layer_us: float
    avoid_c0_pair_split: bool
    total_us: float


class PrefixTierSkewCost(NamedTuple):
    prefix_tiers_k: int
    ep4_vs_tp4_tier_excess: int
    skew_factor: float
    compute_us: float
    bubble_us: float
    pcie_bisection_us: float
    total_us: float


def row_group_weight_duplication_us(
    m: Machine,
    *,
    read_row_groups: int = 2,
    live_rows: int = 1,
    layers: int = 48,
    sites_per_layer: int = 2,
) -> RowGroupDupCost:
    """Price L21 ReadRowGroups weight duplication break-even (live > 8 for G=2)."""
    require_nonneg(read_row_groups - 1, live_rows - 1, layers - 1, sites_per_layer - 1)
    d_sc = 1.005 / m.gather_tbps
    wt_u = ROWGROUP_WT_1X_SITE_US * float(read_row_groups) * d_sc
    extra_wt_u = max(0.0, float(read_row_groups - 1) * ROWGROUP_WT_1X_SITE_US * d_sc)
    saved_bcast_u = (
        (ROWGROUP_B128_1X_SITE_US - ROWGROUP_B128_2X_SITE_US + ROWGROUP_WT_1X_SITE_US)
        * min(1.0, live_rows / 128.0)
        * (1.0 if read_row_groups > 1 else 0.0)
        * d_sc
    )
    if live_rows <= 8:
        site_u = (ROWGROUP_WT_2X_SITE_US if read_row_groups >= 2 else ROWGROUP_WT_1X_SITE_US) * d_sc
        delta_u = ROWGROUP_B1_STEP48L_2X_DELTA_US if read_row_groups >= 2 else 0.0
        tot_u = (ROWGROUP_B1_STEP48L_1X_US + delta_u) * (layers / 48.0) * d_sc
    else:
        site_u = (
            ROWGROUP_B128_2X_SITE_US if read_row_groups >= 2 else ROWGROUP_B128_1X_SITE_US
        ) * d_sc
        tot_u = layers * sites_per_layer * site_u
    return RowGroupDupCost(wt_u, max(0.0, saved_bcast_u - extra_wt_u), site_u, live_rows > 8, tot_u)


def single_expert_dispatch_vs_supergroup_us(
    m: Machine,
    *,
    mode: ExpertDispatchMode = "single_expert_kept_dm",
    active_experts: int = 119,
    live_rows: int = 128,
    shared_trf_qsa: bool = True,
    layers: int = 48,
) -> ExpertDispatchCost:
    """Price L22 single-expert to_spm floor, C0-pair split regression, compaction, and QSA TRF."""
    require_nonneg(active_experts, live_rows - 1, layers - 1)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    qsa_u = (SHARED_TRF_QSA_LAYER_US if shared_trf_qsa else DM_BCAST_QSA_LAYER_US) * d_sc
    l_sc = layers / 48.0
    match mode:
        case "single_expert_kept_dm":
            non_moe = (
                49_380.0 if live_rows >= 128 else (32_500.0 if live_rows >= 64 else 15_150.0)
            ) * d_sc
            exp_u = (25.8134 if live_rows == 64 else SINGLE_EXPERT_KEPT_DM_US) * d_sc
            tot_u = non_moe * l_sc + layers * active_experts * exp_u
        case "single_expert_c0_pair":
            mid_u = (SINGLE_EXPERT_C0_PAIR_EXTRA_US - SINGLE_EXPERT_C0_PAIR_SYNC_US) * d_sc
            exp_u = SINGLE_EXPERT_KEPT_DM_US * d_sc + mid_u + SINGLE_EXPERT_C0_PAIR_SYNC_US * s_sc
            tot_u = (49_380.0 + 10_340.0) * l_sc * d_sc + layers * active_experts * exp_u
        case "compacted_c0_wave":
            tot_u = COMPACTED_W32_PF1K_48L_US * l_sc * d_sc
            exp_u = tot_u / (layers * max(1, active_experts))
        case "dense_r512_base":
            tot_u = DENSE_R512_PF1K_48L_US * l_sc * d_sc
            exp_u = tot_u / (layers * max(1, active_experts))
        case "stacked_supergroup":
            exp_u = STACKED_SUPERGROUP_PER_EXPERT_US * d_sc
            tot_u = 18_000.0 * l_sc * d_sc + layers * active_experts * exp_u
        case unreachable:
            assert_never(unreachable)
    avoid_pair = (
        SINGLE_EXPERT_C0_PAIR_MID_BCAST_US + SINGLE_EXPERT_C0_PAIR_SYNC_US
        > SINGLE_EXPERT_TOSPM_US + 10.0
    )
    return ExpertDispatchCost(exp_u, qsa_u, avoid_pair, tot_u)


def prefix_tier_and_ep4_skew_us(
    m: Machine,
    *,
    sharding: MoeShardingMode = "tp4_e8",
    regime: SkewRegime = "decode_4d",
    ep_placement: EpPlacement = "strided",
    e_global: int = 64,
    histogram: Sequence[int] | None = None,
    standalone_1l_serving: bool = True,
    dual_switch_pcie: bool = True,
    layers: int = 40,
) -> PrefixTierSkewCost:
    """Price Prefix-Tier Theorem (2*sum(q_{8k}) >= sum(q_{4j})), 84% skew, and dual-switch EP4."""
    require_nonneg(e_global - 8, layers - 1)
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    p_sc = 45.90 / m.pcie_upstream_gbps
    if histogram is not None:
        q = sorted((max(0, int(v)) for v in histogram), reverse=True)
    else:
        q = [max(1, 3_432 // (i + 1)) for i in range(e_global)]
    tp4_work = 4 * sum(q[j] for j in range(0, len(q), 4))
    ep4_work = 8 * sum(q[k] for k in range(0, len(q), 8))
    tier_excess = ep4_work - tp4_work
    match ep_placement:
        case "uniform":
            skew = 1.0
        case "lpt_balanced":
            skew = SKEW_LPT_FACTOR
        case "strided":
            skew = SKEW_STRIDED_16E_FACTOR
        case "contiguous":
            skew = SKEW_CONTIG_16E_FACTOR
        case unreachable:
            assert_never(unreachable)
    l_sc = layers / 40.0
    match sharding:
        case "tp4_e8":
            tiers_k, eff_skew, bub_u, pcie_u = e_global // 4, 1.0, 0.0, 0.0
            comp_u = (17_840.0 if regime == "decode_4d" else 39_500.0) * l_sc * m_sc
        case "tp2x2_e4_w256":
            tiers_k, eff_skew, bub_u, pcie_u = e_global // 2, 1.0, 0.0, 0.0
            comp_u = (19_200.0 if regime == "decode_4d" else 40_280.0) * l_sc * m_sc
        case "tp2x2_e4_w512":
            tiers_k, eff_skew, bub_u, pcie_u = e_global // 2, 1.0, 0.0, 0.0
            comp_u = (17_600.0 if regime == "decode_4d" else 37_490.0) * l_sc * m_sc
        case "ep4_e4":
            tiers_k, eff_skew = (e_global // 4) // 2, skew
            if regime == "decode_4d":
                base_4d = {
                    "uniform": 17_309.0,
                    "lpt_balanced": 20_220.0,
                    "strided": 26_140.0,
                    "contiguous": 27_540.0,
                }[ep_placement]
                comp_u = base_4d * l_sc * m_sc
                bub_u = (
                    (STANDALONE_1L_BUBBLE_4D_US + WAVE_I8_12SLOT_EXTRA_4D_US) * l_sc * d_sc
                    if standalone_1l_serving
                    else 0.0
                )
                pcie_u = 0.0
            else:
                base_4p = {
                    "uniform": 30_239.0,
                    "lpt_balanced": 37_280.0,
                    "strided": 50_940.0,
                    "contiguous": 54_490.0,
                }[ep_placement]
                comp_u = base_4p * l_sc * m_sc
                bub_u = (
                    STANDALONE_1L_BUBBLE_4P_US * l_sc * d_sc
                    if standalone_1l_serving and ep_placement == "uniform"
                    else 0.0
                )
                pcie_raw = (
                    DUAL_SWITCH_PCIE_INGRESS_US
                    + DUAL_SWITCH_PCIE_RETURN_US
                    + DUAL_SWITCH_PCIE_OWNER_US
                )
                pcie_u = pcie_raw * l_sc * p_sc if dual_switch_pcie else 0.0
        case unreachable:
            assert_never(unreachable)
    return PrefixTierSkewCost(
        tiers_k, tier_excess, eff_skew, comp_u, bub_u, pcie_u, comp_u + bub_u + pcie_u
    )
