"""MoE dispatch mode spec pricing: PairCl/SuperGroup crossover, WaveGroup, overlap, NVFP4."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from ...machine.dpe_rate_laws import RESTORE_DN_GROUP_US, RESTORE_GU_GROUP_US
from ...machine.spec import Machine

ACTIVE_PAIR_GROUP_US = 36.8
STATIC_PAIR_GROUP_US = 29.5
PAIRCL_PAIR_US = 18.6
PAIRCL_CROSS_EXPERTS = 53
SUPERGROUP_FIXED_US = 490.0
PAIRGROUP_SETUP_US: Final[float] = 148.0
BLOCKWISE_ACTIVE_GATHER_TBPS: Final[float] = 1.17
BLOCKWISE_INDEX_US: Final[float] = 20.0
TAIL_1CL_US = 1_100.0
WAVEGROUP_2CL_US = 640.0
LIVE1_PAIR_US = 15.0
LIVE1_BASE_US = 156.9
COMPACT64_EXTRA_US = 130.1
NVFP4_REF_INTER: Final[int] = 1024
MOE_PG_HOIST_US: Final[float] = 106.5
MOE_STOVRF_HOL_US: Final[float] = 37.5
MOE_POST_QUANT_STOS_US: Final[float] = 42.0
MOE_LOOPED_W8_EXTRA_US: Final[float] = 60.0
SLICE_DM_CAP_BYTES: Final[int] = 524_288


@dataclass(frozen=True, slots=True)
class MoeModeSpec:
    name: str
    dur_us: float
    weight_bytes: int
    sram_pages: int = 4
    buf: int = 2


def paircl_moe_specs(
    m: Machine,
    act_e: int,
    gc: int,
    mc: int,
    wb: int,
    act_grps: int = 0,
    *,
    blockwise_active: bool = False,
) -> list[MoeModeSpec]:
    """Price PairCl (9.3 us/expert) vs SuperGroup (490 us), active PairGroups, & blockwise."""
    d_sc = 1.005 / m.gather_tbps
    act_wb = max(1, round(wb * act_e / max(1, gc)))
    pairs = max(1, math.ceil(act_e / 2))
    if mc == 1:
        dir_u = (pairs * LIVE1_PAIR_US + LIVE1_BASE_US) * d_sc
        extra = (63.8 + max(0, act_grps - 1) * 37.74) if act_grps > 0 else COMPACT64_EXTRA_US
        return [
            MoeModeSpec("moe_live1_direct", dir_u, act_wb, 4, 2),
            MoeModeSpec("moe_compact64", dir_u + extra * d_sc, act_wb, 3, 1),
        ]
    out = [
        MoeModeSpec("paircl_active_moe", pairs * PAIRCL_PAIR_US * d_sc, act_wb),
        MoeModeSpec("supergroup_fixed_moe", SUPERGROUP_FIXED_US * d_sc, wb),
    ]
    if act_grps > 0:
        g_wb = max(1, round(wb * act_grps / max(1, math.ceil(gc / 16))))
        out.append(
            MoeModeSpec(
                "active_pairgroup_burst",
                (PAIRGROUP_SETUP_US + act_grps * ACTIVE_PAIR_GROUP_US) * d_sc,
                g_wb,
            )
        )
    if blockwise_active:
        bw_u = (BLOCKWISE_INDEX_US + act_wb / (BLOCKWISE_ACTIVE_GATHER_TBPS * 1e6)) * d_sc
        out.append(MoeModeSpec("blockwise_active_gather", bw_u, act_wb))
    return out


def wavegroup_cliff_specs(
    m: Machine,
    max_waves: int,
    pair_group_waves: int,
    wb: int,
    small_wg: int = 0,
    exp_waves: int = 0,
) -> list[MoeModeSpec]:
    """Price 2-cluster scaled WaveGroup min(PairGroup, MaxWaves) vs 1-cluster tail fallback."""
    d_sc = 1.005 / m.gather_tbps
    if small_wg > 0:
        rw = max(1, exp_waves or max_waves or 8)
        wg_u = (282.0 + 28.26 * rw) * d_sc
        tl_u = (324.0 + 94.75 * rw) * d_sc
        return [
            MoeModeSpec(f"moe_small_wg{small_wg}_2cl", wg_u, wb, 4, 2),
            MoeModeSpec("moe_tail_1cl", tl_u, wb, 3, 1),
        ]
    wg = max(1, min(pair_group_waves, max_waves))
    return [
        MoeModeSpec(f"moe_wavegroup_2cl_w{wg}", WAVEGROUP_2CL_US * d_sc, wb, 4, 2),
        MoeModeSpec("moe_tail_1cl", TAIL_1CL_US * d_sc, wb, 3, 1),
    ]


def grouped_overlap_specs(
    m: Machine, groups: int, wave: int, wb: int, gather_sram_b: int
) -> list[MoeModeSpec]:
    """Price hoisted load_mid + unified Wave/8 TRF vs StoVrf HoL, post-quant StoS, and DM cap."""
    d_sc, clk = 1.005 / m.gather_tbps, 2.0 / m.clock_ghz
    base_u = groups * MOE_PG_HOIST_US * d_sc
    hol_u = base_u + max(1, groups // 2) * MOE_STOVRF_HOL_US * clk
    stos_u = base_u + groups * MOE_POST_QUANT_STOS_US * d_sc
    specs = [
        MoeModeSpec("moe_hoist_mid_unified", base_u, wb, 4, 2),
        MoeModeSpec("moe_odd_stovrf_stall", hol_u, wb, 4, 2),
        MoeModeSpec("moe_post_quant_stos_serial", stos_u, wb, 4, 2),
    ]
    if wave >= 32:
        specs.append(
            MoeModeSpec("moe_looped_w8_down", base_u + groups * MOE_LOOPED_W8_EXTRA_US * d_sc, wb)
        )
    if gather_sram_b > 0 and (gather_sram_b // max(1, m.slices_per_chip // m.clusters)) > (
        SLICE_DM_CAP_BYTES // 2
    ):
        specs.append(MoeModeSpec("moe_coresident_sram_overflow", base_u * 4.0, wb, 999, 2))
    return specs


def nvfp4_moe_specs(m: Machine, groups: int, inter_local: int, wb: int) -> list[MoeModeSpec]:
    """Price grouped NVFP4 restore floor scaled by local intermediate width (~12.84 us at 512)."""
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    full_grp = (RESTORE_GU_GROUP_US + RESTORE_DN_GROUP_US) * m_sc
    loc_grp = full_grp * (inter_local / float(NVFP4_REF_INTER))
    return [
        MoeModeSpec(f"nvfp4_restore_il{inter_local}", groups * loc_grp, wb, 4, 2),
        MoeModeSpec("nvfp4_restore_il1024", groups * full_grp, wb, 4, 2),
    ]
