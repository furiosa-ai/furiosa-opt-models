"""Active pair-group MoE, PairCl 9.3 us/expert crossover, live1 direct, and W=32 SuperGroup."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from ...ir.program import Engine, Op, Space
from ...machine.dpe_rate_laws import RESTORE_DN_GROUP_US, RESTORE_GU_GROUP_US
from ...machine.spec import Machine
from .burst_modes import int_attr
from .collective import StepChain
from .contraction_hw import CandSink
from .cuts import Step
from .loop_steps import SP_PAIRS, SliceWork

ACTIVE_PAIR_GROUP_US = 36.8
STATIC_PAIR_GROUP_US = 29.5
PAIRCL_PAIR_US = 18.6
PAIRCL_CROSS_EXPERTS = 53
SUPERGROUP_FIXED_US = 490.0
TAIL_1CL_US = 1_100.0
WAVEGROUP_2CL_US = 640.0
LIVE1_PAIR_US = 15.0
LIVE1_BASE_US = 156.9
COMPACT64_EXTRA_US = 130.1
SG_WT_DMA_GRP_US = 63.2
SG_ACT_DMA_W16_US = 45.7
SG_TU_W16_US = 75.0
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


@dataclass(frozen=True, slots=True)
class MoeDispatchOpts:
    pair_groups: int = 0
    active_pair_groups: int = 0
    paircl_dispatch: bool = False
    supergroup_wave: int = 0
    max_waves: int = 0
    pair_group_waves: int = 16
    nvfp4_inter_local: int = 0
    small_wg_waves: int = 0
    expert_waves: int = 0
    grouped_overlap: bool = False
    gather_sram_bytes: int = 0

    @property
    def active(self) -> bool:
        return any(
            (
                self.pair_groups > 0,
                self.active_pair_groups > 0,
                self.paircl_dispatch,
                self.supergroup_wave > 0,
                self.max_waves > 0,
                self.nvfp4_inter_local > 0,
                self.small_wg_waves > 0,
                self.grouped_overlap,
            )
        )


DEFAULT_MOE = MoeDispatchOpts()


def parse_moe_opts(op: Op) -> MoeDispatchOpts:
    a = op.attrs
    return MoeDispatchOpts(
        int_attr(op, "pair_groups"),
        int_attr(op, "active_pair_groups"),
        bool(a.get("paircl_dispatch", False)),
        int_attr(op, "supergroup_wave"),
        int_attr(op, "max_waves"),
        max(1, int_attr(op, "pair_group_waves", 16)),
        int_attr(op, "nvfp4_inter_local"),
        int_attr(op, "small_wg_waves"),
        int_attr(op, "expert_waves"),
        bool(a.get("moe_grouped_overlap", False)) or "gather_sram_bytes" in a,
        int_attr(op, "gather_sram_bytes"),
    )


@dataclass(frozen=True, slots=True)
class PairMoeArgs:
    pk: int
    pn: int
    act_e: int
    act_ab: int
    act_ob: int
    ost_u: float
    active_groups: int
    cfg: MoeDispatchOpts


def pair_group_steps(dur_u: float, w_b: int, store_step: Step | None = None) -> StepChain:
    """Build a 2-slot double-buffered pair-group MoE step chain with exact makespan dur_u."""
    wb0 = max(1, math.ceil(w_b * 0.1))
    st = (
        Step("pg_dma_pro", Engine.DMA, 0.1 * dur_u, (), (1,), 0, wb0),
        Step("pg_dma_body", Engine.DMA, 0.8 * dur_u, (0,), (1,), 0, max(0, w_b - wb0)),
        Step("pg_mac_body", Engine.MAIN, 0.8 * dur_u, (0,), (0, 1)),
        Step("pg_mac_tail", Engine.MAIN, 0.1 * dur_u, (1, 2), (0, 1)),
    )
    full = (*st, store_step) if store_step is not None else st
    return StepChain(full, len(full) - 1)


def pair_wave_steps(
    m: Machine, groups: int, wave_rows: int, w_b: int, store_step: Step | None = None
) -> StepChain:
    """Build SuperGroup pair-group steps exposing W=32 DMA->TU crossover."""
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    w_fac = max(1, wave_rows) / 16.0
    act_u = groups * SG_ACT_DMA_W16_US * w_fac * d_sc
    wt_u = groups * SG_WT_DMA_GRP_US * d_sc
    tu_u = groups * SG_TU_W16_US * (w_fac * (1.045 if wave_rows >= 32 else 1.0)) * m_sc
    st = (
        Step("sg_act_dma", Engine.DMA, act_u, (), (0,)),
        Step("sg_wt_dma", Engine.DMA, wt_u, (0,), (1,), 0, w_b),
        Step("sg_tu_eval", Engine.MAIN, tu_u, (0,), (0, 1)),
    )
    full = (*st, store_step) if store_step is not None else st
    return StepChain(full, len(full) - 1)


def paircl_moe_specs(
    m: Machine, act_e: int, gc: int, mc: int, wb: int, act_grps: int = 0
) -> list[MoeModeSpec]:
    """Price PairCl (9.3 us/expert) vs SuperGroup (490 us) and live_rows==1 direct pairs."""
    d_sc = 1.005 / m.gather_tbps
    act_wb = max(1, round(wb * act_e / max(1, gc)))
    pairs = max(1, math.ceil(act_e / 2))
    if mc == 1:
        dir_u = (pairs * LIVE1_PAIR_US + LIVE1_BASE_US) * d_sc
        extra = (63.8 + max(0, act_grps - 1) * 37.74) if act_grps > 0 else COMPACT64_EXTRA_US
        cmp_u = dir_u + extra * d_sc
        return [
            MoeModeSpec("moe_live1_direct", dir_u, act_wb, 4, 2),
            MoeModeSpec("moe_compact64", cmp_u, act_wb, 3, 1),
        ]
    return [
        MoeModeSpec("paircl_active_moe", pairs * PAIRCL_PAIR_US * d_sc, act_wb),
        MoeModeSpec("supergroup_fixed_moe", SUPERGROUP_FIXED_US * d_sc, wb),
    ]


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


def emit_paircl_moe(w: SliceWork, seen: set[str], sink: CandSink, req: PairMoeArgs) -> None:
    """Emit pair-group dbuf, PairCl 9.3 us/expert crossover, live1 direct, and W=32 SuperGroup."""
    m, (gc, mc, _, _), (_, wb, _) = w.m, w.dims, w.nbs
    d_sc, cfg = 1.005 / m.gather_tbps, req.cfg
    if cfg.supergroup_wave > 0 and not cfg.grouped_overlap:
        grps = cfg.pair_groups or max(1, math.ceil(gc / 16))
        ost_w = (
            Step("o_store", Engine.DMA, req.ost_u, (2,), (), 0, req.act_ob) if req.act_ob else None
        )
        mode = f"supergroup_wave{cfg.supergroup_wave}"
        for asp, osp in SP_PAIRS:
            sp_s = f"{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
            cn = f"{mode}_k{req.pk}_n{req.pn}_cG{w.ptag}_b2_{sp_s}"
            if cn not in seen:
                seen.add(cn)
                st_o = ost_w if osp == Space.HBM else None
                ch = pair_wave_steps(m, grps, cfg.supergroup_wave, wb, st_o)
                sink.add(cn, ch, asp, osp, 4, 2, mode, req.act_ab, req.act_ob)
        return
    ost_s = Step("o_store", Engine.DMA, req.ost_u, (3,), (), 0, req.act_ob) if req.act_ob else None
    if cfg.grouped_overlap:
        grps = cfg.pair_groups or max(1, math.ceil(gc / 16))
        specs = grouped_overlap_specs(m, grps, cfg.supergroup_wave or 16, wb, cfg.gather_sram_bytes)
    elif cfg.nvfp4_inter_local > 0:
        specs = nvfp4_moe_specs(m, max(1, req.active_groups or gc), cfg.nvfp4_inter_local, wb)
    elif cfg.small_wg_waves > 0 or 0 < cfg.max_waves < cfg.pair_group_waves:
        specs = wavegroup_cliff_specs(
            m, cfg.max_waves, cfg.pair_group_waves, wb, cfg.small_wg_waves, cfg.expert_waves
        )
    elif cfg.paircl_dispatch:
        specs = paircl_moe_specs(m, req.act_e, gc, mc, wb, req.active_groups)
    else:
        tot_pg = cfg.pair_groups or max(16, cfg.active_pair_groups)
        n_act = min(tot_pg, max(1, cfg.active_pair_groups or req.active_groups or tot_pg))
        specs = [
            MoeModeSpec(
                "active_pair_group_dbuf",
                n_act * ACTIVE_PAIR_GROUP_US * d_sc,
                round(wb * n_act / tot_pg),
            ),
            MoeModeSpec("static_pair_groups_dbuf", tot_pg * STATIC_PAIR_GROUP_US * d_sc, wb),
        ]
    for sp in specs:
        for asp, osp in SP_PAIRS:
            cn = (
                f"{sp.name}_k{req.pk}_n{req.pn}_cG{w.ptag}_b{sp.buf}_"
                f"{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
            )
            if cn not in seen:
                seen.add(cn)
                ch = pair_group_steps(
                    sp.dur_us, sp.weight_bytes, ost_s if osp == Space.HBM else None
                )
                sink.add(cn, ch, asp, osp, sp.sram_pages, sp.buf, sp.name, req.act_ab, req.act_ob)
