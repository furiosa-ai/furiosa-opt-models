"""Active pair-group MoE, PairCl 9.3 us/expert crossover, live1 direct, and W=32 SuperGroup."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...ir.program import Engine, Space
from ...machine.spec import Machine
from .collective import StepChain
from .contraction_hw import CandSink
from .cuts import Step
from .loop_steps import SP_PAIRS, SliceWork

ACTIVE_PAIR_GROUP_US = 36.8
STATIC_PAIR_GROUP_US = 29.5
PAIRCL_PAIR_US = 18.6
SUPERGROUP_FIXED_US = 490.0
LIVE1_PAIR_US = 15.0
LIVE1_BASE_US = 156.9
COMPACT64_EXTRA_US = 130.1
SG_WT_DMA_GRP_US = 63.2
SG_ACT_DMA_W16_US = 45.7
SG_TU_W16_US = 75.0


@dataclass(frozen=True, slots=True)
class MoeModeSpec:
    name: str
    dur_us: float
    weight_bytes: int
    sram_pages: int = 4
    buf: int = 2


@dataclass(frozen=True, slots=True)
class PairMoeArgs:
    pk: int
    pn: int
    act_e: int
    act_ab: int
    act_ob: int
    ost_u: float
    pair_groups: int
    active_pair_groups: int
    active_groups: int
    paircl_dispatch: bool
    supergroup_wave: int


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


def paircl_moe_specs(m: Machine, act_e: int, gc: int, mc: int, wb: int) -> list[MoeModeSpec]:
    """Price PairCl (9.3 us/expert) vs SuperGroup (490 us) and live_rows==1 direct pairs."""
    d_sc = 1.005 / m.gather_tbps
    act_wb = max(1, round(wb * act_e / max(1, gc)))
    pairs = max(1, math.ceil(act_e / 2))
    if mc == 1:
        dir_u = (pairs * LIVE1_PAIR_US + LIVE1_BASE_US) * d_sc
        cmp_u = dir_u + COMPACT64_EXTRA_US * d_sc
        return [
            MoeModeSpec("moe_live1_direct", dir_u, act_wb, 4, 2),
            MoeModeSpec("moe_compact64", cmp_u, act_wb, 3, 1),
        ]
    return [
        MoeModeSpec("paircl_active_moe", pairs * PAIRCL_PAIR_US * d_sc, act_wb),
        MoeModeSpec("supergroup_fixed_moe", SUPERGROUP_FIXED_US * d_sc, wb),
    ]


def emit_paircl_moe(w: SliceWork, seen: set[str], sink: CandSink, req: PairMoeArgs) -> None:
    """Emit pair-group dbuf, PairCl 9.3 us/expert crossover, live1 direct, and W=32 SuperGroup."""
    m, (gc, mc, _, _), (_, wb, _) = w.m, w.dims, w.nbs
    d_sc = 1.005 / m.gather_tbps
    if req.supergroup_wave > 0:
        grps = req.pair_groups or max(1, math.ceil(gc / 16))
        ost_w = (
            Step("o_store", Engine.DMA, req.ost_u, (2,), (), 0, req.act_ob)
            if req.act_ob > 0
            else None
        )
        mode = f"supergroup_wave{req.supergroup_wave}"
        for asp, osp in SP_PAIRS:
            cn = (
                f"{mode}_k{req.pk}_n{req.pn}_cG{w.ptag}_b2_"
                f"{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
            )
            if cn not in seen:
                seen.add(cn)
                ch = pair_wave_steps(
                    m, grps, req.supergroup_wave, wb, ost_w if osp == Space.HBM else None
                )
                sink.add(cn, ch, asp, osp, 4, 2, mode, req.act_ab, req.act_ob)
        return
    ost_s = (
        Step("o_store", Engine.DMA, req.ost_u, (3,), (), 0, req.act_ob) if req.act_ob > 0 else None
    )
    if req.paircl_dispatch:
        specs = paircl_moe_specs(m, req.act_e, gc, mc, wb)
    else:
        tot_pg = req.pair_groups or max(16, req.active_pair_groups)
        n_act = min(tot_pg, max(1, req.active_pair_groups or req.active_groups or tot_pg))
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
