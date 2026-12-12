"""Active pair-group MoE, PairCl 9.3 us/expert crossover, live1 direct, and W=32 SuperGroup."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...ir.program import Engine, Op, Space
from ...machine.spec import Machine
from .burst_modes import int_attr
from .collective import StepChain
from .contraction_hw import CandSink
from .cuts import Step
from .loop_steps import SP_PAIRS, SliceWork
from .moe_specs import (
    ACTIVE_PAIR_GROUP_US as ACTIVE_PAIR_GROUP_US,
    BLOCKWISE_ACTIVE_GATHER_TBPS as BLOCKWISE_ACTIVE_GATHER_TBPS,
    PAIRCL_CROSS_EXPERTS as PAIRCL_CROSS_EXPERTS,
    PAIRCL_PAIR_US as PAIRCL_PAIR_US,
    STATIC_PAIR_GROUP_US as STATIC_PAIR_GROUP_US,
    SUPERGROUP_FIXED_US as SUPERGROUP_FIXED_US,
    MoeModeSpec,
    grouped_overlap_specs,
    nvfp4_moe_specs,
    paircl_moe_specs as paircl_moe_specs,
    wavegroup_cliff_specs,
)

SG_WT_DMA_GRP_US = 63.2
SG_ACT_DMA_W16_US = 45.7
SG_TU_W16_US = 75.0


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
    blockwise_active_gather: bool = False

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
                self.blockwise_active_gather,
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
        bool(a.get("blockwise_active_gather", False)),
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
    elif cfg.paircl_dispatch or cfg.blockwise_active_gather:
        specs = paircl_moe_specs(
            m,
            req.act_e,
            gc,
            mc,
            wb,
            req.active_groups or cfg.active_pair_groups,
            blockwise_active=cfg.blockwise_active_gather,
        )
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
