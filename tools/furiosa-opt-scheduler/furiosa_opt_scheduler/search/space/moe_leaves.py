"""Atomic 4-leaf MoE candidate dispatch: SoftmaxTopKRouter, RoutePlan, FFN, ExpertCombine."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...ir.program import Engine, Op, OpRole, Program, Space, dtype_bytes
from ...machine import laws, link_laws as ll, moe_laws as ml
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_tpl
from .moe_regimes import (
    MoeRegime as MoeRegime,
    build_moe_cand,
    expert_ffn_cands,
    int_opt,
    live_rows_of,
)

ROUTER_TYPES: Final[frozenset[str]] = frozenset(("softmax_topk_router", "moe_router"))
PLAN_TYPES: Final[frozenset[str]] = frozenset(("route_plan", "moe_route_plan"))
FFN_TYPES: Final[frozenset[str]] = frozenset(("grouped_expert_ffn", "moe_experts", "moe_ffn"))
COMBINE_TYPES: Final[frozenset[str]] = frozenset(("expert_combine", "moe_combine"))
MOE_LEAF_TYPES: Final[frozenset[str]] = ROUTER_TYPES | PLAN_TYPES | FFN_TYPES | COMBINE_TYPES


def router_cands(op: Op, prog: Program, m: Machine) -> Sequence[CutCandidate]:
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ref = ins[0] if ins else (outs[0] if outs else None)
    live = live_rows_of(op, ref)
    experts = max(1, int_opt(op, "experts", 128))
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=max(256, live * experts * 2))
    psl = max(1, math.ceil((live * experts) / m.slices_per_chip))
    ip = tuple(range(len(op.inputs)))
    sub_u = laws.ve(m, psl, sub=True, sfu=True) + m.sync_us
    main_u = laws.ve(m, psl, sub=False, sfu=True) + m.sync_us
    dm_ic = [make_tpl(t, Space.DM) for t in ins]
    dm_oc = [make_tpl(t, Space.DM) for t in outs] or [make_tpl(None, Space.DM)]
    hbm_ic = [make_tpl(t, Space.HBM) for t in ins]
    hbm_oc = [make_tpl(t, Space.HBM) for t in outs] or [make_tpl(None, Space.HBM)]
    sw = live > 8
    ld_u, st_u = laws.gather(m, nb), laws.store(m, nb, 256, active_slices=512)
    return (
        build_moe_cand(
            "router_sub_dm", op, dm_ic, dm_oc,
            (Step("router_sub", Engine.SUB, sub_u, (), ip, switch_active=sw),),
            sram=2, trf=0.0, tile_rows=live, buf=1,
            pkey="router_sub_dm", code_bytes=24_576,
        ),
        build_moe_cand(
            "router_main_dm", op, dm_ic, dm_oc,
            (Step("router_ve_main", Engine.MAIN, main_u, (), ip),),
            sram=2, trf=0.0, tile_rows=live, buf=1,
            pkey="router_main_dm", code_bytes=24_576,
        ),
        build_moe_cand(
            "router_main_hbm", op, hbm_ic, hbm_oc,
            (
                Step("router_load", Engine.DMA, ld_u, (), ip, 0, nb),
                Step("router_ve_main", Engine.MAIN, main_u, (0,), ip),
                Step("router_store", Engine.DMA, st_u, (1,), (), 0, nb),
            ),
            sram=1, trf=0.0, tile_rows=live, buf=1,
            pkey="router_main_hbm", code_bytes=32_768,
        ),
    )


def route_plan_cands(op: Op, prog: Program, m: Machine) -> Sequence[CutCandidate]:
    """Emit zero-cost elided RoutePlan for live_rows <= 8 alongside Sub/Main compaction."""
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ref = ins[0] if ins else (outs[0] if outs else None)
    live = live_rows_of(op, ref)
    experts = max(16, int_opt(op, "experts", 128))
    hidden = max(256, int_opt(op, "hidden", 2048))
    inter = max(128, int_opt(op, "inter", 512))
    skew = float(op.attrs.get("routing_skew", 1.0))
    ip = tuple(range(len(op.inputs)))
    dm_ic = [make_tpl(t, Space.DM) for t in ins]
    dm_oc = [make_tpl(t, Space.DM) for t in outs] or [make_tpl(None, Space.DM)]
    dyn = ml.moe_dynamic_routing_us(
        m, max(live, 16), experts, hidden,
        per_slice_scatter_bytes=256, routing_skew=skew,
        tile_k_bytes=min(ml.COMPACT_EXPERT_MAX_OUTER, hidden),
        expert_inner_dim=min(ml.COMPACT_EXPERT_MAX_INNER, inter),
    )
    comp_u = max(m.sync_us * 6.0, dyn.compaction_us)
    sram_c = 2 if live <= 64 else (3 if live <= 256 else 4)
    out: list[CutCandidate] = []
    if live <= 8:
        out.append(
            build_moe_cand(
                "route_plan_elided", op, dm_ic, dm_oc,
                (Step("route_plan_elided", Engine.SUB, 0.0, (), ip),),
                sram=0, trf=0.0, tile_rows=live, buf=1,
                pkey="route_plan_elided", code_bytes=0, lmode="elided",
            )
        )
    out.append(
        build_moe_cand(
            "route_plan_compact_sub", op, dm_ic, dm_oc,
            (Step("plan_compact_sub", Engine.SUB, comp_u, (), ip),),
            sram=sram_c, trf=0.0, tile_rows=min(live, 256), buf=1,
            pkey="route_plan_compact_sub", code_bytes=49_152,
        )
    )
    out.append(
        build_moe_cand(
            "route_plan_compact_main", op, dm_ic, dm_oc,
            (Step("plan_compact_ve_main", Engine.MAIN, comp_u * 1.05, (), ip),),
            sram=sram_c, trf=0.0, tile_rows=min(live, 256), buf=1,
            pkey="route_plan_compact_main", code_bytes=49_152,
        )
    )
    return tuple(out)


def expert_combine_cands(op: Op, prog: Program, m: Machine, eff_c: int) -> Sequence[CutCandidate]:
    """Price DM TDMA chip_shuffle (256-row halves) vs PDMA HBM shuffle and single-chip DM fold."""
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ref = outs[0] if outs else (ins[0] if ins else None)
    live = live_rows_of(op, ref)
    hidden = max(256, int_opt(op, "hidden", 2048))
    experts = max(16, int_opt(op, "experts", 128))
    eb = dtype_bytes(ref.dtype) if ref else 2.0
    pay = ref.nbytes if (ref and ref.nbytes > 0) else max(256, round(live * hidden * eb))
    half_pay = max(256, round(min(live, 256) * hidden * eb))
    fold_u = ml.moe_dynamic_routing_us(m, live, experts, hidden, per_slice_scatter_bytes=256)
    fold_dm = max(
        laws.ve(m, max(1, math.ceil(pay / (m.slices_per_chip * eb)))), fold_u.fold_us * 0.25
    )
    ip = tuple(range(len(op.inputs)))
    dm_ic = [make_tpl(t, Space.DM) for t in ins]
    dm_oc = [make_tpl(t, Space.DM) for t in outs] or [make_tpl(None, Space.DM)]
    hbm_ic = [make_tpl(t, Space.HBM) for t in ins]
    hbm_oc = [make_tpl(t, Space.HBM) for t in outs] or [make_tpl(None, Space.HBM)]
    phase = str(op.attrs.get("phase", "")).lower()
    out: list[CutCandidate] = []
    if eff_c == 2 and half_pay <= m.tdma_shuffle_max_bytes:
        act_sl = min(m.slices_per_chip, max(1, half_pay // max(1, m.tdma_shuffle_min_slice_bytes)))
        ps = max(m.tdma_shuffle_min_slice_bytes, half_pay // max(1, act_sl))
        if ll.prefer_tdma_chip_shuffle(m, pay, per_slice_bytes=ps, tile_bytes=half_pay):
            tdma_u = ll.tdma_chip_shuffle(m, pay, per_slice_bytes=ps, tile_bytes=half_pay)
            st_t = (
                (Step("tdma_chip_shuffle_half", Engine.COLLECTIVE, tdma_u, (), ip, pay),)
                if phase == "begin"
                else (
                    Step("combine_fold_dm", Engine.MAIN, fold_dm, (), ip),
                    Step("tdma_chip_shuffle_half", Engine.COLLECTIVE, tdma_u, (0,), (), pay),
                )
            )
            out.append(
                build_moe_cand(
                    "combine_tdma_chip_shuffle_dm", op, dm_ic, dm_oc, st_t,
                    sram=3, trf=0.0, tile_rows=min(live, 256), buf=2,
                    pkey="combine_tdma_chip_shuffle_dm", code_bytes=40_960,
                )
            )
    if eff_c >= 2:
        pdma_u = ll.pdma_hbm_shuffle(m, pay, concurrent_hbm_traffic=True)
        st_p = (
            (Step("hbm_chip_shuffle", Engine.COLLECTIVE, pdma_u, (), ip, pay),)
            if phase == "begin"
            else (
                Step(
                    "combine_store_hbm", Engine.DMA,
                    laws.store(m, pay, 256, active_slices=512), (), ip, 0, pay,
                ),
                Step("hbm_chip_shuffle", Engine.COLLECTIVE, pdma_u, (0,), (), pay),
                Step("combine_ve_main", Engine.MAIN, fold_dm, (1,), ip),
            )
        )
        out.append(
            build_moe_cand(
                "combine_pdma_hbm_shuffle", op, hbm_ic if phase != "begin" else dm_ic, hbm_oc, st_p,
                sram=2, trf=0.0, tile_rows=min(live, 256), buf=1,
                pkey="combine_pdma_hbm_shuffle", code_bytes=49_152,
            )
        )
    else:
        out.append(
            build_moe_cand(
                "combine_dm_sub", op, dm_ic, dm_oc,
                (Step("combine_sub", Engine.SUB, fold_dm, (), ip),),
                sram=2, trf=0.0, tile_rows=min(live, 256), buf=1,
                pkey="combine_dm_sub", code_bytes=24_576,
            )
        )
        out.append(
            build_moe_cand(
                "combine_dm_main", op, dm_ic, dm_oc,
                (Step("combine_ve_main", Engine.MAIN, fold_dm, (), ip),),
                sram=2, trf=0.0, tile_rows=min(live, 256), buf=1,
                pkey="combine_dm_main", code_bytes=24_576,
            )
        )
    return tuple(out)


def is_moe_leaf(op: Op) -> bool:
    return op.op_type.lower() in MOE_LEAF_TYPES or "moe_leaf" in op.attrs


def moe_leaf_cands(op: Op, prog: Program, m: Machine, eff_c: int) -> Sequence[CutCandidate]:
    """Dispatch atomic 4-leaf MoE ops (Router, RoutePlan, GroupedExpertFfn, ExpertCombine)."""
    leaf = str(op.attrs.get("moe_leaf", "")).lower()
    ot = op.op_type.lower()
    if leaf == "router" or ot in ROUTER_TYPES:
        return router_cands(op, prog, m)
    if leaf == "route_plan" or ot in PLAN_TYPES:
        return route_plan_cands(op, prog, m)
    if (
        leaf == "ffn"
        or ot in FFN_TYPES
        or (
            op.role == OpRole.PROJ
            and op.shape is not None
            and op.shape.groups > 1
            and bool(op.attrs.get("moe_regimes", False))
        )
    ):
        return expert_ffn_cands(op, prog, m, eff_c)
    if leaf == "combine" or ot in COMBINE_TYPES:
        return expert_combine_cands(op, prog, m, eff_c)
    return ()
