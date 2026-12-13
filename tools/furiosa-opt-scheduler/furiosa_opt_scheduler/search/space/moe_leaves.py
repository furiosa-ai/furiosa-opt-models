"""Atomic 4-leaf MoE candidate dispatch: SoftmaxTopKRouter, RoutePlan, FFN, ExpertCombine."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...ir.program import Engine, Op, OpRole, Program, Space
from ...machine import laws, moe_laws as ml
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_tpl
from .dispatch_modes import plan_onesl_modes
from .dm_layout import dm_data_slices, width_256b_cuts, width_partition_cuts
from .moe_combine import expert_combine_cands
from .moe_regimes import (
    MoeRegime as MoeRegime,
    build_moe_cand,
    expert_ffn_cands,
    int_opt,
    live_rows_of,
)
from .stage_modes import plan_dm_modes

ROUTER_TYPES: Final[frozenset[str]] = frozenset(("softmax_topk_router", "moe_router"))
PLAN_TYPES: Final[frozenset[str]] = frozenset(("route_plan", "moe_route_plan"))
FFN_TYPES: Final[frozenset[str]] = frozenset(("grouped_expert_ffn", "moe_experts", "moe_ffn"))
COMBINE_TYPES: Final[frozenset[str]] = frozenset(("expert_combine", "moe_combine"))
MOE_LEAF_TYPES: Final[frozenset[str]] = ROUTER_TYPES | PLAN_TYPES | FFN_TYPES | COMBINE_TYPES
VECTOR_FILTER_NS_FLIT: Final[float] = 1.05
PDMA_STAGE1_FIFO_US: Final[float] = 6.26


def router_cands(op: Op, prog: Program, m: Machine) -> Sequence[CutCandidate]:
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ref = ins[0] if ins else (outs[0] if outs else None)
    live = live_rows_of(op, ref)
    experts = max(1, int_opt(op, "experts", 128))
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=max(256, live * experts * 2))
    psl = max(1, math.ceil((live * experts) / m.slices_per_chip))
    ip = tuple(range(len(op.inputs)))
    main_u = laws.ve(m, psl, sub=False, sfu=True) + m.sync_us
    w_cuts = tuple(width_partition_cuts(ins[0])) if ins else ()
    w256 = tuple(width_256b_cuts(ins[0])) if (ins and live > 8) else ()
    dm_vars = [("", w_cuts)]
    if w256 and w256 != w_cuts:
        dm_vars.append(("_w256", w256))
    dm_oc = [make_tpl(t, Space.DM) for t in outs] or [make_tpl(None, Space.DM)]
    hbm_ic = [make_tpl(t, Space.HBM) for t in ins]
    hbm_oc = [make_tpl(t, Space.HBM) for t in outs] or [make_tpl(None, Space.HBM)]
    sw = live > 8
    ld_u, st_u = laws.gather(m, nb), laws.store(m, nb, 256, active_slices=512)
    out: list[CutCandidate] = []
    for sfx, vcuts in dm_vars:
        vic = [make_tpl(t, Space.DM, vcuts if i == 0 else ()) for i, t in enumerate(ins)]
        v_sl = dm_data_slices(vic[0], m.slices_per_chip) if (vic and vcuts) else m.slices_per_chip
        v_psl = max(1, math.ceil((live * experts) / v_sl))
        v_sub = laws.ve(m, v_psl, sub=True, sfu=True) + m.sync_us
        v_main = laws.ve(m, v_psl, sub=False, sfu=True) + m.sync_us
        sub_st = (Step("router_sub", Engine.SUB, v_sub, (), ip, switch_active=sw),)
        main_st = (Step("router_ve_main", Engine.MAIN, v_main, (), ip),)
        for tag, st in ((f"router_sub_dm{sfx}", sub_st), (f"router_main_dm{sfx}", main_st)):
            out.append(
                build_moe_cand(
                    tag,
                    op,
                    vic,
                    dm_oc,
                    st,
                    sram=2,
                    trf=0.0,
                    tile_rows=live,
                    buf=1,
                    pkey=tag,
                    code_bytes=24_576,
                )
            )
    out.append(
        build_moe_cand(
            "router_main_hbm",
            op,
            hbm_ic,
            hbm_oc,
            (
                Step("router_load", Engine.DMA, ld_u, (), ip, 0, nb),
                Step("router_ve_main", Engine.MAIN, main_u, (0,), ip),
                Step("router_store", Engine.DMA, st_u, (1,), (), 0, nb),
            ),
            sram=1,
            trf=0.0,
            tile_rows=live,
            buf=1,
            pkey="router_main_hbm",
            code_bytes=32_768,
        )
    )
    return tuple(out)


def route_plan_cands(op: Op, prog: Program, m: Machine) -> Sequence[CutCandidate]:
    """Emit zero-cost elided RoutePlan for live_rows <= 8 alongside Sub/Main compaction."""
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ref = ins[0] if ins else (outs[0] if outs else None)
    live, ip = live_rows_of(op, ref), tuple(range(len(op.inputs)))
    dm_ic = [make_tpl(t, Space.DM) for t in ins]
    dm_oc = [make_tpl(t, Space.DM) for t in outs] or [make_tpl(None, Space.DM)]
    if onesl := plan_onesl_modes(op, dm_ic, dm_oc, ip, live, m):
        return tuple(onesl)
    experts, hidden = max(16, int_opt(op, "experts", 128)), max(256, int_opt(op, "hidden", 2048))
    inter, skew = max(128, int_opt(op, "inter", 512)), float(op.attrs.get("routing_skew", 1.0))
    dyn = ml.moe_dynamic_routing_us(
        m,
        max(live, 16),
        experts,
        hidden,
        per_slice_scatter_bytes=256,
        routing_skew=skew,
        tile_k_bytes=min(ml.COMPACT_EXPERT_MAX_OUTER, hidden),
        expert_inner_dim=min(ml.COMPACT_EXPERT_MAX_INNER, inter),
    )
    comp_u = max(m.sync_us * 6.0, dyn.compaction_us)
    sram_c = 2 if live <= 64 else (3 if live <= 256 else 4)
    out: list[CutCandidate] = []
    if live <= 8:
        out.append(
            build_moe_cand(
                "route_plan_elided",
                op,
                dm_ic,
                dm_oc,
                (Step("route_plan_elided", Engine.SUB, 0.0, (), ip),),
                sram=0,
                trf=0.0,
                tile_rows=live,
                buf=1,
                pkey="route_plan_elided",
                code_bytes=0,
                lmode="elided",
            )
        )
    out.append(
        build_moe_cand(
            "route_plan_compact_sub",
            op,
            dm_ic,
            dm_oc,
            (Step("plan_compact_sub", Engine.SUB, comp_u, (), ip),),
            sram=sram_c,
            trf=0.0,
            tile_rows=min(live, 256),
            buf=1,
            pkey="route_plan_compact_sub",
            code_bytes=49_152,
        )
    )
    out.append(
        build_moe_cand(
            "route_plan_compact_main",
            op,
            dm_ic,
            dm_oc,
            (Step("plan_compact_ve_main", Engine.MAIN, comp_u * 1.05, (), ip),),
            sram=sram_c,
            trf=0.0,
            tile_rows=min(live, 256),
            buf=1,
            pkey="route_plan_compact_main",
            code_bytes=49_152,
        )
    )
    vf_flits = int_opt(op, "vector_filter_flits", 0)
    if vf_flits > 0 or bool(op.attrs.get("hw_vector_filter", False)):
        fl = vf_flits if vf_flits > 0 else max(256, live)
        clk = 2.0 / m.clock_ghz
        vf_u = (fl * VECTOR_FILTER_NS_FLIT / 1_000.0) * clk
        bcast_raw = op.attrs.get("overlap_pdma_bcast_us", 0.0)
        bcast_u = max(0.0, float(bcast_raw)) if isinstance(bcast_raw, (int, float)) else 0.0
        st_ov = (
            (
                Step("plan_vfilter_main", Engine.MAIN, vf_u, (), ip),
                Step("plan_pdma_bcast", Engine.COLLECTIVE, bcast_u, (), ip),
            )
            if bcast_u > 0.0
            else (Step("plan_vfilter_main", Engine.MAIN, vf_u, (), ip),)
        )
        out.append(
            build_moe_cand(
                "route_plan_vfilter_pdma",
                op,
                dm_ic,
                dm_oc,
                st_ov,
                sram=sram_c,
                trf=0.0,
                tile_rows=min(live, 256),
                buf=1,
                pkey="route_plan_vfilter_pdma",
                code_bytes=32_768,
            )
        )
        if bcast_u > 0.0:
            st_ser = (
                Step("plan_vfilter_main", Engine.MAIN, vf_u, (), ip),
                Step(
                    "plan_pdma_stage1_fifo",
                    Engine.COLLECTIVE,
                    bcast_u + PDMA_STAGE1_FIFO_US * clk,
                    (),
                    ip,
                ),
            )
            out.append(
                build_moe_cand(
                    "route_plan_vfilter_pdma_serial",
                    op,
                    dm_ic,
                    dm_oc,
                    st_ser,
                    sram=sram_c,
                    trf=0.0,
                    tile_rows=min(live, 256),
                    buf=1,
                    pkey="route_plan_vfilter_pdma_serial",
                    code_bytes=32_768,
                )
            )
    out.extend(plan_dm_modes(op, dm_ic, dm_oc, ip, live, m))
    return tuple(out)


def is_moe_leaf(op: Op) -> bool:
    ot = op.op_type.lower()
    if "moe_leaf" in op.attrs:
        return True
    if ot == "moe_combine" and op.role == OpRole.ADD:
        return False
    return ot in MOE_LEAF_TYPES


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
    if is_moe_leaf(op) and (leaf == "combine" or ot in COMBINE_TYPES):
        return expert_combine_cands(op, prog, m, eff_c)
    return ()
