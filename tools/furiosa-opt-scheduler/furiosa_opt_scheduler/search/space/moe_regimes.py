"""Five hardware-justified MoE GroupedExpertFfn regimes priced from machine/moe_laws.py."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...cost.contention import grouped_jensen_us
from ...ir.program import ContractionShape, Engine, Op, Program, ShapeTemplate, Space, TensorSpec
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, infer_rows, make_tpl
from .dm_layout import dm_run_bytes
from .moe_profiles import (
    MoeRegime as MoeRegime,
    RegimeProfile as RegimeProfile,
    expected_active as expected_active,
    pow2_div as pow2_div,
    regime_cuts as regime_cuts,
    regime_profiles,
    w256_regime_cuts,
)

DOWN_HOLD_QUARTER_US: Final[float] = 1.06
RESTORE_ALL_GROUP_US: Final[float] = 12.835


def int_opt(op: Op, key: str, default: int) -> int:
    raw = op.attrs.get(key)
    return int(raw) if isinstance(raw, (int, float)) else default


def live_rows_of(op: Op, ref: TensorSpec | None) -> int:
    raw = op.attrs.get("live_rows")
    if isinstance(raw, (int, float)) and int(raw) > 0:
        return int(raw)
    return op.shape.m if op.shape is not None else infer_rows(ref)


def build_moe_cand(
    name: str,
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    steps: Sequence[Step],
    *,
    sram: int,
    trf: float,
    tile_rows: int,
    buf: int,
    pkey: str,
    code_bytes: int,
    lmode: str = "sequential",
) -> CutCandidate:
    ost = (max(0, len(steps) - 1),) * len(oc)
    head = (name, op.name, tuple(ic), tuple(oc), tuple(steps), ost, sram, trf, 4.0)
    return CutCandidate(*head, tile_rows, buf, pkey, "", "generated", lmode, code_bytes)


def expert_ffn_cands(op: Op, prog: Program, m: Machine, eff_c: int) -> Sequence[CutCandidate]:
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    act_ts, out_ts = (ins[0] if ins else None), (outs[0] if outs else (ins[0] if ins else None))
    live = live_rows_of(op, act_ts)
    sh = op.shape or ContractionShape(
        live,
        int_opt(op, "hidden", 2048),
        int_opt(op, "inter", 512),
        groups=max(2, int_opt(op, "experts", 256)),
        fp8=True,
    )
    web = 0.5 if sh.fp4 else (1.0 if sh.fp8 else 2.0)
    w_ts = next((t for t in ins if t is not None and t.weight_bytes > 0), None)
    tot_wb = (
        w_ts.weight_bytes
        if w_ts is not None
        else max(1, math.ceil(sh.groups * sh.k * sh.n * web * 3 / max(1, eff_c)))
    )
    top_k, act_ov = max(1, int_opt(op, "top_k", 8)), int_opt(op, "active_experts", 0)
    a_dims = tuple(act_ts.axes.items()) if (act_ts and act_ts.axes) else ()
    if not a_dims:
        a_dims = (("Rows", sh.m), ("Hidden", sh.k))
    o_dims = tuple(out_ts.axes.items()) if (out_ts and out_ts.axes) else a_dims
    a_nb = act_ts.nbytes if (act_ts and act_ts.nbytes > 0) else sh.m * sh.k * 2
    o_nb = out_ts.nbytes if (out_ts and out_ts.nbytes > 0) else a_nb
    a_dt, o_dt = (act_ts.dtype if act_ts else "bf16"), (out_ts.dtype if out_ts else "bf16")
    w_ax = a_dims[-1][0]
    cands: list[CutCandidate] = []
    for p in regime_profiles(m, sh, live, top_k, tot_wb, act_ov):
        base_ct, asl = tuple(p.cuts), p.active_slices
        variants = [("", base_ct)]
        if p.tile_rows >= 16 and dm_run_bytes(a_dims, base_ct, a_dt) < 256:
            if (
                w256_ct := tuple(w256_regime_cuts(sh.k, base_ct, a_dt, w_ax))
            ) and w256_ct != base_ct:
                variants.append(("_w256", w256_ct))
        for sfx, ct in variants:
            a_rb, o_rb = dm_run_bytes(a_dims, ct, a_dt), dm_run_bytes(o_dims, ct, o_dt)
            act_tpl = ShapeTemplate(Space.DM, a_dt, a_dims, ct, asl, a_rb, False, a_nb)
            out_tpl = ShapeTemplate(Space.DM, o_dt, o_dims, ct, asl, o_rb, False, o_nb)
            ic = [act_tpl] + [
                make_tpl(t, Space.HBM if (t and t.weight_bytes > 0) else Space.DM) for t in ins[1:]
            ]
            oc = [out_tpl, *(make_tpl(t, Space.DM) for t in outs[1:])]
            ip = tuple(range(len(ic)))
            wp = tuple(i for i, t in enumerate(ins) if t is not None and t.weight_bytes > 0) or ip
            wb0, tag = max(1, math.ceil(p.weight_bytes * 0.15)), p.regime.value
            steps = (
                [Step(f"{tag}_setup", Engine.SUB, p.setup_us, (), ip)] if p.setup_us > 0.0 else []
            )
            d0, bd, w_rem = len(steps), ((0,) if steps else ()), max(0, p.weight_bytes - wb0)
            steps.extend(
                (
                    Step(f"{tag}_wdma_pro", Engine.DMA, 0.15 * p.dma_us, bd, wp, 0, wb0),
                    Step(f"{tag}_wdma_body", Engine.DMA, 0.85 * p.dma_us, (d0,), wp, 0, w_rem),
                    Step(f"{tag}_mac_body", Engine.MAIN, 0.85 * p.mac_us, (d0,), ip),
                    Step(f"{tag}_mac_tail", Engine.MAIN, 0.15 * p.mac_us, (d0 + 1, d0 + 2), ip),
                )
            )
            cands.append(
                build_moe_cand(
                    f"{tag}_r{live}{sfx}",
                    op,
                    ic,
                    oc,
                    steps,
                    sram=p.sram_pages,
                    trf=float(m.trf_half_kib),
                    tile_rows=p.tile_rows,
                    buf=2,
                    pkey=f"{tag}{sfx}",
                    code_bytes=p.code_bytes,
                    lmode=tag,
                )
            )
    sk_ct = tuple(regime_cuts(sh.k, 1, 4, 16))
    cands.extend(
        grouped_skew_cands(
            op,
            ins,
            outs,
            live,
            m,
            sh,
            ShapeTemplate(
                Space.DM, a_dt, a_dims, sk_ct, 512, dm_run_bytes(a_dims, sk_ct, a_dt), False, a_nb
            ),
            ShapeTemplate(
                Space.DM, o_dt, o_dims, sk_ct, 512, dm_run_bytes(o_dims, sk_ct, o_dt), False, o_nb
            ),
        )
    )
    return tuple(cands)


def grouped_skew_cands(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    live: int,
    m: Machine,
    sh: ContractionShape,
    act_tpl: ShapeTemplate,
    out_tpl: ShapeTemplate,
) -> list[CutCandidate]:
    """Emit per-group Jensen floor sum_g max(Main_g, HBM_g) and 2-AllW down_hold overlap modes."""
    g_main = op.attrs.get("group_main_us")
    g_hbm = op.attrs.get("group_hbm_us")
    dh_q = int_opt(op, "down_hold_quarters", 0)
    wants_allw = dh_q > 0 or bool(op.attrs.get("allw_double_buf", False))
    has_grp = (
        isinstance(g_main, (list, tuple))
        and isinstance(g_hbm, (list, tuple))
        and len(g_main) == len(g_hbm) > 0
    )
    if not has_grp and not wants_allw:
        return []
    ic = [
        act_tpl,
        *(make_tpl(t, Space.HBM if (t and t.weight_bytes > 0) else Space.DM) for t in ins[1:]),
    ]
    oc = [out_tpl, *(make_tpl(t, Space.DM) for t in outs[1:])]
    ip = tuple(range(len(ic)))
    out: list[CutCandidate] = []
    if has_grp and isinstance(g_main, (list, tuple)) and isinstance(g_hbm, (list, tuple)):
        j_us = grouped_jensen_us([float(x) for x in g_main], [float(x) for x in g_hbm])
        st_j = (Step("moe_grouped_jensen", Engine.MAIN, j_us, (), ip),)
        out.append(
            build_moe_cand(
                f"moe_grouped_jensen_r{live}",
                op,
                ic,
                oc,
                st_j,
                sram=6,
                trf=float(m.trf_half_kib),
                tile_rows=min(live, 256),
                buf=2,
                pkey="moe_grouped_jensen",
                code_bytes=131_072,
                lmode="grouped_jensen",
            )
        )
    if wants_allw:
        clk = 2.0 / m.clock_ghz
        grps = max(1, int_opt(op, "active_groups", max(1, sh.groups // 4)))
        qs = max(grps, dh_q or grps * 4)
        dh_u = qs * DOWN_HOLD_QUARTER_US * clk
        rst_u = grps * RESTORE_ALL_GROUP_US * clk
        st_2w = (
            Step("down_hold_sub", Engine.SUB, dh_u, (), ip, switch_active=True),
            Step("restore_all_main", Engine.MAIN, rst_u, (), ip),
        )
        st_1w = (
            Step("down_hold_sub", Engine.SUB, dh_u, (), ip, switch_active=True),
            Step("restore_all_serial", Engine.MAIN, rst_u, (0,), ip),
        )
        out.append(
            build_moe_cand(
                f"moe_2allw_overlap_r{live}",
                op,
                ic,
                oc,
                st_2w,
                sram=6,
                trf=float(m.trf_half_kib),
                tile_rows=min(live, 256),
                buf=2,
                pkey="moe_2allw_overlap",
                code_bytes=131_072,
                lmode="allw_2buf",
            )
        )
        out.append(
            build_moe_cand(
                f"moe_1allw_serial_r{live}",
                op,
                ic,
                oc,
                st_1w,
                sram=3,
                trf=float(m.trf_half_kib),
                tile_rows=min(live, 256),
                buf=1,
                pkey="moe_1allw_serial",
                code_bytes=114_688,
                lmode="allw_1buf",
            )
        )
    return out
