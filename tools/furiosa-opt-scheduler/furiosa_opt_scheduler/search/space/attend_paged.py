"""Active attention modes: FP8-KV PagedItems LUT, WinQuad=4 Split-K GQA, and causal chunks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ...ir.program import Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import decode_skew_laws as dsl, kernel_laws as kl, laws
from ...machine.spec import Machine
from .attend_shared import emit_shared_prefix
from .attend_sparse import emit_sparse_attend
from .cuts import CutCandidate, Step, make_candidate, make_tpl


@dataclass(frozen=True, slots=True)
class AttendGeom:
    rows: int
    qd: int
    ctx: int
    kv_dim: int
    causal: bool
    kv_b: int
    qb: int
    ob: int
    ops_c: int
    rest: int
    rand: bool
    te_r: float
    vho: float


@dataclass(frozen=True, slots=True)
class PipeMode:
    name: str
    tag: str
    d_tot: float
    d_pro: float
    kv_eff: int
    main_u: float
    pipe_w: int
    sram: int
    trf: float
    tile_rows: int


def infer_heads(qd: int, kv_dim: int) -> int:
    has_kv = 0 < kv_dim <= qd * 2
    if has_kv and kv_dim % 512 == 0 and qd % 256 == 0 and qd > kv_dim:
        hd = 256
    else:
        hd = 128 if (qd >= 128 and qd % 128 == 0) else max(64, qd)
    return max(1, qd // hd)


def emit_pipe_cands(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    mode: PipeMode,
    res: list[CutCandidate],
) -> None:
    ip = tuple(range(len(op.inputs)))
    ot, ob = (outs[0] if outs else None), (outs[0].nbytes if (outs and outs[0]) else 0)
    ic_t = tuple(ic)
    for sp in (Space.DM, Space.HBM):
        oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
        su = laws.store(m, ob, 256, active_slices=512) if (sp == Space.HBM and ob > 0) else 0.0
        st: list[Step] = []
        if mode.d_tot > 0.0:
            pb = math.ceil(mode.kv_eff / mode.pipe_w) if mode.kv_eff > 0 else 0
            rem_d, rem_b = max(0.0, mode.d_tot - mode.d_pro), max(0, mode.kv_eff - pb)
            st.append(Step(f"{mode.tag}_kv_pro", Engine.DMA, mode.d_pro, (), ip, 0, pb))
            st.append(Step(f"{mode.tag}_kv_body", Engine.DMA, rem_d, (0,), ip, 0, rem_b))
            body_u = mode.main_u * (mode.pipe_w - 1) / mode.pipe_w
            st.append(Step(f"{mode.tag}_main_body", Engine.MAIN, body_u, (0,), ip))
            st.append(
                Step(f"{mode.tag}_main_tail", Engine.MAIN, mode.main_u / mode.pipe_w, (1, 2), ip)
            )
        else:
            st.append(Step(f"{mode.tag}_main", Engine.MAIN, mode.main_u, (), ip))
        if su > 0.0 and ot is not None:
            st.append(Step("attend_store", Engine.DMA, su, (len(st) - 1,), (), 0, ot.nbytes))
        bf = 2 if mode.d_tot > 0.0 else 1
        res.append(
            make_candidate(
                f"attend_{mode.name}_{sp.lower()}",
                op,
                ic_t,
                oc,
                tuple(st),
                mode.sram,
                mode.trf,
                8.0,
                mode.tile_rows,
                bf,
                "",
                "",
                mode.name,
            )
        )


def emit_paged_attend(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    geom: AttendGeom,
    res: list[CutCandidate],
) -> None:
    """Emit FP8-KV PagedItems LUT, WinQuad=4 Split-K GQA, and causal-chunk prefill candidates."""
    rows, qd, ctx, kv_dim, causal = geom.rows, geom.qd, geom.ctx, geom.kv_dim, geom.causal
    kv_b, qb, ob, ops_c = geom.kv_b, geom.qb, geom.ob, geom.ops_c
    rest, rand, te_r, vho = geom.rest, geom.rand, geom.te_r, geom.vho
    ot = outs[0] if outs else None
    ic = tuple(make_tpl(t, Space.HBM if (t and t.space == Space.HBM) else Space.DM) for t in ins)
    fp8_kv = bool(op.attrs.get("fp8_kv", False)) or any(
        t is not None and t.space == Space.HBM and t.dtype.lower() == "fp8" for t in ins
    )
    qh, qk, pv, fp8_o = infer_heads(qd, kv_dim), ops_c // 2, ops_c - ops_c // 2, bool(ot and ot.fp8)
    q_du = (m.gather_start_us + qb / (m.gather_tbps * 1e6)) if qb > 0 else 0.0
    o_du = (m.scatter_start_us + ob / (1e6 * m.burst_tbps)) if ob > 0 else 0.0

    if not causal and fp8_kv:
        wt = 64 if rows <= 8 else 128
        name = "paged_items_wt64" if rows <= 8 else "paged_items_wt128"
        lut_c = dsl.tp2_small_batch_collective_and_items_us(
            m, workload="decode", live_rows=rows, context_len=ctx, use_paged_items_lut=True
        )
        pipe_w = max(2, math.ceil(ctx / wt))
        kv_du = (
            laws.paged_kv_gather(m, kv_b, 0, random_512b=False, block_paged=True) if kv_b else 0.0
        )
        d_tot = kv_du + q_du + o_du
        sc_psl = max(1, math.ceil((rows * qh * ctx) / m.slices_per_chip))
        ve_lut = laws.ve(m, sc_psl * 2, tu_cmds=1) + laws.ve(m, sc_psl, sfu=True, tu_cmds=1)
        mac_lut = laws.mac(m, qk, fp8=True, tu_cmds=1) + laws.mac(m, pv, fp8=fp8_o, tu_cmds=1)
        main_u = mac_lut + ve_lut + (0.0 if lut_c.uses_zero_cycle_lut else te_r) + vho
        pm = PipeMode(
            name, "items", d_tot, d_tot / pipe_w, kv_b, main_u, pipe_w, 4, 16.0, min(rows, 64)
        )
        emit_pipe_cands(op, ic, outs, m, pm, res)

    if (
        not causal
        and rows <= 16
        and ctx >= 8192
        and (rows >= 2 or bool(op.attrs.get("win_quad", False)))
    ):
        wins = max(4, math.ceil(ctx / 512))
        wq4_c = dsl.fixed_schedule_gather_drain_and_splitk_us(
            m, live_rows=rows, rest_windows=wins, win_slot=4, layers=1
        )
        wq4_r = wq4_c.kv_us_per_win / dsl.SPLITK_SERIAL_US_PER_WIN
        kv_pgs = math.ceil(kv_b / m.sram_page_bytes) if kv_b > 0 else 0
        blk_pg = not rand and kv_b > 0 and ctx >= 256
        du_ser = (
            laws.paged_kv_gather(m, kv_b, kv_pgs, random_512b=rand, block_paged=blk_pg)
            if kv_b
            else 0.0
        )
        kv_du = max((kv_b / (m.gather_tbps * 1e6)) if kv_b else 0.0, du_ser * wq4_r)
        d_tot, pipe_w = kv_du + q_du + o_du, max(4, wins // 4)
        sc_psl = max(1, math.ceil((rows * qh * ctx) / m.slices_per_chip))
        ve_wq4 = (
            laws.ve(m, sc_psl * 4, tu_cmds=pipe_w)
            + laws.ve(m, sc_psl * 2, sfu=True, tu_cmds=pipe_w)
        ) * wq4_r
        mac_wq4 = laws.mac(m, qk, fp8=fp8_o, tu_cmds=1) + laws.mac(m, pv, tu_cmds=1)
        main_wq4 = mac_wq4 + ve_wq4 + laws.fp4_restore(m, rest) + te_r + vho
        k128 = "_k128_b2" if (blk_pg and d_tot > 0.0) else ""
        pm = PipeMode(
            f"splitk_winquad4{k128}",
            "wq4",
            d_tot,
            d_tot / pipe_w,
            kv_b,
            main_wq4,
            pipe_w,
            5,
            16.0,
            min(rows, 16),
        )
        emit_pipe_cands(op, ic, outs, m, pm, res)

    if causal and not bool(op.attrs.get("shared_prefix", False)) and rows >= 64:
        tri_f = max(0.5, (ctx - 0.5 * min(rows, ctx)) / max(1, ctx))
        ops_tri = round(ops_c * tri_f) if (ot and ot.macs >= 2 * rows * qd * ctx) else ops_c
        qk_t, pv_t = ops_tri // 2, ops_tri - ops_tri // 2
        chunks = max(2, math.ceil(rows / 64))
        kv_eff = round(kv_b * tri_f) if kv_b > 0 else 0
        kv_du = (
            laws.paged_kv_gather(m, kv_eff, 0, random_512b=False, block_paged=True)
            if kv_eff
            else 0.0
        )
        d_tot = kv_du + q_du + o_du
        ve_tri = kl.attend_softmax_bcast_us(
            m, rows, qd, max(1, round(ctx * tri_f)), kv_dim, 1, causal=True
        )
        mac_tri = laws.mac(m, qk_t, fp8=fp8_o, tu_cmds=chunks) + laws.mac(m, pv_t, tu_cmds=chunks)
        main_tri = mac_tri + ve_tri * tri_f + laws.fp4_restore(m, rest) + te_r + vho
        mw = "_mw" if math.ceil(ctx / 512) > 2 else ""
        pm = PipeMode(
            f"causal_chunks{mw}",
            "causal",
            d_tot,
            d_tot / chunks,
            kv_eff,
            main_tri,
            chunks,
            5,
            32.0,
            64,
        )
        emit_pipe_cands(op, ic, outs, m, pm, res)
    emit_shared_prefix(op, ic, outs, m, rows=rows, kv_b=kv_b, qk=qk, pv=pv, fp8_o=fp8_o, res=res)
    emit_sparse_attend(
        op,
        ic,
        outs,
        m,
        rows=rows,
        ctx=ctx,
        kv_dim=kv_dim,
        kv_b=kv_b,
        qk=qk,
        pv=pv,
        fp8_o=fp8_o,
        res=res,
    )
