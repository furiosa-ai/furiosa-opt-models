"""Contraction cut generator: einsum, G-tiling, 4-chip sharding, and §2a policy keys."""

from __future__ import annotations

import itertools
import math

from ...ir.program import (
    AxisCut,
    ContractionShape,
    Engine,
    Op,
    ShapeTemplate,
    Space,
    TensorSpec,
    dtype_bytes,
)
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step


def _pow2_div(val: int, cap: int) -> int:
    p = 1
    while p * 2 <= cap and val % (p * 2) == 0:
        p *= 2
    return p


def _split_cuts(
    cl_ax: str, cl_fac: int, pm: int, pk: int, pn: int, ctag: str, chips: int
) -> tuple[tuple[AxisCut, ...], tuple[AxisCut, ...], tuple[AxisCut, ...]]:
    a_c: list[AxisCut] = []
    w_c: list[AxisCut] = []
    o_c: list[AxisCut] = []
    if chips > 1 and ctag != "repl":
        ax = {"dp_m": "Rows", "tp_n": "N", "tp_k": "K"}[ctag]
        for cond, lst in (
            (ax in ("Rows", "K"), a_c),
            (ax in ("K", "N"), w_c),
            (ax in ("Rows", "N"), o_c),
        ):
            if cond:
                lst.append(AxisCut(ax, chips, "chip"))
    if cl_fac > 1:
        r_ax = "Rows" if cl_ax == "M" else cl_ax
        for cond, ax, lst in (
            (cl_ax in ("M", "K"), r_ax, a_c),
            (cl_ax in ("K", "N", "G"), cl_ax, w_c),
            (cl_ax in ("M", "N", "G"), r_ax, o_c),
        ):
            if cond:
                lst.append(AxisCut(ax, cl_fac, "cluster"))
    for fac, ax, l1, l2 in ((pm, "Rows", a_c, o_c), (pk, "K", a_c, w_c), (pn, "N", w_c, o_c)):
        if fac > 1:
            l1.append(AxisCut(ax, fac, "slice"))
            l2.append(AxisCut(ax, fac, "slice"))
    return tuple(a_c), tuple(w_c), tuple(o_c)


def _build_steps(
    m: Machine,
    shape: ContractionShape,
    dims: tuple[int, int, int, int],
    nbytes: tuple[int, int, int],
    geom: tuple[int, int, int, int, int, int],
    flags: tuple[str, int, Space, Space, bool, int, float],
) -> tuple[tuple[Step, ...], int]:
    g_c, m_c, k_c, n_c = dims
    a_b, w_b, o_b = nbytes
    act_sl, o_act, o_run, m_w, tu_w, rest = geom
    stat, buf, a_sp, o_sp, w_hbm, tile_r, red_u = flags
    w_dma_b = w_b * (m_w if stat == "act" else 1) if w_hbm else 0
    ops = g_c * m_c * k_c * n_c
    is_fp8 = shape.fp8 or shape.fp4
    main_u = (
        laws.mac(m, ops, fp8=is_fp8, fp32=shape.fp32, tu_cmds=tu_w)
        + laws.fp4_restore(m, rest)
        + red_u
    )
    sub_u = laws.sto_trf(
        m, max(0.05, (w_b / max(1, act_sl)) / m.slab_bytes), stationary=(stat == "wei")
    )
    steps: list[Step] = []
    deps: list[int] = []
    if w_dma_b > 0:
        steps.append(
            Step("w_dma", Engine.DMA, laws.gather(m, w_dma_b), (), (1,), hbm_bytes=w_dma_b)
        )
        deps.append(len(steps) - 1)
    if a_sp == Space.HBM and a_b > 0:
        steps.append(Step("a_dma", Engine.DMA, laws.gather(m, a_b), (), (0,), hbm_bytes=a_b))
        deps.append(len(steps) - 1)
    steps.append(Step("sto_trf", Engine.SUB, sub_u, tuple(deps), (1,)))
    steps.append(
        Step("mac", Engine.MAIN, main_u, (len(steps) - 1,) if buf == 1 else tuple(deps), (0, 1))
    )
    oi = len(steps) - 1
    if o_sp == Space.HBM and o_b > 0:
        steps.append(
            Step(
                "o_store",
                Engine.DMA,
                laws.store(m, o_b, o_run, active_slices=o_act),
                (oi,),
                (),
                hbm_bytes=o_b,
            )
        )
        oi = len(steps) - 1
    elif o_sp == Space.DM and buf == 1 and tile_r == 64:
        ep = max(1, math.ceil((g_c * m_c * n_c) / m.slices_per_chip))
        steps.append(Step("epilogue", Engine.MAIN, laws.ve(m, ep) * 0.25, (oi,), ()))
        oi = len(steps) - 1
    return tuple(steps), oi


def _k_red(m: Machine, pk: int, cl_ax: str, cl_f: int, flits: int, waves: int) -> float:
    us = (m.sync_us * waves) if (cl_ax == "K" and cl_f > 1) else 0.0
    if pk <= 1:
        return us
    if pk <= 8:
        return us + laws.broadcast(m, flits, 1, pk) * waves
    return (
        us + (laws.inter_transpose(m, max(1, flits // 8), 8, min(8, pk // 8)) + m.sync_us) * waves
    )


def contraction_candidates(
    op: Op,
    shape: ContractionShape,
    machine: Machine,
    *,
    a_ts: TensorSpec | None,
    w_ts: TensorSpec | None,
    o_ts: TensorSpec | None,
    chips: int = 1,
    has_explicit_collectives: bool = False,
) -> tuple[CutCandidate, ...]:
    """Generate legal contraction candidates with G-tiling, B2 HBM DMA, and §2a policy keys."""
    eff_c = 1 if (has_explicit_collectives and shape.sharded) else max(1, chips)
    cmodes = ("repl",) if eff_c == 1 else ("dp_m", "tp_n", "tp_k")
    a_dt, o_dt = (a_ts.dtype if a_ts else "bf16"), (o_ts.dtype if o_ts else "bf16")
    w_def = "fp4" if shape.fp4 else ("fp8" if shape.fp8 else ("fp32" if shape.fp32 else "bf16"))
    w_dt = w_ts.dtype if w_ts else w_def
    a_eb, w_eb, o_eb = dtype_bytes(a_dt), dtype_bytes(w_dt), dtype_bytes(o_dt)
    w_hbm = (w_ts is None) or (w_ts.space == Space.HBM)
    rest = o_ts.restore_elems if o_ts else (shape.groups * shape.k * shape.n if shape.fp4 else 0)
    per_cl = machine.slices_per_chip // machine.clusters
    cl_opts = [("N", 2), ("K", 2), ("M", 2)] + ([("G", 2)] if shape.groups > 1 else [])
    sp_pairs = ((Space.DM, Space.DM), (Space.HBM, Space.DM), (Space.HBM, Space.HBM))
    cands: list[CutCandidate] = []
    seen: set[str] = set()

    for ctag in cmodes:
        m_c = max(1, math.ceil(shape.m / eff_c)) if ctag == "dp_m" else shape.m
        k_c = max(1, math.ceil(shape.k / eff_c)) if ctag == "tp_k" else shape.k
        n_c = max(1, math.ceil(shape.n / eff_c)) if ctag == "tp_n" else shape.n
        g_c = shape.groups
        w_b = (
            w_ts.weight_bytes
            if (w_ts and w_ts.weight_bytes > 0 and eff_c == 1)
            else max(1, math.ceil(g_c * k_c * n_c * w_eb))
        )
        a_b = (
            a_ts.nbytes
            if (a_ts and a_ts.nbytes > 0 and eff_c == 1)
            else max(1, math.ceil(g_c * m_c * k_c * a_eb))
        )
        o_b = (
            o_ts.nbytes
            if (o_ts and o_ts.nbytes > 0 and eff_c == 1)
            else max(1, math.ceil(g_c * m_c * n_c * o_eb))
        )

        for cl_ax, cl_f in cl_opts:
            if {"M": m_c, "K": k_c, "N": n_c, "G": g_c}[cl_ax] < cl_f:
                continue
            m_l = math.ceil(m_c / cl_f) if cl_ax == "M" else m_c
            k_l = math.ceil(k_c / cl_f) if cl_ax == "K" else k_c
            n_l = math.ceil(n_c / cl_f) if cl_ax == "N" else n_c
            g_l = math.ceil(g_c / cl_f) if cl_ax == "G" else g_c
            for pm in (1,) if m_l < 16 else (1, _pow2_div(m_l, 16)):
                rem = max(1, per_cl // pm)
                pn = _pow2_div(max(1, n_l // 8), rem)
                pk = _pow2_div(max(1, k_l // 16), max(1, rem // pn))
                act_sl = min(machine.slices_per_chip, cl_f * pm * pn * pk)
                o_act = min(machine.slices_per_chip, cl_f * pm * pn)
                a_c, w_c, o_c = _split_cuts(cl_ax, cl_f, pm, pk, pn, ctag, eff_c)
                w_pg = (k_l * n_l * w_eb) / max(1, pk * pn * 1024.0)
                g_tile = max(1, min(g_l, int(machine.trf_half_kib / max(0.25, w_pg))))
                g_w, o_run = (
                    math.ceil(g_l / g_tile),
                    min(256, max(8, int(n_l * o_eb // max(1, pn)))),
                )
                for tr, stat, buf, (a_sp, o_sp) in itertools.product(
                    (16, 32, 48, 64, 128), ("act", "wei"), (1, 2), sp_pairs
                ):
                    if tr > m_l and tr not in (64, 128) and not (m_l < 16 and tr == 16):
                        continue
                    er = min(m_l, tr)
                    mw = max(1, math.ceil(m_l / max(1, er)))
                    tw = mw * g_w
                    if buf == 2 and tw < 2:
                        continue
                    tb = er * (k_l * a_eb + n_l * o_eb) / max(1, act_sl)
                    sram = max(1, buf * math.ceil(tb / machine.sram_page_bytes) + int(w_hbm))
                    if sram > machine.sram_pages:
                        continue
                    mt, sp_s = ("rt" if pm == 1 else f"pm{pm}"), f"{a_sp.lower()}_{o_sp.lower()}"
                    pkey = f"{stat}_{mt}_c{cl_ax}_t{tr}_b{buf}_{sp_s}_{ctag}"
                    cn = f"{pkey}_r{er}"
                    if cn in seen:
                        continue
                    seen.add(cn)
                    flits = max(1, math.ceil((er * n_l * o_eb) / max(1, pm * pn * 32.0)))
                    ru = _k_red(machine, pk, cl_ax, cl_f, flits, tw)
                    vrf = min(
                        machine.vrf_kib, max(1.0, (er * n_l * o_eb) / max(1, pm * pn * 1024.0))
                    )
                    tv = (
                        (er * k_l * a_eb) / max(1, pm * pk * 1024.0)
                        if stat == "act"
                        else w_pg * g_tile
                    )
                    trf = min(float(machine.trf_total_kib), max(2.0, tv))
                    st, oi = _build_steps(
                        machine,
                        shape,
                        (g_c, m_c, k_c, n_c),
                        (a_b, w_b, o_b),
                        (act_sl, o_act, o_run, mw, tw, rest),
                        (stat, buf, a_sp, o_sp, w_hbm, tr, ru),
                    )
                    at = ShapeTemplate(
                        a_sp, a_dt, (("Rows", m_c), ("K", k_c)), a_c, act_sl, 256, False, a_b
                    )
                    w_sp = Space.HBM if w_hbm else Space.DM
                    wt = ShapeTemplate(
                        w_sp, w_dt, (("K", k_c), ("N", n_c)), w_c, act_sl, 256, not w_hbm, w_b
                    )
                    ot = ShapeTemplate(
                        o_sp, o_dt, (("Rows", m_c), ("N", n_c)), o_c, o_act, o_run, False, o_b
                    )
                    in_t: tuple[ShapeTemplate, ...] = (at, wt) if len(op.inputs) >= 2 else (at,)
                    if len(op.inputs) > 2:
                        pad = ShapeTemplate(Space.DM, "bf16", (), (), act_sl, 256)
                        in_t = (*in_t, *(pad for _ in range(len(op.inputs) - 2)))
                    out_t = tuple(ot for _ in op.outputs) or (ot,)
                    out_s = tuple(oi for _ in out_t)
                    cands.append(
                        CutCandidate(
                            cn, op.name, in_t, out_t, st, out_s, sram, trf, vrf, er, buf, pkey, ctag
                        )
                    )
    return tuple(cands)
