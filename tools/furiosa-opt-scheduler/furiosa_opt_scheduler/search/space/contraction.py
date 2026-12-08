"""Contraction cut generator: einsum, G-tiling, 4-chip topology coupling, and TDMA laws."""

from __future__ import annotations

import itertools
import math

from ...ir.program import (
    AxisCut,
    ContractionShape,
    Op,
    ShapeTemplate,
    Space,
    TensorSpec,
    dtype_bytes,
)
from ...machine.spec import Machine
from .collective import build_sp_collective_variants, monolithic_allreduce_steps
from .cuts import CutCandidate
from .layout import (
    act_broadcast_us,
    build_contraction_steps,
    k_reduction_us,
    prefer_tdma_broadcast,
    split_cuts,
)
from .topology import TopoMode


def _pow2_div(val: int, cap: int) -> int:
    p = 1
    while p * 2 <= cap and val % (p * 2) == 0:
        p *= 2
    return p


def _pow2_le(val: int, cap: int) -> int:
    p = 1
    while p * 2 <= cap and p * 2 <= val:
        p *= 2
    return p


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
    topo_modes: tuple[TopoMode, ...] = (),
    tagged_vids: frozenset[int] = frozenset(),
) -> tuple[CutCandidate, ...]:
    """Generate legal contraction candidates with G-tiling, topology coupling, and TDMA laws."""
    eff_c = 1 if (has_explicit_collectives and shape.sharded) else max(1, chips)
    cmodes = ("repl",) if eff_c == 1 else ("dp_m", "tp_n", "tp_k")
    t_specs: list[tuple[str, str, AxisCut | None, float, float, float]] = (
        [
            (tm.name, tm.tag, tm.cut, tm.weight_scale, tm.restore_scale, tm.compute_skew)
            for tm in topo_modes
        ]
        if topo_modes
        else [("", cm, None, 1.0, 1.0, 1.0) for cm in cmodes]
    )
    a_dt, o_dt = (a_ts.dtype if a_ts else "bf16"), (o_ts.dtype if o_ts else "bf16")
    w_def = "fp4" if shape.fp4 else ("fp8" if shape.fp8 else ("fp32" if shape.fp32 else "bf16"))
    w_dt = w_ts.dtype if w_ts else w_def
    a_eb, w_eb, o_eb = dtype_bytes(a_dt), dtype_bytes(w_dt), dtype_bytes(o_dt)
    w_hbm = (w_ts is None) or (w_ts.space == Space.HBM)
    rest0 = o_ts.restore_elems if o_ts else (shape.groups * shape.k * shape.n if shape.fp4 else 0)
    per_cl = machine.slices_per_chip // machine.clusters
    cl_opts = [("N", 2), ("K", 2), ("M", 2)] + ([("G", 2)] if shape.groups > 1 else [])
    sp_pairs = ((Space.DM, Space.DM), (Space.HBM, Space.DM), (Space.HBM, Space.HBM))
    tag_io = (
        bool(op.inputs and op.inputs[0] in tagged_vids),
        bool(op.outputs and op.outputs[0] in tagged_vids),
    )
    cands: list[CutCandidate] = []
    seen: set[str] = set()

    for topo_n, ctag, tcut, w_sc, r_sc, skew in t_specs:
        m_c = max(1, math.ceil(shape.m / eff_c)) if (tcut is None and ctag == "dp_m") else shape.m
        k_c = max(1, math.ceil(shape.k / eff_c)) if (tcut is None and ctag == "tp_k") else shape.k
        n_c = max(1, math.ceil(shape.n / eff_c)) if (tcut is None and ctag == "tp_n") else shape.n
        g_c = shape.groups
        w_b0 = (
            w_ts.weight_bytes
            if (w_ts and w_ts.weight_bytes > 0 and eff_c == 1)
            else max(1, math.ceil(g_c * k_c * n_c * w_eb))
        )
        w_b, rest = max(1, round(w_b0 * w_sc)), round(rest0 * r_sc)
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
            pm_hi = _pow2_le(m_l, 16)
            for pm in (1,) if pm_hi <= 1 else (1, pm_hi):
                rem = max(1, per_cl // pm)
                pn0 = _pow2_div(max(1, n_l // 8), rem)
                pk0 = _pow2_div(max(1, k_l // 16), max(1, rem // pn0))
                pk1 = _pow2_div(max(1, k_l // 16), min(32, rem))
                pn1 = _pow2_div(max(1, n_l // 8), max(1, rem // pk1))
                nk_opts = [("", pn0, pk0)] + (
                    [("_kb", pn1, pk1)] if (pn0 > 16 and (pn1, pk1) != (pn0, pk0)) else []
                )
                m_comp = max(m_c, math.ceil(m_l / pm) * pm * (cl_f if cl_ax == "M" else 1))
                for nk_s, pn, pk in nk_opts:
                    act_sl = min(machine.slices_per_chip, cl_f * pm * pn * pk)
                    o_act = min(machine.slices_per_chip, cl_f * pm * pn)
                    n_repl = (cl_f if cl_ax == "N" else 1) * pn
                    a_c, w_c, o_c = split_cuts(
                        (cl_ax, cl_f), (pm, pk, pn), ctag, eff_c, tcut, tag_io
                    )
                    w_pg = (k_l * n_l * w_eb * w_sc) / max(1, pk * pn * 1024.0)
                    g_tile = max(1, min(g_l, int(machine.trf_half_kib / max(0.25, w_pg))))
                    g_w = math.ceil(g_l / g_tile)
                    o_run = min(256, max(8, int(n_l * o_eb // max(1, pn))))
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
                        mt = "rt" if pm == 1 else f"pm{pm}"
                        sp_s = f"{a_sp.lower()}_{o_sp.lower()}"
                        pkey = f"{stat}_{mt}{nk_s}_c{cl_ax}_t{tr}_b{buf}_{sp_s}_{ctag}"
                        cn = f"{pkey}_r{er}"
                        if cn in seen:
                            continue
                        seen.add(cn)
                        flits = max(
                            1, math.ceil((er * n_l * o_eb) / max(1, pm * pn * machine.flit_bytes))
                        )
                        ru = k_reduction_us(machine, pk, cl_ax, cl_f, flits, tw)
                        use_tdma = False
                        if n_repl > 1 and a_b > 0 and (stat == "act" or a_sp == Space.DM):
                            fb = min(machine.flit_bytes, max(1, int((k_l * a_eb) // max(1, pk))))
                            b_us = act_broadcast_us(
                                machine,
                                a_eb,
                                er,
                                k_l,
                                (pm, pk, pn),
                                (cl_ax, cl_f),
                                mw,
                                fetch_bytes=fb,
                            )
                            if a_sp == Space.HBM and prefer_tdma_broadcast(
                                machine, b_us, a_b, n_repl, slice0=pk, fetch_bytes=fb
                            ):
                                use_tdma = True
                            else:
                                ru += b_us
                        vrf = min(
                            machine.vrf_kib,
                            max(1.0, (er * n_l * o_eb) / max(1, pm * pn * 1024.0)),
                        )
                        tv = (
                            (er * k_l * a_eb) / max(1, pm * pk * 1024.0)
                            if stat == "act"
                            else w_pg * g_tile
                        )
                        trf = min(float(machine.trf_total_kib), max(2.0, tv))
                        st, oi = build_contraction_steps(
                            machine,
                            shape,
                            (g_c, m_comp, k_c, n_c),
                            (a_b, w_b, o_b),
                            (act_sl, o_act, o_run, mw, tw, rest, n_repl),
                            (stat, buf, a_sp, o_sp, w_hbm, tr, ru, skew),
                            use_tdma_bcast=use_tdma,
                        )
                        at = ShapeTemplate(
                            a_sp, a_dt, (("Rows", m_c), ("K", k_c)), a_c, act_sl, 256, False, a_b
                        )
                        wt = ShapeTemplate(
                            Space.HBM if w_hbm else Space.DM,
                            w_dt,
                            (("K", k_c), ("N", n_c)),
                            w_c,
                            act_sl,
                            256,
                            not w_hbm,
                            w_b,
                        )
                        ot = ShapeTemplate(
                            o_sp, o_dt, (("Rows", m_c), ("N", n_c)), o_c, o_act, o_run, False, o_b
                        )
                        in_t: tuple[ShapeTemplate, ...] = (at, wt) if len(op.inputs) >= 2 else (at,)
                        if len(op.inputs) > 2:
                            pad = ShapeTemplate(Space.DM, "bf16", (), (), act_sl, 256)
                            in_t = (*in_t, *(pad for _ in range(len(op.inputs) - 2)))
                        out_t = tuple(ot for _ in op.outputs) or (ot,)
                        base_st = st
                        if eff_c >= 2 and tcut is None and ctag == "tp_k":
                            st, oi = monolithic_allreduce_steps(machine, base_st, o_b, eff_c)
                        cand = CutCandidate(
                            cn,
                            op.name,
                            in_t,
                            out_t,
                            st,
                            tuple(oi for _ in out_t),
                            sram,
                            trf,
                            vrf,
                            er,
                            buf,
                            pkey,
                            topo_n or ctag,
                        )
                        cands.append(cand)
                        if eff_c >= 2 and tcut is None:
                            cands.extend(
                                build_sp_collective_variants(
                                    machine,
                                    cand,
                                    base_st,
                                    ctag=ctag,
                                    eff_c=eff_c,
                                    a_b=a_b,
                                    o_b=o_b,
                                    n_c=n_c,
                                )
                            )
    return tuple(cands)
