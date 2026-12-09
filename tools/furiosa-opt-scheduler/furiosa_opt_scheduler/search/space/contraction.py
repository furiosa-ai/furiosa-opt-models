"""Factorized TU contraction cut generator: (pm,pk,pn), slice_order, tiling, RowW, and PPC."""

from __future__ import annotations

import math

from ...ir.program import AxisCut, ContractionShape, Op, Space, TensorSpec, dtype_bytes
from ...machine import laws
from ...machine.spec import Machine
from .collective import build_sp_collective_variants
from .contraction_emit import emit_slice_candidates, pareto_pre_filter
from .cuts import CutCandidate, Step
from .factorize import enumerate_slice_factors, precision_modes, tr_lock_opts
from .topology import TopoMode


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
    """Generate factorized legal contraction candidates with exact Pareto pre-filtering."""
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
    a_dt0, o_dt = (a_ts.dtype if a_ts else "bf16"), (o_ts.dtype if o_ts else "bf16")
    w_def = "fp4" if shape.fp4 else ("fp8" if shape.fp8 else ("fp32" if shape.fp32 else "bf16"))
    w_dt0 = w_ts.dtype if w_ts else w_def
    w_hbm = (w_ts is None) or (w_ts.space == Space.HBM)
    rest0 = o_ts.restore_elems if o_ts else (shape.groups * shape.k * shape.n if shape.fp4 else 0)
    per_cl = machine.slices_per_chip // machine.clusters
    cl_opts = [("N", 2), ("K", 2), ("M", 2)] + ([("G", 2)] if shape.groups > 1 else [])
    tag_io = (
        bool(op.inputs and op.inputs[0] in tagged_vids),
        bool(op.outputs and op.outputs[0] in tagged_vids),
    )
    cands: list[CutCandidate] = []
    sp_meta: dict[str, tuple[tuple[Step, ...], str, int, int, int]] = {}
    seen: set[str] = set()

    for p_tag, eff_sh, a_dt, w_dt, inline_q in precision_modes(op, shape, a_dt0, w_dt0):
        a_eb, w_eb, o_eb = dtype_bytes(a_dt), dtype_bytes(w_dt), dtype_bytes(o_dt)
        for topo_n, ctag, tcut, w_sc, r_sc, skew in t_specs:
            m_c = (
                max(1, math.ceil(eff_sh.m / eff_c))
                if (tcut is None and ctag == "dp_m")
                else eff_sh.m
            )
            k_c = (
                max(1, math.ceil(eff_sh.k / eff_c))
                if (tcut is None and ctag == "tp_k")
                else eff_sh.k
            )
            n_c = (
                max(1, math.ceil(eff_sh.n / eff_c))
                if (tcut is None and ctag == "tp_n")
                else eff_sh.n
            )
            g_c = eff_sh.groups
            w_b0 = (
                w_ts.weight_bytes
                if (w_ts and w_ts.weight_bytes > 0 and eff_c == 1 and not p_tag)
                else max(1, math.ceil(g_c * k_c * n_c * w_eb))
            )
            w_b, rest = max(1, round(w_b0 * w_sc)), round(rest0 * r_sc)
            a_b = (
                a_ts.nbytes
                if (a_ts and a_ts.nbytes > 0 and eff_c == 1 and not p_tag)
                else max(1, math.ceil(g_c * m_c * k_c * a_eb))
            )
            o_b = (
                o_ts.nbytes
                if (o_ts and o_ts.nbytes > 0 and eff_c == 1)
                else max(1, math.ceil(g_c * m_c * n_c * o_eb))
            )
            q_us = (
                laws.ve(machine, max(1, math.ceil((g_c * m_c * k_c) / machine.slices_per_chip)))
                * 0.5
                if inline_q
                else 0.0
            )
            meta = (topo_n, ctag, tcut, eff_c, tag_io, w_hbm, rest, w_sc, skew, q_us, p_tag)
            for cl_ax, cl_f in cl_opts:
                if {"M": m_c, "K": k_c, "N": n_c, "G": g_c}[cl_ax] < cl_f:
                    continue
                m_l = math.ceil(m_c / cl_f) if cl_ax == "M" else m_c
                k_l = math.ceil(k_c / cl_f) if cl_ax == "K" else k_c
                n_l = math.ceil(n_c / cl_f) if cl_ax == "N" else n_c
                g_l = math.ceil(g_c / cl_f) if cl_ax == "G" else g_c
                tr_locks = tr_lock_opts(m_l, g_l, g_c > 1)
                for sl in enumerate_slice_factors(m_l, k_l, n_l, per_cl, cl_f, machine, a_eb, o_eb):
                    emit_slice_candidates(
                        op,
                        eff_sh,
                        machine,
                        (cl_ax, cl_f),
                        sl,
                        (m_l, k_l, n_l, g_l),
                        (g_c, m_c, k_c, n_c),
                        (a_b, w_b, o_b),
                        (a_dt, w_dt, o_dt),
                        (a_eb, w_eb, o_eb),
                        meta,
                        tr_locks,
                        seen,
                        cands,
                        sp_meta,
                    )

    kept = pareto_pre_filter(cands)
    if not sp_meta:
        return kept
    extra = [
        v
        for cand in kept
        if cand.name in sp_meta
        for v in build_sp_collective_variants(
            machine,
            cand,
            sp_meta[cand.name][0],
            ctag=sp_meta[cand.name][1],
            eff_c=eff_c,
            a_b=sp_meta[cand.name][2],
            o_b=sp_meta[cand.name][3],
            n_c=sp_meta[cand.name][4],
        )
    ]
    return pareto_pre_filter((*kept, *extra))
