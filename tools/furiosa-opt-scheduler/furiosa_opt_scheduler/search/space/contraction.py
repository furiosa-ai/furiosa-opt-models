"""Factorized TU contraction cut generator with memoization and ParetoFrontier."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple

from ...ir import program as pr
from ...machine import laws
from ...machine.spec import Machine
from . import factorize as fac
from .active_contraction import emit_active_contraction_modes
from .collective import SpCollectiveSpec, build_sp_collective_variants
from .contraction_modes import DEFAULT_OPTS, ContractionOptions, parse_contraction_opts
from .contraction_step import SliceWork, emit_slice
from .cuts import CutCandidate
from .loop_steps import align_resident_candidate, select_weight_spec
from .pareto import pareto_filter_candidates
from .topology import TopoMode
from .transfer_modes import emit_scale_restore


class PrecisionMode(NamedTuple):
    tag: str
    shape: pr.ContractionShape
    a_dtype: str
    w_dtype: str
    inline_quant: bool
    w_scale: float = 1.0
    scale_bcast: bool = False


def precision_modes(
    op: pr.Op, sh: pr.ContractionShape, adt: str, wdt: str
) -> tuple[PrecisionMode, ...]:
    rp = op.attrs.get("precisions")
    allow_wp = bool(op.attrs.get("allow_weight_packing", False))
    wp_attr = str(op.attrs.get("weight_packing", "")).lower()
    if not bool(op.attrs.get("allow_mixed_precision", False)) and not isinstance(rp, (list, tuple)):
        base = [
            PrecisionMode(
                "", sh, adt, wdt, False, 0.5 if wp_attr == "folded" else 1.0, wp_attr == "two_part"
            )
        ]
        if allow_wp:
            base.append(PrecisionMode("_folded", sh, adt, wdt, False, 0.5, False))
        return tuple(base)
    ms = tuple(str(p).lower() for p in rp) if isinstance(rp, (list, tuple)) else ("bf16", "fp8")
    out: list[PrecisionMode] = []
    for md in dict.fromkeys(ms):
        if md in ("fp8", "bf16", "grp_fp8"):
            is8 = md in ("fp8", "grp_fp8")
            tag = "_grpfp8" if md == "grp_fp8" else f"_{md}"
            dt = "fp8" if is8 else "bf16"
            ns = pr.ContractionShape(sh.m, sh.k, sh.n, sh.groups, is8, False, False, sh.sharded)
            out.append(PrecisionMode(tag, ns, dt, dt, is8 and adt.lower() != "fp8"))
    if allow_wp:
        out.append(PrecisionMode("_folded", sh, adt, wdt, False, 0.5, False))
    return tuple(out) or (PrecisionMode("", sh, adt, wdt, False),)


def pareto_filter(cands: list[CutCandidate] | tuple[CutCandidate, ...]) -> tuple[CutCandidate, ...]:
    return tuple(pareto_filter_candidates(cands))


def build_contractions(
    sh: pr.ContractionShape,
    m: Machine,
    ak: tuple[str, int] | None,
    wk: tuple[str, pr.Space, int] | None,
    ok: tuple[str, int, int] | None,
    n_io: tuple[int, int],
    chips: int,
    has_c: bool,
    tmodes: tuple[TopoMode, ...],
    tag_io: tuple[bool, bool],
    mixed: bool,
    rprec: tuple[str, ...] | None,
    rskew: float = 1.0,
    allow_wp: bool = False,
    wp_mode: str = "",
    opts: ContractionOptions = DEFAULT_OPTS,
    target_names: frozenset[str] | None = None,
    live_rows: int = 0,
) -> tuple[CutCandidate, ...]:
    attrs: dict[str, object] = {
        k: v
        for k, v in (
            ("allow_mixed_precision", mixed),
            ("precisions", rprec),
            ("allow_weight_packing", allow_wp),
            ("weight_packing", wp_mode),
        )
        if v
    }
    dum = pr.Op(
        "__tmpl__",
        "mm",
        pr.OpRole.PROJ,
        tuple(range(n_io[0])),
        tuple(range(n_io[1])),
        False,
        sh,
        pr.FrozenMapping(attrs),
    )
    eff_c = 1 if (has_c and sh.sharded) else max(1, chips)
    cms = ("repl",) if eff_c == 1 else ("dp_m", "tp_n", "tp_k")
    specs = tmodes or tuple(
        TopoMode("TP4", cm, pr.AxisCut("Repl", 1, "chip"), 1.0, 1.0, 1.0) for cm in cms
    )
    adt0, odt = (ak[0] if ak else "bf16"), (ok[0] if ok else "bf16")
    wdt0 = (
        wk[0]
        if wk
        else ("fp4" if sh.fp4 else ("fp8" if sh.fp8 else ("fp32" if sh.fp32 else "bf16")))
    )
    whbm = wk is None or wk[1] == pr.Space.HBM
    rest0 = ok[2] if ok else (sh.groups * sh.k * sh.n if sh.fp4 else 0)
    pcl = m.slices_per_chip // m.clusters
    cl_opts = (fac.ClusterSplit("N", 2), fac.ClusterSplit("K", 2), fac.ClusterSplit("M", 2))
    if sh.groups > 1:
        cl_opts = (*cl_opts, fac.ClusterSplit("G", 2))
    cands: list[CutCandidate] = []
    sp_meta: dict[str, SpCollectiveSpec] = {}
    seen: set[str] = set()
    for pm, tm in itertools.product(precision_modes(dum, sh, adt0, wdt0), specs):
        aeb, web, oeb = pr.dtype_bytes(pm.a_dtype), pr.dtype_bytes(pm.w_dtype), pr.dtype_bytes(odt)
        tc, tn = (tm.cut, tm.name) if tmodes else (None, "")
        mc = (
            max(1, math.ceil(pm.shape.m / eff_c)) if tc is None and tm.tag == "dp_m" else pm.shape.m
        )
        kc = (
            max(1, math.ceil(pm.shape.k / eff_c)) if tc is None and tm.tag == "tp_k" else pm.shape.k
        )
        nc = (
            max(1, math.ceil(pm.shape.n / eff_c)) if tc is None and tm.tag == "tp_n" else pm.shape.n
        )
        gc = pm.shape.groups
        is_sr = kc == 1 and nc == 1 and gc > 1
        use_k = (eff_c == 1 or is_sr) and not pm.tag
        wb0 = wk[2] if wk and wk[2] > 0 and use_k else max(1, math.ceil(gc * kc * nc * web))
        ab = ak[1] if ak and ak[1] > 0 and use_k else max(1, math.ceil(gc * mc * kc * aeb))
        ob = (
            ok[1]
            if ok and ok[1] > 0 and (eff_c == 1 or is_sr)
            else max(1, math.ceil(gc * mc * nc * oeb))
        )
        qu = (
            laws.ve(m, max(1, math.ceil((gc * mc * kc) / m.slices_per_chip))) * 0.5
            if pm.inline_quant
            else 0.0
        )
        if pm.scale_bcast:
            qu += 2.0 * (m.one_slice_load_us + m.sub_custom_bcast_256_small_us)
        nbs = (ab, max(1, round(wb0 * tm.weight_scale * pm.w_scale)), ob)
        dts = (pm.a_dtype, pm.w_dtype, odt)
        w = SliceWork(
            m,
            pm.shape,
            tm,
            tc,
            tn,
            eff_c,
            n_io,
            tag_io,
            whbm,
            (gc, mc, kc, nc),
            nbs,
            dts,
            round(rest0 * tm.restore_scale),
            qu,
            pm.tag,
            rskew,
            live_rows,
        )
        if kc == 1 and nc == 1 and gc > 1:
            emit_scale_restore(w, seen, cands, sp_meta)
            continue
        if (gc > 1 and opts.moe.active) or opts.hw.dp_head_proj or opts.hw.bf16_pair_parts > 0:
            emit_active_contraction_modes(
                w, seen, cands, sp_meta, opts=opts, target_names=target_names
            )
            continue
        for cl in cl_opts:
            if {"M": mc, "K": kc, "N": nc, "G": gc}[cl.axis] < cl.factor:
                continue
            cl_pat = f"_c{cl.axis}"
            if target_names is not None and not any(cl_pat in nm for nm in target_names):
                continue
            ml = math.ceil(mc / cl.factor) if cl.axis == "M" else mc
            kl = math.ceil(kc / cl.factor) if cl.axis == "K" else kc
            nl = math.ceil(nc / cl.factor) if cl.axis == "N" else nc
            for sl in fac.enumerate_slice_factors(ml, kl, nl, pcl, cl.factor, m, aeb, oeb):
                if target_names is not None:
                    kn_pat = f"k{sl.pk}_n{sl.pn}"
                    if not any(kn_pat in nm and cl_pat in nm for nm in target_names):
                        continue
                emit_slice(w, cl, sl, seen, cands, sp_meta)
        emit_active_contraction_modes(w, seen, cands, sp_meta, opts=opts, target_names=target_names)
    kept = pareto_filter(cands)
    if not sp_meta:
        return kept
    extra = [
        v
        for c in kept
        if c.name in sp_meta
        for v in build_sp_collective_variants(m, c, sp_meta[c.name])
    ]
    return pareto_filter((*kept, *extra))


cached_contractions = lru_cache(maxsize=4096)(build_contractions)


def contraction_candidates(
    op: pr.Op,
    shape: pr.ContractionShape,
    machine: Machine,
    *,
    a_ts: pr.TensorSpec | None,
    w_ts: pr.TensorSpec | None,
    o_ts: pr.TensorSpec | None,
    chips: int = 1,
    has_explicit_collectives: bool = False,
    topo_modes: tuple[TopoMode, ...] = (),
    tagged_vids: frozenset[int] = frozenset(),
    in_specs: Sequence[pr.TensorSpec | None] = (),
    target_names: frozenset[str] | None = None,
) -> tuple[CutCandidate, ...]:
    eff_w = w_ts if w_ts is not None else (select_weight_spec(in_specs) if in_specs else None)
    eff_specs: Sequence[pr.TensorSpec | None] = in_specs or (
        (a_ts, eff_w) if eff_w is not None else ((a_ts,) if a_ts is not None else ())
    )
    rp, raw_sk = op.attrs.get("precisions"), op.attrs.get("routing_skew", 1.0)
    ak = (a_ts.dtype, a_ts.nbytes) if a_ts else None
    wk = (eff_w.dtype, eff_w.space, eff_w.weight_bytes) if eff_w else None
    ok = (o_ts.dtype, o_ts.nbytes, o_ts.restore_elems) if o_ts else None
    tio = (
        bool(op.inputs and op.inputs[0] in tagged_vids),
        bool(op.outputs and op.outputs[0] in tagged_vids),
    )
    rprec = tuple(str(x) for x in rp) if isinstance(rp, (list, tuple)) else None
    mixed = bool(op.attrs.get("allow_mixed_precision", False))
    allow_wp = bool(op.attrs.get("allow_weight_packing", False))
    rskew = max(1.0, float(raw_sk)) if isinstance(raw_sk, (int, float)) else 1.0
    wp_mode, opts = str(op.attrs.get("weight_packing", "")).lower(), parse_contraction_opts(op)
    raw_lr = op.attrs.get("live_rows", 0)
    lr = raw_lr if type(raw_lr) is int and raw_lr > 0 else 0
    ts_fp8 = eff_w if eff_w is not None else a_ts
    is_f8 = ts_fp8 is not None and (ts_fp8.fp8 or pr.dtype_bytes(ts_fp8.dtype) == 1.0)
    eff_sh = replace(shape, fp8=True) if (not shape.fp8 and not shape.fp4 and is_f8) else shape
    n_io = (len(op.inputs), len(op.outputs))
    h = (eff_sh, machine, ak, wk, ok, n_io, chips, has_explicit_collectives)
    t = (topo_modes, tio, mixed, rprec, rskew, allow_wp, wp_mode, opts)
    base = cached_contractions(*h, *t, target_names=target_names, live_rows=lr)
    return tuple(align_resident_candidate(c, op.name, eff_specs) for c in base)
