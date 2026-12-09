"""Factorized TU contraction cut generator with memoization and ParetoFrontier."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple

from ...ir import program as pr
from ...machine import laws
from ...machine.spec import Machine
from . import factorize as fac
from .collective import SpCollectiveSpec, build_sp_collective_variants
from .contraction_step import SliceWork, emit_slice
from .cuts import CutCandidate, ParetoFrontier
from .topology import TopoMode


class PrecisionMode(NamedTuple):
    tag: str
    shape: pr.ContractionShape
    a_dtype: str
    w_dtype: str
    inline_quant: bool


def precision_modes(
    op: pr.Op, sh: pr.ContractionShape, adt: str, wdt: str
) -> tuple[PrecisionMode, ...]:
    rp = op.attrs.get("precisions")
    if not bool(op.attrs.get("allow_mixed_precision", False)) and not isinstance(rp, (list, tuple)):
        return (PrecisionMode("", sh, adt, wdt, False),)
    ms = tuple(str(p).lower() for p in rp) if isinstance(rp, (list, tuple)) else ("bf16", "fp8")
    out: list[PrecisionMode] = []
    for md in dict.fromkeys(ms):
        if md in ("fp8", "bf16"):
            is8 = md == "fp8"
            ns = pr.ContractionShape(sh.m, sh.k, sh.n, sh.groups, is8, False, False, sh.sharded)
            out.append(PrecisionMode(f"_{md}", ns, md, md, is8 and adt.lower() != "fp8"))
    return tuple(out) or (PrecisionMode("", sh, adt, wdt, False),)


def pareto_filter(cands: list[CutCandidate] | tuple[CutCandidate, ...]) -> tuple[CutCandidate, ...]:
    ord_c = sorted(
        cands, key=lambda c: (c.cp_us(), c.total_us(), c.sram_pages, abs(c.tile_rows - 64), c.name)
    )
    res = ParetoFrontier.filter_grouped(
        ord_c,
        lambda c: (
            c.boundary_key(),
            c.topology,
            c.name.split("_", 1)[0],
            c.step_skeleton(),
            c.output_steps,
        ),
        lambda c: (
            float(c.sram_pages),
            c.cp_us(),
            c.engine_us(pr.Engine.MAIN),
            c.engine_us(pr.Engine.DMA),
            c.engine_us(pr.Engine.SUB),
            c.engine_us(pr.Engine.COLLECTIVE),
            float(sum(s.hbm_bytes for s in c.steps)),
            float(sum(s.pcie_bytes for s in c.steps)),
        ),
    )
    return tuple(res)


@lru_cache(maxsize=4096)
def cached_contractions(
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
) -> tuple[CutCandidate, ...]:
    attrs: dict[str, object] = {}
    if mixed:
        attrs["allow_mixed_precision"] = True
    if rprec:
        attrs["precisions"] = rprec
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
        use_k = eff_c == 1 and not pm.tag
        wb0 = wk[2] if wk and wk[2] > 0 and use_k else max(1, math.ceil(gc * kc * nc * web))
        ab = ak[1] if ak and ak[1] > 0 and use_k else max(1, math.ceil(gc * mc * kc * aeb))
        ob = ok[1] if ok and ok[1] > 0 and eff_c == 1 else max(1, math.ceil(gc * mc * nc * oeb))
        qu = (
            laws.ve(m, max(1, math.ceil((gc * mc * kc) / m.slices_per_chip))) * 0.5
            if pm.inline_quant
            else 0.0
        )
        nbs = (ab, max(1, round(wb0 * tm.weight_scale)), ob)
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
        )
        for cl in cl_opts:
            if {"M": mc, "K": kc, "N": nc, "G": gc}[cl.axis] < cl.factor:
                continue
            ml = math.ceil(mc / cl.factor) if cl.axis == "M" else mc
            kl = math.ceil(kc / cl.factor) if cl.axis == "K" else kc
            nl = math.ceil(nc / cl.factor) if cl.axis == "N" else nc
            for sl in fac.enumerate_slice_factors(ml, kl, nl, pcl, cl.factor, m, aeb, oeb):
                emit_slice(w, cl, sl, seen, cands, sp_meta)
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
) -> tuple[CutCandidate, ...]:
    rp = op.attrs.get("precisions")
    ak = (a_ts.dtype, a_ts.nbytes) if a_ts else None
    wk = (w_ts.dtype, w_ts.space, w_ts.weight_bytes) if w_ts else None
    ok = (o_ts.dtype, o_ts.nbytes, o_ts.restore_elems) if o_ts else None
    tio = (
        bool(op.inputs and op.inputs[0] in tagged_vids),
        bool(op.outputs and op.outputs[0] in tagged_vids),
    )
    rprec = tuple(str(x) for x in rp) if isinstance(rp, (list, tuple)) else None
    mixed = bool(op.attrs.get("allow_mixed_precision", False))
    raw_sk = op.attrs.get("routing_skew", 1.0)
    rskew = max(1.0, float(raw_sk)) if isinstance(raw_sk, (int, float)) else 1.0
    n_io = (len(op.inputs), len(op.outputs))
    base = cached_contractions(
        shape,
        machine,
        ak,
        wk,
        ok,
        n_io,
        chips,
        has_explicit_collectives,
        topo_modes,
        tio,
        mixed,
        rprec,
        rskew,
    )
    return tuple(replace(c, op_name=op.name) for c in base)
