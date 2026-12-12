"""Per-slice geometry preparation and space-pair candidate emission for contractions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ...ir import program as pr
from ...machine import laws
from . import factorize as fac, stationarity as stn
from .collective import SpCollectiveSpec, monolithic_allreduce_steps
from .cuts import CutCandidate
from .loop_steps import SP_PAIRS, IoMap, SliceWork, build_contraction_steps as build_steps, build_io


@dataclass(frozen=True, slots=True)
class SliceGeom:
    aeb: float
    web: float
    oeb: float
    ml: int
    kl: int
    nl: int
    gl: int
    asl: int
    oact: int
    nrepl: int
    wrepl: int
    eff_sl_m: int
    wpg: float
    w_tiles: int
    gt: int
    gw: int
    orun: int
    srat: float
    uops: int
    ep_u: float
    fp8: bool
    narrow: bool
    fb: int
    live_mc: int
    live_ml: int
    ab_e: int
    ob_e: int
    w_trf_ovf: bool
    slabs: float
    sub_m: dict[str, float]
    ost_u: float
    s_ords: Sequence[str]
    io_by: dict[str, IoMap]
    mt: str
    tlocks: Sequence[fac.TileOption]
    need_ar: bool
    tp: str


@dataclass(frozen=True, slots=True)
class TilePlan:
    pfx: str
    knt: str
    stat: str
    buf: int
    tr: int
    eff_rows: int
    tw: int
    w_tiles: int
    w_pipe: bool
    w_stream: bool
    w_ovf: bool
    sram: int
    trf_kib: float
    vrf_kib: float
    bu: float
    t_ok: bool
    mac_k: float
    extra_main_us: float
    spill_us: float
    wdb_k: int
    wdu_k: float
    moe_pre: float
    moe_post: float
    io_m: IoMap


def build_slice_geom(w: SliceWork, cl: fac.ClusterSplit, sl: fac.SliceFactor) -> SliceGeom:
    m, (gc, mc, kc, nc), (ab, wb, ob) = w.m, w.dims, w.nbs
    aeb, web, oeb = (pr.dtype_bytes(d) for d in w.dts)
    ml = math.ceil(mc / cl.factor) if cl.axis == "M" else mc
    kl = math.ceil(kc / cl.factor) if cl.axis == "K" else kc
    nl = math.ceil(nc / cl.factor) if cl.axis == "N" else nc
    gl = math.ceil(gc / cl.factor) if cl.axis == "G" else gc
    asl = min(m.slices_per_chip, cl.factor * sl.pm * sl.pn * sl.pk)
    oact = min(m.slices_per_chip, cl.factor * sl.pm * sl.pn)
    nrepl = (cl.factor if cl.axis == "N" else 1) * sl.pn
    wrepl = (cl.factor if cl.axis == "M" else 1) * sl.pm
    sl_m = math.ceil(ml / sl.pm)
    eff_sl_m = max(m.tu_min_m_rows, sl_m) if (sl.pm > 1 or mc < m.tu_min_m_rows) else sl_m
    mcomp = max(mc, eff_sl_m * sl.pm * (cl.factor if cl.axis == "M" else 1))
    wpg = (kl * nl * web * w.tm.weight_scale) / max(1, sl.pk * sl.pn * 1024.0)
    w_tiles = max(1, math.ceil(wpg / m.trf_half_kib)) if w.sh.groups == 1 else 1
    gt = max(1, min(gl, int(m.trf_half_kib / max(0.25, wpg))))
    gw, orun = math.ceil(gl / gt), min(256, max(8, int(nl * oeb // max(1, sl.pn))))
    srat = m.slices_per_chip / max(1, asl)
    ncomp = max(nc, m.tu_min_n_cols) if (w.sh.groups == 1 and nc < m.tu_min_n_cols) else nc
    uops = round(gc * mcomp * kc * ncomp * srat)
    ep_u = laws.ve(m, max(1, math.ceil((gc * mcomp * nc) / m.slices_per_chip))) * 0.25
    fp8, narrow = (w.sh.fp8 or w.sh.fp4), (w.sh.fp8 or w.sh.fp4 or aeb <= 1.0)
    fb = min(m.flit_bytes, max(1, int((kl * aeb) // max(1, sl.pk))))
    live_mc = min(mc, w.live_rows) if w.live_rows > 0 else mc
    live_ml = math.ceil(live_mc / cl.factor) if cl.axis == "M" else live_mc
    lrat = live_mc / max(1, mc)
    ab_e, ob_e = (round(ab * lrat), round(ob * lrat)) if live_mc < mc else (ab, ob)
    w_slices = max(1, (cl.factor if cl.axis in ("K", "N", "G") else 1) * sl.pk * sl.pn)
    w_trf_ovf = w.sh.groups == 1 and (wb / (m.slices_per_chip * 1024.0)) > m.trf_total_kib
    w_den = w_slices if (w.sh.groups == 1 and nc < 64) else max(1, asl)
    slabs = max(0.05, (wb / w_den) / m.slab_bytes)
    act_sub = (
        laws.sto_trf(m, stn.act_trf_slabs(m, ab_e, asl), stationary=True)
        if w.sh.groups == 1
        else laws.sto_trf(m, slabs)
    )
    sub_m = {"act": act_sub, "wei": laws.sto_trf(m, slabs, stationary=True)}
    ost_u = (
        laws.strided_view_transfer_us(m, ob_e, slice_stride_bytes=orun, is_store=True).latency_us
        if (0 < ob_e <= 131_072 and orun <= 128)
        else (laws.store(m, ob_e, orun, active_slices=oact) if ob_e > 0 else 0.0)
    )
    s_ords = ("k_inner", "n_inner") if (sl.pk > 1 and sl.pn > 1) else ("k_inner",)
    io_by: dict[str, IoMap] = {}
    for so in s_ords:
        bc = fac.split_cuts(cl, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io, so)
        ac_s = stn.act_cuts(bc.act, bc.weight, bc.out, ml=ml, pm=sl.pm, pk=sl.pk)
        wc_s = stn.wei_cuts(bc.act, bc.weight, bc.out, w_tiles=w_tiles, pk=sl.pk, pn=sl.pn)
        io_by[f"{so}:act"] = build_io(w, fac.ContractionCuts(*ac_s), asl, oact, orun)
        io_by[f"{so}:wei"] = build_io(w, fac.ContractionCuts(*wc_s), asl, oact, orun)
    mt, tlocks = ("rt" if sl.pm == 1 else f"pm{sl.pm}"), fac.tr_lock_opts(ml, gl, gc > 1)
    need_ar, tp = (w.eff_c >= 2 and w.tcut is None and w.tm.tag == "tp_k"), (w.topo or w.tm.tag)
    return SliceGeom(
        aeb,
        web,
        oeb,
        ml,
        kl,
        nl,
        gl,
        asl,
        oact,
        nrepl,
        wrepl,
        eff_sl_m,
        wpg,
        w_tiles,
        gt,
        gw,
        orun,
        srat,
        uops,
        ep_u,
        fp8,
        narrow,
        fb,
        live_mc,
        live_ml,
        ab_e,
        ob_e,
        w_trf_ovf,
        slabs,
        sub_m,
        ost_u,
        s_ords,
        io_by,
        mt,
        tlocks,
        need_ar,
        tp,
    )


def emit_sp_pairs(
    w: SliceWork,
    g: SliceGeom,
    tp: TilePlan,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
) -> None:
    m, (_, mc, _, nc) = w.m, w.dims
    for asp, osp in SP_PAIRS:
        pk = f"{tp.pfx}_{asp.lower()}_{osp.lower()}_{w.tm.tag}"
        cn = f"{pk}{tp.knt}_r{tp.eff_rows}"
        if cn in seen:
            continue
        seen.add(cn)
        a_on = tp.stat == "act" or asp == pr.Space.DM
        use_t = tp.bu > 0.0 and a_on and asp == pr.Space.HBM and tp.t_ok
        badd = 0.0 if use_t else (tp.bu if a_on else 0.0)
        brst = (tp.stat == "wei" or use_t) and g.nrepl > 1
        has_a = asp == pr.Space.HBM and g.ab_e > 0
        au = (
            (laws.burst(m, g.ab_e, fanout=g.nrepl) if brst else laws.gather(m, g.ab_e))
            if has_a
            else 0.0
        )
        adb = (g.ab_e * g.nrepl if brst else g.ab_e) if has_a else 0
        ovf_c = max(1, math.ceil(mc / 256)) if tp.w_ovf else 1
        sub_u = laws.sto_trf(m, g.slabs * ovf_c, stationary=False) if tp.w_ovf else g.sub_m[tp.stat]
        mac_eff = (
            (tp.mac_k * 1.95 if tp.w_ovf else tp.mac_k)
            + badd
            + tp.extra_main_us
            + (0.0 if tp.wdb_k > 0 else tp.spill_us)
        )
        bch = build_steps(
            tp.buf,
            max(tp.tw, tp.w_tiles) if (tp.buf == 2 and (tp.w_pipe or tp.w_stream)) else tp.tw,
            tp.wdu_k * ovf_c + (tp.spill_us if tp.wdb_k > 0 else 0.0),
            tp.wdb_k * ovf_c,
            au,
            adb,
            sub_u,
            mac_eff,
            g.ost_u,
            g.ob_e,
            g.ep_u,
            osp,
            tp.tr,
            tp.moe_pre,
            tp.moe_post,
            tp.w_ovf,
        )
        ch = monolithic_allreduce_steps(m, bch.steps, g.ob_e, w.eff_c) if g.need_ar else bch
        inc, outc = tp.io_m[(asp, osp)]
        args = (cn, "__tmpl__", inc, outc, ch.steps, (ch.out_idx,) * len(outc), tp.sram)
        cands.append(CutCandidate(*args, tp.trf_kib, tp.vrf_kib, tp.eff_rows, tp.buf, pk, g.tp))
        if w.eff_c >= 2 and w.tcut is None:
            sp_meta[cn] = SpCollectiveSpec(bch.steps, w.tm.tag, w.eff_c, g.ab_e, g.ob_e, nc)
