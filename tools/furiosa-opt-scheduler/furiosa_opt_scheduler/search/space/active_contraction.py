"""Active contraction search-space candidates: small-batch FP8 DpPair and BandOuter vs SlabOuter."""

from __future__ import annotations

import math

from ...ir import program as pr
from ...ir.program import Engine, Space
from ...machine import broadcast_rmw_laws as brl, fusion_laws as fl, laws
from ...machine.routing_laws import RING_MAX_IN, ring_broadcast_us, spread_chunk
from . import factorize as fac
from .collective import SpCollectiveSpec, StepChain, monolithic_allreduce_steps
from .contraction_hw import emit_hw_modes
from .contraction_modes import (
    DEFAULT_OPTS,
    ContractionOptions,
    emit_moe_dispatch,
    emit_rowgroup_modes,
)
from .cuts import CutCandidate, Step
from .loop_steps import SP_PAIRS, SliceWork, build_contraction_steps, build_io
from .sp2_modes import emit_sp2_modes


def build_banded_steps(
    tw: int,
    wdu: float,
    wdb: int,
    stage_u: float,
    a_hbm: int,
    sub_u: float,
    mac_u: float,
    ost_u: float,
    ob: int,
    ep_u: float,
    osp: Space,
) -> StepChain:
    """Emit double-buffered multi-pass contraction steps with explicit broadcast staging."""
    eff_tw = max(2, tw)
    f0, f1 = 1.0 / eff_tw, (eff_tw - 1.0) / eff_tw
    wb0, ab0 = math.ceil(wdb * f0), math.ceil(a_hbm * f0)
    st: list[Step] = [Step("w_dma_pro", Engine.DMA, wdu * f0, (), (1,), 0, wb0)]
    pro, bdy = [0], []
    if stage_u > 0.0:
        st.append(Step("bcast_stage_pro", Engine.DMA, stage_u * f0, (), (0,), 0, ab0))
        pro.append(len(st) - 1)
    st.append(Step("w_dma_body", Engine.DMA, wdu * f1, (0,), (1,), 0, max(0, wdb - wb0)))
    bdy.append(len(st) - 1)
    if stage_u > 0.0:
        s_dep = (pro[1], bdy[-1])
        st.append(
            Step("bcast_stage_body", Engine.DMA, stage_u * f1, s_dep, (0,), 0, max(0, a_hbm - ab0))
        )
        bdy.append(len(st) - 1)
    st.append(Step("sto_trf", Engine.SUB, sub_u, tuple(pro), (1,)))
    st.append(Step("mac_body", Engine.MAIN, mac_u * f1, tuple(pro), (0, 1)))
    st.append(Step("mac_tail", Engine.MAIN, mac_u * f0, (*bdy, len(st) - 1), (0, 1)))
    oi = len(st) - 1
    if osp == Space.HBM and ob > 0:
        st.append(Step("o_store", Engine.DMA, ost_u, (oi,), (), 0, ob))
        oi = len(st) - 1
    elif ep_u > 0.0:
        st.append(Step("epilogue", Engine.MAIN, ep_u, (oi,), ()))
        oi = len(st) - 1
    return StepChain(tuple(st), oi)


def emit_dp_pair_modes(
    w: SliceWork,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
    *,
    ep_u: float,
    need_ar: bool,
    tp: str,
) -> None:
    m, (_, mc, kc, nc), (ab, wb, ob) = w.m, w.dims, w.nbs
    _, web, oeb = (pr.dtype_bytes(d) for d in w.dts)
    cl_n, nl, pcl = fac.ClusterSplit("N", 2), math.ceil(nc / 2), m.slices_per_chip // m.clusters
    pk = fac.pow2_divs(max(1, kc // 8), min(32, pcl))[-1]
    pn = fac.pow2_divs(max(1, nl // 8), max(1, pcl // pk))[-1]
    sl = fac.SliceFactor(1, pk, pn)
    asl, oact = min(m.slices_per_chip, 2 * pk * pn), min(m.slices_per_chip, 2 * pn)
    orun = min(256, max(8, int(nl * oeb // max(1, pn))))
    cuts = fac.split_cuts(cl_n, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io, "k_inner")
    io_m = build_io(w, cuts, asl, oact, orun)
    dp_c = brl.dp_pair_and_hybrid_layer_us(
        m,
        live_rows=mc,
        passes=2,
        clusters=m.clusters,
        weight_bytes_per_layer=2 * wb,
        sharding="dp_pair",
    )
    wdb, wdu = dp_c.effective_weight_bytes, min(dp_c.weight_dma_us, laws.gather(m, wb))
    uops = round(
        max(m.tu_min_m_rows, mc) * kc * max(nc, m.tu_min_n_cols) * (m.slices_per_chip / max(1, asl))
    )
    w_tiles = max(1, math.ceil((kc * nl * web) / max(1, pk * pn * 1024.0 * m.trf_half_kib)))
    tw, buf = (max(8, min(w_tiles * 4, 16)), 2) if w_tiles > 1 else (1, 1)
    mac_u = laws.mac(m, uops, fp8=True, tu_cmds=w_tiles) + w.qus + ep_u + m.core_sync_us
    sub_u = laws.sto_trf(m, max(0.05, (wdb / max(1, asl)) / m.slab_bytes), stationary=True)
    ost_u = laws.store(m, ob, orun, active_slices=oact) if ob > 0 else 0.0
    for asp, osp in SP_PAIRS:
        cn = f"dp_pair_k{pk}_n{pn}_cN{w.ptag}_b{buf}_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
        if cn in seen:
            continue
        seen.add(cn)
        au = laws.gather(m, ab) if (asp == Space.HBM and ab > 0) else 0.0
        adb = ab if (asp == Space.HBM and ab > 0) else 0
        bch = build_contraction_steps(
            buf, tw, wdu, wdb, au, adb, sub_u, mac_u, ost_u, ob, ep_u, osp, mc
        )
        ch = monolithic_allreduce_steps(m, bch.steps, ob, w.eff_c) if need_ar else bch
        inc, outc = io_m[(asp, osp)]
        args = (
            cn,
            "__tmpl__",
            inc,
            outc,
            ch.steps,
            (ch.out_idx,) * len(outc),
            4 if buf == 2 else 3,
        )
        cands.append(
            CutCandidate(*args, float(m.trf_half_kib), 4.0, mc, buf, cn, tp, "generated", "dp_pair")
        )
        if w.eff_c >= 2 and w.tcut is None:
            sp_meta[cn] = SpCollectiveSpec(bch.steps, w.tm.tag, w.eff_c, ab, ob, nc)


def emit_active_contraction_modes(
    w: SliceWork,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
    *,
    opts: ContractionOptions = DEFAULT_OPTS,
    target_names: frozenset[str] | None = None,
) -> None:
    """Emit small-batch FP8 DpPair, MoE SuperGroup/single-expert, ReadRowGroups, and Band/Slab."""
    m, (gc, mc, kc, nc), (ab, wb, ob) = w.m, w.dims, w.nbs
    if gc > 1:
        emit_moe_dispatch(w, seen, cands, sp_meta, opts=opts, target_names=target_names)
        return
    if not w.whbm or wb <= 0:
        return
    aeb, _, oeb = (pr.dtype_bytes(d) for d in w.dts)
    fp8 = w.sh.fp8 or w.dts[1].lower() == "fp8"
    need_ar, tp = (w.eff_c >= 2 and w.tcut is None and w.tm.tag == "tp_k"), (w.topo or w.tm.tag)
    ep_u = laws.ve(m, max(1, math.ceil((mc * nc) / m.slices_per_chip))) * 0.25
    emit_rowgroup_modes(w, seen, cands, sp_meta, ep_u=ep_u, need_ar=need_ar, tp=tp, opts=opts)
    emit_hw_modes(w, seen, cands, sp_meta, ep_u=ep_u, need_ar=need_ar, tp=tp, hw=opts.hw)
    if opts.hw.dp_head_proj:
        return
    emit_sp2_modes(w, seen, cands, sp_meta, tp=tp, sp2=opts.sp2)

    want_dp = target_names is None or any("dp_pair" in nm for nm in target_names)
    if (
        want_dp
        and mc <= 32
        and fp8
        and not w.sh.fp4
        and m.clusters >= 2
        and nc >= 2 * m.tu_min_n_cols
    ):
        emit_dp_pair_modes(w, seen, cands, sp_meta, ep_u=ep_u, need_ar=need_ar, tp=tp)

    passes = (
        opts.passes_override
        if opts.passes_override > 0
        else max(1, math.ceil(wb / (m.slices_per_chip * 4 * m.sram_page_bytes)))
    )
    want_bs = target_names is None or any(
        ("band_outer" in nm or "slab_outer" in nm) for nm in target_names
    )
    if not (want_bs and passes > 1 and mc > 64 and nc >= 2 * m.tu_min_n_cols):
        return
    bands, rt_l = max(2, math.ceil(mc / 64)), opts.routing_mode.lower().strip()
    is_ring = (rt_l == "ring") or (not rt_l and kc <= RING_MAX_IN)
    cl_n, nl, pcl = fac.ClusterSplit("N", 2), math.ceil(nc / 2), m.slices_per_chip // m.clusters
    pn = fac.pow2_divs(max(1, nl // 8), min(64, pcl))[-1]
    pk = fac.pow2_divs(max(1, kc // max(4, round(8 / max(0.5, aeb)))), max(1, pcl // pn))[-1]
    pm = fac.pow2_divs(max(1, mc // 16), max(1, min(4, pcl // (pk * pn))))[-1]
    sl = fac.SliceFactor(pm, pk, pn)
    asl, oact = min(m.slices_per_chip, 2 * pm * pk * pn), min(m.slices_per_chip, 2 * pm * pn)
    orun = min(256, max(8, int(nl * oeb // max(1, pn))))
    cuts = fac.split_cuts(cl_n, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io, "k_inner")
    io_m = build_io(w, cuts, asl, oact, orun)
    tw, wt_u = bands * passes, laws.gather(m, wb)
    uops = round(mc * kc * nc * (m.slices_per_chip / max(1, asl)))
    mac_base = (
        laws.mac(m, uops, fp8=(fp8 or w.sh.fp4), fp32=w.sh.fp32, tu_cmds=tw)
        + w.qus
        + m.core_sync_us
    )
    sub_u = laws.sto_trf(m, max(0.05, (wb / max(1, asl)) / m.slab_bytes), stationary=True)
    ost_u = laws.store(m, ob, orun, active_slices=oact) if ob > 0 else 0.0
    bscale = max(0.1, (64 * kc * aeb) / (64.0 * 5120.0 * 2.0))
    fl_bo = fl.band_outer_and_shared_kv_window_us(
        m,
        projections=1,
        bands=bands,
        passes=passes,
        slab_outer=False,
        stage_via_hbm=True,
        bcast_scale=bscale,
    )
    fl_so = fl.band_outer_and_shared_kv_window_us(
        m,
        projections=1,
        bands=bands,
        passes=passes,
        slab_outer=True,
        stage_via_hbm=True,
        bcast_scale=bscale,
    )
    cs = spread_chunk(kc)
    ring_u = ring_broadcast_us(m, cs, rows=min(64, mc), source_slices=min(256, max(1, kc // cs)))
    for mode in ("band_outer", "slab_outer"):
        for asp, osp in SP_PAIRS:
            cn = (
                f"{mode}_k{pk}_n{pn}_cN_p{passes}{w.ptag}_b2_"
                f"{asp.lower()}_{osp.lower()}_{w.tm.tag}_r64"
            )
            if cn in seen:
                continue
            seen.add(cn)
            hbm_a = ab if (asp == Space.HBM and ab > 0) else 0
            a_ld = laws.gather(m, ab) if hbm_a > 0 else 0.0
            if mode == "band_outer":
                wdu = wt_u + (bands - 1) * passes * m.gather_start_us
                st_u = (
                    a_ld
                    + laws.burst(m, ab, fanout=2)
                    + fl_bo.logical_broadcasts * (m.sync_us + m.tu_start_us)
                )
                mac_u = mac_base
            elif is_ring:
                wdu, st_u = wt_u, a_ld
                mac_u = mac_base + max(0.0, ring_u - wt_u / max(1, passes)) + passes * m.sync_us
            else:
                wdu = wt_u
                st_u = (
                    a_ld
                    + passes * laws.burst(m, ab, fanout=2)
                    + fl_so.logical_broadcasts * (m.sync_us + m.tu_start_us)
                    + fl_so.slab_outer_penalty_us
                )
                mac_u = mac_base
            bch = build_banded_steps(tw, wdu, wb, st_u, hbm_a, sub_u, mac_u, ost_u, ob, ep_u, osp)
            ch = monolithic_allreduce_steps(m, bch.steps, ob, w.eff_c) if need_ar else bch
            inc, outc = io_m[(asp, osp)]
            args = (cn, "__tmpl__", inc, outc, ch.steps, (ch.out_idx,) * len(outc), 6)
            cands.append(
                CutCandidate(*args, float(m.trf_total_kib), 4.0, 64, 2, cn, tp, "generated", mode)
            )
            if w.eff_c >= 2 and w.tcut is None:
                sp_meta[cn] = SpCollectiveSpec(bch.steps, w.tm.tag, w.eff_c, ab, ob, nc)
