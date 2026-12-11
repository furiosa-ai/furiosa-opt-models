"""Per-slice contraction candidate step emission and I/O ShapeTemplate synthesis."""

from __future__ import annotations

import itertools
import math

from ...ir import program as pr
from ...machine import kernel_laws as kl_laws, laws
from . import factorize as fac
from .collective import SpCollectiveSpec, monolithic_allreduce_steps
from .contraction_modes import fp8_dpe_factor
from .cuts import CutCandidate
from .loop_steps import (
    SP_PAIRS,
    SliceWork as SliceWork,
    build_contraction_steps as build_steps,
    build_io,
)


def emit_slice(
    w: SliceWork,
    cl: fac.ClusterSplit,
    sl: fac.SliceFactor,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
) -> None:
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
    w_slices = max(1, (cl.factor if cl.axis in ("K", "N", "G") else 1) * sl.pk * sl.pn)
    w_trf_ovf = w.sh.groups == 1 and (wb / (m.slices_per_chip * 1024.0)) > m.trf_total_kib
    w_den = w_slices if (w.sh.groups == 1 and nc < 64) else max(1, asl)
    slabs = max(0.05, (wb / w_den) / m.slab_bytes)
    sub_m = {"act": laws.sto_trf(m, slabs), "wei": laws.sto_trf(m, slabs, stationary=True)}
    ost_u = (
        laws.strided_view_transfer_us(m, ob, slice_stride_bytes=orun, is_store=True).latency_us
        if (0 < ob <= 131_072 and orun <= 128)
        else (laws.store(m, ob, orun, active_slices=oact) if ob > 0 else 0.0)
    )
    s_ords = ("k_inner", "n_inner") if (sl.pk > 1 and sl.pn > 1) else ("k_inner",)
    io_by = {
        so: build_io(
            w, fac.split_cuts(cl, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io, so), asl, oact, orun
        )
        for so in s_ords
    }
    mt, tlocks = ("rt" if sl.pm == 1 else f"pm{sl.pm}"), fac.tr_lock_opts(ml, gl, gc > 1)
    need_ar, tp = (w.eff_c >= 2 and w.tcut is None and w.tm.tag == "tp_k"), (w.topo or w.tm.tag)
    for so, topt, stat, buf in itertools.product(s_ords, tlocks, ("act", "wei"), (1, 2)):
        tr, lk = topt.tile_rows, topt.lockstep
        rb = fac.moe_row_block_law(ml, gl, tr, stat, lockstep=lk, routing_skew=w.rskew)
        btw = math.ceil(gl / min(gl, lk)) * rb.m_waves if lk > 1 else rb.m_waves * gw
        w_pipe = stat == "wei" and w_tiles > 1 and mc <= m.tu_min_m_rows
        if buf == 2 and btw < 2 and not w_pipe:
            continue
        rf4 = laws.fp4_restore(m, round(w.rest * rb.restore_mult * srat)) if w.rest else 0.0
        g_rm = w.sh.groups > 1 and rb.restore_mult > 1.0
        wm = rb.restore_mult if g_rm else (rb.m_waves if stat == "act" else 1)
        wdb0 = round(wb * wm) if w.whbm else 0
        wdb, wdu, w_bc = kl_laws.weight_repl_fetch_us(
            m,
            wdb0,
            wb,
            wrepl,
            sl.pk,
            sl.pn,
            asl,
            grouped=w.sh.groups > 1,
            groups=gc,
            kc=kc,
            nc=nc,
            web=web,
        )
        w_res_fetch = (wdb, wdu, w_bc)
        if stat == "act" and w.sh.groups == 1 and w.whbm and rb.m_waves > 1:
            w_res_fetch = kl_laws.weight_repl_fetch_us(
                m, wb, wb, wrepl, sl.pk, sl.pn, asl, kc=kc, nc=nc, web=web
            )
        sot, s0 = ("_ni", 1) if so == "n_inner" else ("", sl.pk)
        kbt = "_kb" if (sl.pk >= 16 and sl.pk > sl.pn and so == "k_inner") else ""
        io_m = io_by[so]
        moe_pre, moe_post = kl_laws.moe_stage_costs(
            m,
            w.sh.groups,
            mc,
            kc,
            nc,
            ab,
            ob,
            aeb,
            oeb,
            sl.pn,
            w.rskew,
            web=web,
            explicit_routing=w.tcut is not None,
        )
        for kn in fac.kn_tiles(rb.eff_rows, kl, nl, sl, aeb, oeb, stat, wpg, gt, m):
            kt, nt = kn.k_tiles, kn.n_tiles
            tw = btw * kt * nt
            p1 = fac.ppc_bank_penalty_us(m, kl, aeb, sl.pk, tw, narrow, 1)
            fl = max(
                1, math.ceil((rb.eff_rows * (nl / nt) * oeb) / max(1, sl.pm * sl.pn * m.flit_bytes))
            )
            ru0 = max(
                fac.k_reduction_us(m, sl.pk, cl.axis, cl.factor, fl, tw, pn=sl.pn, slice_order=so),
                kl_laws.reduction_axis_placement_us(
                    m,
                    ob,
                    sl.pk,
                    outer_stride=(sl.pn if so == "n_inner" else 1),
                    waves=rb.m_waves,
                    cross_cluster=(cl.axis == "K" and cl.factor > 1),
                ),
            )
            nar_u = kl_laws.narrow_proj_dmn_us(
                m, ab, ob, kc, nc, nrepl, rb.m_waves, grouped=w.sh.groups > 1
            )
            mwn = rb.m_waves * nt
            bu = (
                fac.act_broadcast_us(m, aeb, rb.eff_rows, kl, sl, cl, mwn, fb, so)
                if nrepl > 1 and ab
                else 0.0
            )
            t_ok = bu > 0.0 and fac.prefer_tdma_broadcast(
                m, bu, ab, nrepl, slice0=s0, fetch_bytes=fb
            )
            tw_c = tw + (min(w_tiles, 16) - 1) if (stat == "wei" and w_tiles > 1) else tw
            k_sl, n_sl = max(1, kl // max(1, sl.pk * kt)), max(1, nl // max(1, sl.pn * nt))
            dpe = fp8_dpe_factor(k_sl, n_sl, fp8=w.sh.fp8 and not w.sh.fp4)
            m0 = laws.mac(m, uops, fp8=fp8, fp32=w.sh.fp32, tu_cmds=tw_c) * dpe
            cp = laws.stationary_chunk_penalties(
                m, stat, w.sh.groups, rb.eff_rows, rb.m_waves, nl, nt, asl
            )
            mac0 = (
                m0 * (w.tm.compute_skew * rb.pad_skew)
                + rf4
                + w.qus
                + ru0
                + w_bc
                + nar_u
                + m.core_sync_us
                + cp.drain_us
            )
            knt = (f"_kt{kt}" if kt > 1 else "") + (f"_nt{nt}" if nt > 1 else "")
            for ppc in (1, 2) if p1.extra_main_us > 0.0 else (1,):
                pen = (
                    p1 if ppc == 1 else fac.ppc_bank_penalty_us(m, kl, aeb, sl.pk, tw, narrow, ppc)
                )
                act_ps = math.ceil(
                    rb.eff_rows * (kl / kt) * aeb * pen.tile_bytes_mult / max(1, asl)
                )
                out_ps = math.ceil(rb.eff_rows * (nl / nt) * oeb / max(1, asl))
                w_pass_ps = math.ceil(wb / max(1, asl * max(1, gc) * kt * nt)) if w.whbm else 0
                dm_w_slot = (
                    kl_laws.sram_page_slots(
                        m, (act_ps, out_ps), buffering=buf, static_per_slice_bytes=(w_pass_ps,)
                    )
                    if (stat == "act" and w.sh.groups == 1 and w_pass_ps > 0)
                    else None
                )
                if dm_w_slot is not None and dm_w_slot.fits:
                    slot_c, (wdb_k, wdu_k, w_bc_k) = dm_w_slot, w_res_fetch
                else:
                    w_ps = min(m.sram_page_bytes, w_pass_ps)
                    slot_c = kl_laws.sram_page_slots(
                        m,
                        (act_ps, out_ps),
                        buffering=buf,
                        static_per_slice_bytes=(w_ps,) if w_ps else (),
                    )
                    if not slot_c.fits:
                        continue
                    wdb_k, wdu_k, w_bc_k = wdb, wdu, w_bc
                sram, w_ovf = slot_c.total_pages, (w_trf_ovf and stat == "wei" and not w_pipe)
                mac_k = mac0 - w_bc + w_bc_k
                lt, pt = (f"_e{lk}" if lk > 1 else ""), (f"_p{ppc}" if ppc > 1 else "")
                kn_s = f"k{sl.pk}_n{sl.pn}{kbt}{sot}_c{cl.axis}"
                pfx = f"{stat}_{mt}_{kn_s}_t{tr}{lt}{pt}{w.ptag}_b{buf}"
                for asp, osp in SP_PAIRS:
                    pk = f"{pfx}_{asp.lower()}_{osp.lower()}_{w.tm.tag}"
                    cn = f"{pk}{knt}_r{rb.eff_rows}"
                    if cn in seen:
                        continue
                    seen.add(cn)
                    a_on = stat == "act" or asp == pr.Space.DM
                    use_t = bu > 0.0 and a_on and asp == pr.Space.HBM and t_ok
                    badd, brst = (
                        (0.0 if use_t else (bu if a_on else 0.0)),
                        ((stat == "wei" or use_t) and nrepl > 1),
                    )
                    has_a = asp == pr.Space.HBM and ab > 0
                    au = (
                        (laws.burst(m, ab, fanout=nrepl) if brst else laws.gather(m, ab))
                        if has_a
                        else 0.0
                    )
                    adb = (ab * nrepl if brst else ab) if has_a else 0
                    ovf_c = max(1, math.ceil(mc / 256)) if w_ovf else 1
                    sub_u = (
                        laws.sto_trf(m, slabs * ovf_c, stationary=False) if w_ovf else sub_m[stat]
                    )
                    mac_eff = (
                        (mac_k * 1.95 if w_ovf else mac_k)
                        + badd
                        + pen.extra_main_us
                        + (0.0 if wdb_k > 0 else cp.spill_us)
                    )
                    bch = build_steps(
                        buf,
                        max(tw, w_tiles) if (buf == 2 and w_pipe) else tw,
                        wdu_k * ovf_c + (cp.spill_us if wdb_k > 0 else 0.0),
                        wdb_k * ovf_c,
                        au,
                        adb,
                        sub_u,
                        mac_eff,
                        ost_u,
                        ob,
                        ep_u,
                        osp,
                        tr,
                        moe_pre,
                        moe_post,
                        w_ovf,
                    )
                    ch = monolithic_allreduce_steps(m, bch.steps, ob, w.eff_c) if need_ar else bch
                    inc, outc = io_m[(asp, osp)]
                    args = (cn, "__tmpl__", inc, outc, ch.steps, (ch.out_idx,) * len(outc), sram)
                    cands.append(
                        CutCandidate(*args, kn.trf_kib, kn.vrf_kib, rb.eff_rows, buf, pk, tp)
                    )
                    if w.eff_c >= 2 and w.tcut is None:
                        sp_meta[cn] = SpCollectiveSpec(bch.steps, w.tm.tag, w.eff_c, ab, ob, nc)
