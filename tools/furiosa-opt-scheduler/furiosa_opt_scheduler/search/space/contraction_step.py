"""Per-slice contraction candidate step emission and I/O ShapeTemplate synthesis."""

from __future__ import annotations

import itertools
import math

from ...machine import kernel_laws as kl_laws, laws
from . import factorize as fac, stationarity as stn
from .collective import SpCollectiveSpec
from .contraction_emit import TilePlan, build_slice_geom, build_steps as build_steps, emit_sp_pairs
from .contraction_modes import fp8_dpe_factor
from .cuts import CutCandidate
from .loop_steps import SliceWork as SliceWork


def emit_slice(
    w: SliceWork,
    cl: fac.ClusterSplit,
    sl: fac.SliceFactor,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
) -> None:
    m, (gc, mc, kc, nc), (_, wb, _) = w.m, w.dims, w.nbs
    g = build_slice_geom(w, cl, sl)
    for so, topt, stat, buf in itertools.product(g.s_ords, g.tlocks, ("act", "wei"), (1, 2)):
        tr, lk = topt.tile_rows, topt.lockstep
        rb = fac.moe_row_block_law(g.ml, g.gl, tr, stat, lockstep=lk, routing_skew=w.rskew)
        eff_mw = stn.live_wave_count(g.live_ml, tr, rb.m_waves) if g.live_mc < mc else rb.m_waves
        btw = math.ceil(g.gl / min(g.gl, lk)) * eff_mw if lk > 1 else eff_mw * g.gw
        w_pipe = stn.panel_pipe_ok(stat, g.w_tiles, g.wpg, m)
        w_stream = stat == "act" and g.w_tiles > 1 and w.sh.groups == 1
        if buf == 2 and btw < 2 and not (w_pipe or w_stream):
            continue
        rf4 = laws.fp4_restore(m, round(w.rest * rb.restore_mult * g.srat)) if w.rest else 0.0
        g_rm = w.sh.groups > 1 and rb.restore_mult > 1.0
        wm = rb.restore_mult if g_rm else (eff_mw if stat == "act" else 1)
        wdb0 = round(wb * wm) if w.whbm else 0
        wdb, wdu, w_bc = kl_laws.weight_repl_fetch_us(
            m,
            wdb0,
            wb,
            g.wrepl,
            sl.pk,
            sl.pn,
            g.asl,
            grouped=w.sh.groups > 1,
            groups=gc,
            kc=kc,
            nc=nc,
            web=g.web,
        )
        w_res_fetch = (wdb, wdu, w_bc)
        if stat == "act" and w.sh.groups == 1 and w.whbm and eff_mw > 1:
            w_res_fetch = kl_laws.weight_repl_fetch_us(
                m, wb, wb, g.wrepl, sl.pk, sl.pn, g.asl, kc=kc, nc=nc, web=g.web
            )
        sot, s0 = ("_ni", 1) if so == "n_inner" else ("", sl.pk)
        kbt = "_kb" if (sl.pk >= 16 and sl.pk > sl.pn and so == "k_inner") else ""
        moe_pre, moe_post = kl_laws.moe_stage_costs(
            m,
            w.sh.groups,
            g.live_mc,
            kc,
            nc,
            g.ab_e,
            g.ob_e,
            g.aeb,
            g.oeb,
            sl.pn,
            w.rskew,
            web=g.web,
            explicit_routing=w.tcut is not None,
        )
        uops_e = round(g.uops * (eff_mw / max(1, rb.m_waves))) if g.live_mc < mc else g.uops
        if stat == "act" and tr == 8 and sl.pm == 1 and g.live_mc <= 8 and g.eff_sl_m > 8:
            uops_e = round(uops_e * (8.0 / g.eff_sl_m))
        io_m = g.io_by[f"{so}:{stat}"]
        for kn in fac.kn_tiles(rb.eff_rows, g.kl, g.nl, sl, g.aeb, g.oeb, stat, g.wpg, g.gt, m):
            kt, nt = kn.k_tiles, kn.n_tiles
            tw = btw * kt * nt
            p1 = fac.ppc_bank_penalty_us(m, g.kl, g.aeb, sl.pk, tw, g.narrow, 1)
            fl = max(
                1,
                math.ceil(
                    (rb.eff_rows * (g.nl / nt) * g.oeb) / max(1, sl.pm * sl.pn * m.flit_bytes)
                ),
            )
            ru0 = max(
                fac.k_reduction_us(m, sl.pk, cl.axis, cl.factor, fl, tw, pn=sl.pn, slice_order=so),
                kl_laws.reduction_axis_placement_us(
                    m,
                    g.ob_e,
                    sl.pk,
                    outer_stride=(sl.pn if so == "n_inner" else 1),
                    waves=eff_mw,
                    cross_cluster=(cl.axis == "K" and cl.factor > 1),
                ),
            )
            nar_u = kl_laws.narrow_proj_dmn_us(
                m, g.ab_e, g.ob_e, kc, nc, g.nrepl, eff_mw, grouped=w.sh.groups > 1
            )
            mwn = eff_mw * nt
            bu = (
                fac.act_broadcast_us(m, g.aeb, rb.eff_rows, g.kl, sl, cl, mwn, g.fb, so)
                if g.nrepl > 1 and g.ab_e
                else 0.0
            )
            t_ok = bu > 0.0 and fac.prefer_tdma_broadcast(
                m, bu, g.ab_e, g.nrepl, slice0=s0, fetch_bytes=g.fb
            )
            tw_c = tw + (min(g.w_tiles, 16) - 1) if (stat == "wei" and g.w_tiles > 1) else tw
            k_sl, n_sl = max(1, g.kl // max(1, sl.pk * kt)), max(1, g.nl // max(1, sl.pn * nt))
            dpe = fp8_dpe_factor(k_sl, n_sl, fp8=w.sh.fp8 and not w.sh.fp4)
            m0 = laws.mac(m, uops_e, fp8=g.fp8, fp32=w.sh.fp32, tu_cmds=tw_c) * dpe
            cp = laws.stationary_chunk_penalties(
                m, stat, w.sh.groups, rb.eff_rows, eff_mw, g.nl, nt, g.asl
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
                    p1
                    if ppc == 1
                    else fac.ppc_bank_penalty_us(m, g.kl, g.aeb, sl.pk, tw, g.narrow, ppc)
                )
                act_ps = math.ceil(
                    rb.eff_rows * (g.kl / kt) * g.aeb * pen.tile_bytes_mult / max(1, g.asl)
                )
                out_ps = math.ceil(rb.eff_rows * (g.nl / nt) * g.oeb / max(1, g.asl))
                w_full_ps = math.ceil(wb / max(1, g.asl * max(1, gc))) if w.whbm else 0
                w_pass_ps = math.ceil(w_full_ps / max(1, kt * nt))
                dm_w_slot = (
                    kl_laws.sram_page_slots(
                        m, (act_ps, out_ps), buffering=buf, static_per_slice_bytes=(w_full_ps,)
                    )
                    if (stat == "act" and w.sh.groups == 1 and w_full_ps > 0)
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
                pipe_ok = w_pipe and (buf == 2 or mc <= m.tu_min_m_rows)
                w_ovf = g.w_trf_ovf and stat == "wei" and not pipe_ok
                lt, pt = (f"_e{lk}" if lk > 1 else ""), (f"_p{ppc}" if ppc > 1 else "")
                kn_s = f"k{sl.pk}_n{sl.pn}{kbt}{sot}_c{cl.axis}"
                pfx = f"{stat}_{g.mt}_{kn_s}_t{tr}{lt}{pt}{w.ptag}_b{buf}"
                plan = TilePlan(
                    pfx,
                    knt,
                    stat,
                    buf,
                    tr,
                    rb.eff_rows,
                    tw,
                    g.w_tiles,
                    w_pipe,
                    w_stream,
                    w_ovf,
                    slot_c.total_pages,
                    kn.trf_kib,
                    kn.vrf_kib,
                    bu,
                    t_ok,
                    mac0 - w_bc + w_bc_k,
                    pen.extra_main_us,
                    cp.spill_us,
                    wdb_k,
                    wdu_k,
                    moe_pre,
                    moe_post,
                    io_m,
                )
                emit_sp_pairs(w, g, plan, seen, cands, sp_meta)
