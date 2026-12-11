"""Active contraction laws: FP8 DPE rate cap, SuperGroup vs single-expert, ReadRowGroups, StoS."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from ...ir import program as pr
from ...ir.program import Engine, Space
from ...machine import (
    decode_skew_laws as dsl,
    dpe_rate_laws as drl,
    expert_dispatch_laws as edl,
    kernel_laws as kl_laws,
    laws,
    merge_bcast_laws as mbl,
)
from . import factorize as fac
from .collective import SpCollectiveSpec, StepChain
from .collective_modes import cluster_imbalance_us
from .contraction_hw import DEFAULT_HW, CandSink, HwOptions, parse_hw_opts
from .cuts import CutCandidate, Step
from .loop_steps import SP_PAIRS, SliceWork, build_contraction_steps, build_io
from .sp2_modes import DEFAULT_SP2, Sp2Options, pair_group_steps, parse_sp2_opts

ACTIVE_PAIR_GROUP_US: Final[float] = 36.8
STATIC_PAIR_GROUP_US: Final[float] = 29.5


@dataclass(frozen=True, slots=True)
class ContractionOptions:
    routing_mode: str = ""
    passes_override: int = 0
    active_experts: int = 0
    allow_row_groups: bool = False
    in_dm_fanout: int = 0
    hw: HwOptions = DEFAULT_HW
    active_groups: int = 0
    cluster_loads: Sequence[float] = ()
    sp2: Sp2Options = DEFAULT_SP2
    pair_groups: int = 0
    active_pair_groups: int = 0


DEFAULT_OPTS = ContractionOptions()


def parse_contraction_opts(op: pr.Op) -> ContractionOptions:
    def ai(key: str, default: int = 0) -> int:
        v = op.attrs.get(key)
        return int(v) if isinstance(v, (int, float)) else default

    raw_cl = op.attrs.get("cluster_group_rows")
    cl_loads = (
        tuple(float(x) for x in raw_cl if isinstance(x, (int, float)))
        if isinstance(raw_cl, (list, tuple))
        else ()
    )
    return ContractionOptions(
        routing_mode=str(op.attrs.get("routing", "")).lower(),
        passes_override=ai("passes"),
        active_experts=ai("active_experts"),
        allow_row_groups=bool(op.attrs.get("allow_row_groups", False)),
        in_dm_fanout=ai("in_dm_fanout"),
        hw=parse_hw_opts(op),
        active_groups=ai("active_groups"),
        cluster_loads=cl_loads,
        sp2=parse_sp2_opts(op),
        pair_groups=ai("pair_groups"),
        active_pair_groups=ai("active_pair_groups"),
    )


def fp8_dpe_factor(k_slice: int, n_slice: int, *, fp8: bool) -> float:
    """Price FP8 DPE MACs/slice-cycle <= min(512, 8*K_slice) and Kq=64 <4-way TRF reuse stall."""
    if not fp8:
        return 1.0
    eff = min(
        drl.FP8_DPE_PEAK_MACS_PER_SLICE_CYCLE, drl.FP8_DPE_OUTPUT_WIDTH * float(max(1, k_slice))
    )
    ratio = drl.FP8_DPE_PEAK_MACS_PER_SLICE_CYCLE / eff
    return (
        ratio * drl.FP8_DPE_K64_REUSE2_STALL_FACTOR
        if (k_slice == 64 and max(1, n_slice // 8) < 4)
        else ratio
    )


def emit_moe_dispatch(
    w: SliceWork,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
    *,
    opts: ContractionOptions,
    target_names: frozenset[str] | None = None,
) -> None:
    """Emit cluster-parallel SuperGroup vs single-expert to_spm MoE candidates for groups > 1."""
    m, (gc, mc, kc, nc), (ab, wb, ob) = w.m, w.dims, w.nbs
    if gc <= 1 or not w.whbm or wb <= 0 or w.sh.fp4:
        return
    if target_names is not None and not any(
        ("supergroup" in nm or "single_expert" in nm or "pair_group" in nm) for nm in target_names
    ):
        return
    _, web, oeb = (pr.dtype_bytes(d) for d in w.dts)
    fp8 = w.sh.fp8 or w.dts[1].lower() == "fp8"
    act_e = min(gc, max(1, opts.active_experts)) if opts.active_experts > 0 else gc
    act_g = max(act_e, opts.active_groups) if opts.active_groups > 0 else act_e
    d_sc, pcl = 1.005 / m.gather_tbps, m.slices_per_chip // m.clusters
    pn = fac.pow2_divs(max(1, nc // 32), min(32, pcl))[-1]
    pm = fac.pow2_divs(max(1, mc // 16), max(1, min(8, pcl // pn)))[-1]
    pk = fac.pow2_divs(max(1, kc // 64), max(1, pcl // (pm * pn)))[-1]
    sl, cl_g = fac.SliceFactor(pm, pk, pn), fac.ClusterSplit("G", 2)
    asl, oact = min(m.slices_per_chip, 2 * pm * pk * pn), min(m.slices_per_chip, 2 * pm * pn)
    orun = min(256, max(8, int(nc * oeb // max(1, pn))))
    io_m = build_io(
        w, fac.split_cuts(cl_g, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io), asl, oact, orun
    )
    act_wdb, act_ab = max(1, round(wb * act_g / gc)), (max(1, round(ab * act_e / gc)) if ab else 0)
    act_ob = max(1, round(ob * act_e / gc)) if ob else 0
    w_base = kl_laws.grouped_weight_us(m, act_wdb, groups=act_g, kc=kc, nc=nc, web=web)
    mcomp = max(mc, m.tu_min_m_rows) if mc < m.tu_min_m_rows else mc
    uops = round(act_e * mcomp * kc * nc * (m.slices_per_chip / max(1, asl)))
    dpe_f = fp8_dpe_factor(max(1, kc // pk), max(1, nc // pn), fp8=fp8)
    sub_u = laws.sto_trf(m, max(0.05, (act_wdb / max(1, asl)) / m.slab_bytes), stationary=True)
    ost_u = laws.store(m, act_ob, orun, active_slices=oact) if act_ob > 0 else 0.0
    ep_u = laws.ve(m, max(1, math.ceil((act_e * mcomp * nc) / m.slices_per_chip))) * 0.25
    sink = CandSink(
        w,
        io_m,
        w.eff_c >= 2 and w.tcut is None and w.tm.tag == "tp_k",
        w.topo or w.tm.tag,
        cands,
        sp_meta,
    )
    if opts.pair_groups > 0 or opts.active_pair_groups > 0:
        tot_pg = opts.pair_groups or max(16, opts.active_pair_groups)
        n_act = min(tot_pg, max(1, opts.active_pair_groups or opts.active_groups or tot_pg))
        act_u, st_u = n_act * ACTIVE_PAIR_GROUP_US * d_sc, tot_pg * STATIC_PAIR_GROUP_US * d_sc
        ost_s = Step("o_store", Engine.DMA, ost_u, (3,), (), 0, act_ob) if act_ob > 0 else None
        pg_modes = (
            ("active_pair_group_dbuf", act_u, round(wb * n_act / tot_pg)),
            ("static_pair_groups_dbuf", st_u, wb),
        )
        for mode, dur_u, w_b in pg_modes:
            for asp, osp in SP_PAIRS:
                cn = (
                    f"{mode}_k{pk}_n{pn}_cG{w.ptag}_b2_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
                )
                if cn not in seen:
                    seen.add(cn)
                    ch = pair_group_steps(dur_u, w_b, ost_s if osp == Space.HBM else None)
                    sink.add(cn, ch, asp, osp, 4, 2, mode, act_ab, act_ob)
        return
    pg = max(1, math.ceil(act_e / 16))
    sg_tax = 0.06 * mbl.SUPERGROUP_16PG_FIXED_US * d_sc
    se_tax = act_e * 0.25 * edl.SINGLE_EXPERT_TOSPM_US * d_sc
    base_o = w.qus + m.core_sync_us
    sg_mac = laws.mac(m, uops, fp8=fp8, fp32=w.sh.fp32, tu_cmds=pg) * dpe_f + base_o + sg_tax
    se_mac = laws.mac(m, uops, fp8=fp8, fp32=w.sh.fp32, tu_cmds=act_e) * dpe_f + base_o + se_tax
    specs = [
        ("supergroup", max(2, pg), w_base + pg * m.sync_us, sg_mac, 2),
        ("single_expert_tospm", max(1, act_e), w_base, se_mac, 2 if act_e >= 2 else 1),
    ]
    if len(opts.cluster_loads) >= 2:
        imb = cluster_imbalance_us(m, opts.cluster_loads, max(sg_mac, w_base))
        specs.append(("cluster_balanced_moe", max(2, pg), w_base, sg_mac + imb.balanced_gap_us, 2))
        specs.append(("cluster_static_moe", max(2, pg), w_base, sg_mac + imb.static_gap_us, 2))
    for mode, tw, wdu, mac_u, buf in specs:
        for asp, osp in SP_PAIRS:
            cn = (
                f"{mode}_k{pk}_n{pn}_cG{w.ptag}_b{buf}_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
            )
            if cn in seen:
                continue
            seen.add(cn)
            au, adb = (
                (laws.gather(m, act_ab), act_ab) if (asp == Space.HBM and act_ab > 0) else (0.0, 0)
            )
            bch = build_contraction_steps(
                buf, tw, wdu, act_wdb, au, adb, sub_u, mac_u, ost_u, act_ob, ep_u, osp, mc
            )
            sink.add(cn, bch, asp, osp, 4 if buf == 2 else 3, buf, mode, act_ab, act_ob)


def emit_rowgroup_modes(
    w: SliceWork,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
    *,
    ep_u: float,
    need_ar: bool,
    tp: str,
    opts: ContractionOptions,
) -> None:
    """Emit ReadRowGroups=1 vs 2 duplication break-even and P#32 direct vs 8x StoS landing modes."""
    m, (gc, mc, kc, nc), (ab, wb, ob) = w.m, w.dims, w.nbs
    if gc != 1 or not w.whbm or wb <= 0 or (not opts.allow_row_groups and opts.in_dm_fanout < 8):
        return
    _, _, oeb = (pr.dtype_bytes(d) for d in w.dts)
    fp8 = w.sh.fp8 or w.dts[1].lower() == "fp8"
    cl_n, nl, pcl = fac.ClusterSplit("N", 2), math.ceil(nc / 2), m.slices_per_chip // m.clusters
    pk = fac.pow2_divs(max(1, kc // 64), min(32, pcl))[-1]
    pn = fac.pow2_divs(max(1, nl // 8), max(1, pcl // pk))[-1]
    sl = fac.SliceFactor(1, pk, pn)
    asl, oact = min(m.slices_per_chip, 2 * pk * pn), min(m.slices_per_chip, 2 * pn)
    orun = min(256, max(8, int(nl * oeb // max(1, pn))))
    io_m = build_io(
        w, fac.split_cuts(cl_n, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io), asl, oact, orun
    )
    uops = round(
        max(m.tu_min_m_rows, mc) * kc * max(nc, m.tu_min_n_cols) * (m.slices_per_chip / max(1, asl))
    )
    mac_b = laws.mac(m, uops, fp8=fp8, fp32=w.sh.fp32, tu_cmds=2) + w.qus + ep_u + m.core_sync_us
    sub_u = laws.sto_trf(m, max(0.05, (wb / max(1, asl)) / m.slab_bytes), stationary=True)
    ost_u = laws.store(m, ob, orun, active_slices=oact) if ob > 0 else 0.0
    sink = CandSink(w, io_m, need_ar, tp, cands, sp_meta)
    if opts.allow_row_groups:
        rg2 = edl.row_group_weight_duplication_us(m, read_row_groups=2, live_rows=mc)
        for rg in (1, 2):
            wdb_rg, bpen = wb * rg, (rg2.act_bcast_saved_us if rg == 1 else 0.0)
            wdu_rg = laws.gather(m, wdb_rg)
            for asp, osp in SP_PAIRS:
                sp_s = f"{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
                cn = f"rowgroup_rg{rg}_k{pk}_n{pn}_cN{w.ptag}_b2_{sp_s}"
                if cn in seen:
                    continue
                seen.add(cn)
                au, adb = (laws.gather(m, ab), ab) if (asp == Space.HBM and ab > 0) else (0.0, 0)
                bch = build_contraction_steps(
                    2, 2, wdu_rg, wdb_rg, au, adb, sub_u, mac_b + bpen, ost_u, ob, ep_u, osp, mc
                )
                sink.add(cn, bch, asp, osp, 4, 2, f"rowgroup_rg{rg}", ab, ob)
    if opts.in_dm_fanout >= 8 and ab > 0:
        p32 = dsl.broadcast_stos_8x_and_passes2_invariance_us(
            m, in_dm_mode="direct_p32", live_rows=mc
        )
        s8x = dsl.broadcast_stos_8x_and_passes2_invariance_us(
            m, in_dm_mode="stos_32_to_256_8x", live_rows=mc
        )
        wdu = laws.gather(m, wb)
        for tag, land_u in (("direct_p32", p32.in_dm_linear_us), ("stos_8x", s8x.in_dm_linear_us)):
            eff_a = max(laws.gather(m, ab), land_u)
            for asp, osp in SP_PAIRS:
                cn = f"{tag}_k{pk}_n{pn}_cN{w.ptag}_b1_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
                if cn in seen:
                    continue
                seen.add(cn)
                steps = [
                    Step(
                        "a_land", Engine.DMA, eff_a, (), (0,), 0, ab if tag == "direct_p32" else 0
                    ),
                    Step("w_dma", Engine.DMA, wdu, (0,), (1,), 0, wb),
                    Step("sto_trf", Engine.SUB, sub_u, (1,), (1,)),
                    Step("mac", Engine.MAIN, mac_b, (2,), (0, 1)),
                ]
                if osp == Space.HBM and ob > 0:
                    steps.append(Step("o_store", Engine.DMA, ost_u, (len(steps) - 1,), (), 0, ob))
                sink.add(cn, StepChain(tuple(steps), len(steps) - 1), asp, osp, 3, 1, tag, ab, ob)
