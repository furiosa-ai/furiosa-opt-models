"""Active SP2 crossover, Bs=1 remote-before-slab0, and Static Halves contraction candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...ir import program as pr
from ...ir.program import Engine, Space
from ...machine import laws
from . import factorize as fac
from .collective import SpCollectiveSpec, StepChain
from .collective_modes import CHIP_ONCE_DM_US
from .contraction_hw import CandSink
from .cuts import CutCandidate, Step
from .loop_steps import SP_PAIRS, SliceWork, build_io


@dataclass(frozen=True, slots=True)
class Sp2Options:
    crossover: bool = False
    block_slots: int = 0
    static_halves: bool = False


DEFAULT_SP2 = Sp2Options()


def parse_sp2_opts(op: pr.Op) -> Sp2Options:
    raw_bs = op.attrs.get("sp2_block_slots", 0)
    bs = int(raw_bs) if isinstance(raw_bs, (int, float)) else 0
    return Sp2Options(
        crossover=bool(
            op.attrs.get("allow_sp2_crossover", False)
            or op.attrs.get("sp2_gather_linear", False)
            or bs > 0
        ),
        block_slots=max(0, bs),
        static_halves=bool(
            op.attrs.get("allow_static_halves", False)
            or op.attrs.get("static_fp8", False)
            or op.attrs.get("wide_mlp", False)
        ),
    )


def pair_group_steps(dur_u: float, w_b: int, store_step: Step | None = None) -> StepChain:
    """Build a 2-slot double-buffered pair-group MoE step chain with exact makespan dur_u."""
    wb0 = max(1, math.ceil(w_b * 0.1))
    st = (
        Step("pg_dma_pro", Engine.DMA, 0.1 * dur_u, (), (1,), 0, wb0),
        Step("pg_dma_body", Engine.DMA, 0.8 * dur_u, (0,), (1,), 0, max(0, w_b - wb0)),
        Step("pg_mac_body", Engine.MAIN, 0.8 * dur_u, (0,), (0, 1)),
        Step("pg_mac_tail", Engine.MAIN, 0.1 * dur_u, (1, 2), (0, 1)),
    )
    full = (*st, store_step) if store_step is not None else st
    return StepChain(full, len(full) - 1)


def emit_sp2_modes(
    w: SliceWork,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
    *,
    tp: str,
    sp2: Sp2Options,
) -> None:
    """Emit R<=64 TP2 vs R>=128 SP2 crossover, Bs=1 remote-first, and Static Halves modes."""
    m, (gc, mc, kc, nc), (ab, wb, ob) = w.m, w.dims, w.nbs
    if gc != 1 or w.eff_c < 2 or wb <= 0 or (not sp2.crossover and not sp2.static_halves):
        return
    aeb, _, oeb = (pr.dtype_bytes(d) for d in w.dts)
    fp8 = w.sh.fp8 or w.dts[1].lower() == "fp8"
    r_tot = max(mc, w.sh.m)
    cl_n, nl, pcl = fac.ClusterSplit("N", 2), math.ceil(nc / 2), m.slices_per_chip // m.clusters
    pk = fac.pow2_divs(max(1, kc // 64), min(32, pcl))[-1]
    pn = fac.pow2_divs(max(1, nl // 8), max(1, pcl // pk))[-1]
    sl = fac.SliceFactor(1, pk, pn)
    asl, oact = min(m.slices_per_chip, 2 * pk * pn), min(m.slices_per_chip, 2 * pn)
    orun = min(256, max(8, int(nl * oeb // max(1, pn))))
    io_m = build_io(
        w, fac.split_cuts(cl_n, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io), asl, oact, orun
    )
    wdu = laws.gather(m, wb)
    ost_u = laws.store(m, ob, orun, active_slices=oact) if ob > 0 else 0.0
    sink = CandSink(w, io_m, False, tp, cands, sp_meta)

    def push(tag: str, steps: list[Step], asp: Space, osp: Space, sram: int, buf: int) -> None:
        cn = f"{tag}_k{pk}_n{pn}_cN{w.ptag}_b{buf}_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
        if cn in seen:
            return
        seen.add(cn)
        if osp == Space.HBM and ost_u > 0.0:
            steps.append(Step("o_store", Engine.DMA, ost_u, (len(steps) - 1,), (), 0, ob))
        sink.add(cn, StepChain(tuple(steps), len(steps) - 1), asp, osp, sram, buf, tag, ab, ob)

    if sp2.crossover and w.eff_c == 2:
        r_half = max(1, r_tot // 2)
        slot_rows = max(m.tu_min_m_rows, r_half)
        full_rows = max(m.tu_min_m_rows, r_tot)
        u_full = round(full_rows * kc * max(nc, m.tu_min_n_cols) * (m.slices_per_chip / asl))
        u_slot = round(slot_rows * kc * max(nc, m.tu_min_n_cols) * (m.slices_per_chip / asl))
        mac_full = laws.mac(m, u_full, fp8=fp8, fp32=w.sh.fp32, tu_cmds=2) + m.core_sync_us
        mac_slot = laws.mac(m, u_slot, fp8=fp8, fp32=w.sh.fp32, tu_cmds=2) + m.core_sync_us
        q_slot = max(
            12.0 * (slot_rows / 64.0),
            laws.ve(m, max(1, math.ceil((slot_rows * kc) / m.slices_per_chip))),
        )
        comm_full = max(1, round(r_tot * kc * max(1.0, aeb)))
        comm_half = max(1, comm_full // 2)
        pcie_full = laws.pcie_pair(m, comm_full)
        pcie_half = laws.pcie_pair(m, comm_half)
        in_half_u = laws.gather(m, comm_half)
        slab0_u = min(wdu, max(13.0, wdu * 0.25))
        w_rest_u = max(0.0, wdu - slab0_u)
        lag_u = 5.0 * CHIP_ONCE_DM_US * (2.0 / m.clock_ghz)
        for asp, osp in SP_PAIRS:
            st_tp2 = [
                Step("w_dma", Engine.DMA, wdu, (), (1,), 0, wb),
                Step("q_full", Engine.MAIN, q_slot * max(1, r_tot // 64), (), (0,)),
                Step("mac_c0dp", Engine.MAIN, mac_full, (0, 1), (0, 1)),
                Step("ar_full", Engine.COLLECTIVE, pcie_full, (2,), (), comm_full),
            ]
            push("repl_tp2_c0dp", st_tp2, asp, osp, 4, 2)

            st_opt = [
                Step("in_local", Engine.DMA, in_half_u, (), (0,), 0, comm_half),
                Step("remote_shuf", Engine.COLLECTIVE, pcie_half, (0,), (0,), comm_half),
                Step("quant_local", Engine.MAIN, q_slot, (0,), (0,)),
                Step("in_remote", Engine.DMA, in_half_u, (1,), (0,), 0, comm_half),
                Step("slab0_dma", Engine.DMA, slab0_u, (3,), (1,), 0, wb // 4),
                Step("quant_remote", Engine.MAIN, q_slot, (3,), (0,)),
                Step("w_rest", Engine.DMA, w_rest_u, (4,), (1,), 0, wb - wb // 4),
                Step("mac_local", Engine.MAIN, mac_slot, (2, 4), (0, 1)),
                Step("mac_remote", Engine.MAIN, mac_slot, (5, 6, 7), (0, 1)),
            ]
            push("sp2_inlocal_remote", st_opt, asp, osp, 5, 2)

            st_sl0 = [
                Step("in_local", Engine.DMA, in_half_u, (), (0,), 0, comm_half),
                Step("slab0_dma", Engine.DMA, slab0_u, (0,), (1,), 0, wb // 4),
                Step("quant_local", Engine.MAIN, q_slot, (0,), (0,)),
                Step("remote_shuf", Engine.COLLECTIVE, pcie_half + lag_u, (1,), (0,), comm_half),
                Step("in_remote", Engine.DMA, in_half_u, (3,), (0,), 0, comm_half),
                Step("quant_remote", Engine.MAIN, q_slot, (4,), (0,)),
                Step("w_rest", Engine.DMA, w_rest_u, (4,), (1,), 0, wb - wb // 4),
                Step("mac_local", Engine.MAIN, mac_slot, (1, 2), (0, 1)),
                Step("mac_remote", Engine.MAIN, mac_slot, (5, 6, 7), (0, 1)),
            ]
            push("sp2_slab0_first", st_sl0, asp, osp, 5, 2)

            if sp2.block_slots == 1:
                st_rf = [
                    Step("remote_shuf", Engine.COLLECTIVE, pcie_half, (), (0,), comm_half),
                    Step("slab0_dma", Engine.DMA, slab0_u, (0,), (1,), 0, wb // 4),
                    Step("w_rest", Engine.DMA, w_rest_u, (1,), (1,), 0, wb - wb // 4),
                    Step("mac_all", Engine.MAIN, 2.0 * mac_slot, (1, 2), (0, 1)),
                ]
                push("sp2_remote_first", st_rf, asp, osp, 4, 1)

    if sp2.static_halves and r_tot >= 256:
        comm_bf16 = max(1, r_tot * nc * 2)
        comm_hv = max(1, round(comm_bf16 / 2.5))
        pcie_hv = laws.pcie_pair(m, comm_hv)
        pcie_rs = laws.pcie_pair(m, comm_bf16)
        u_tot = round(r_tot * kc * max(nc, m.tu_min_n_cols) * (m.slices_per_chip / asl))
        p_wide = max(1, math.ceil(r_tot / 256))
        p_rt = max(2, math.ceil(r_tot / 128))
        mac_wide = laws.mac(m, u_tot, fp8=True, tu_cmds=p_wide) + m.core_sync_us
        mac_rt = laws.mac(m, u_tot, fp8=True, tu_cmds=p_rt) * 1.35 + m.core_sync_us
        stage_u = laws.gather(m, max(1, r_tot * kc))
        dyn_q_u = (
            laws.ve(m, max(1, math.ceil((r_tot * kc) / m.slices_per_chip)))
            + laws.pcie_pair(m, max(256, r_tot * 4))
            + 45.0 * (r_tot / 1024.0)
        )
        for asp, osp in SP_PAIRS:
            st_hv = [
                Step("w_dma", Engine.DMA, wdu, (), (1,), 0, wb),
                Step("wide256_mlp", Engine.MAIN, mac_wide, (0,), (0, 1)),
                Step("halves_head_gather", Engine.COLLECTIVE, pcie_hv, (1,), (), comm_hv),
            ]
            push("static_halves_fp8", st_hv, asp, osp, 5, 2)

            st_sr = [
                Step("w_dma", Engine.DMA, wdu, (), (1,), 0, wb),
                Step("hbm_stage_norm", Engine.DMA, stage_u, (0,), (0,), 0, r_tot * kc),
                Step("rowtile128_mlp", Engine.MAIN, mac_rt, (1,), (0, 1)),
                Step("sp2_reduce_scatter", Engine.COLLECTIVE, pcie_rs, (2,), (), comm_bf16),
            ]
            push("static_sp2_rowtile", st_sr, asp, osp, 5, 2)

            st_dr = [
                Step("w_dma", Engine.DMA, wdu, (), (1,), 0, wb),
                Step("dyn_quant_scale", Engine.MAIN, dyn_q_u, (), (0,)),
                Step("hbm_stage_norm", Engine.DMA, stage_u, (0, 1), (0,), 0, r_tot * kc),
                Step("rowtile128_mlp", Engine.MAIN, mac_rt, (2,), (0, 1)),
                Step("sp2_reduce_scatter", Engine.COLLECTIVE, pcie_rs, (3,), (), comm_bf16),
            ]
            push("dynamic_sp2_rowtile", st_dr, asp, osp, 5, 2)
