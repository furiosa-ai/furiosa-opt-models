"""Active contraction hardware modes: TRF-db W8A8, batched TU, ISR, PacketK, FP4, and VAU-vs-TU."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...ir import program as pr
from ...ir.program import Engine, Space
from ...machine import (
    alignment_laws as allaws,
    batch_tu_laws as btlaws,
    collective_laws as claws,
    hbm_laws as hlaws,
    laws,
    port_laws as ptlaws,
    sparse_block_laws as sblaws,
)
from . import factorize as fac
from .collective import SpCollectiveSpec, StepChain, monolithic_allreduce_steps, reduce_us
from .collective_modes import pcie_floor_us
from .cuts import CutCandidate, Step
from .loop_steps import SP_PAIRS, IoMap, SliceWork, build_contraction_steps, build_io


@dataclass(frozen=True, slots=True)
class HwOptions:
    trf_db_passes: int = 0
    trf_db_blocks: int = 4
    tu_calls: int = 0
    reduce_slices: int = 0
    packet_k: int = 0
    expanded_projs: int = 0
    vau_fmas: int = 0
    bcast1_row_split: bool = False
    slice_feature_bytes: int = 0
    commute_allreduce: bool = False


DEFAULT_HW = HwOptions()


def parse_hw_opts(op: pr.Op) -> HwOptions:
    def ai(key: str, default: int = 0) -> int:
        v = op.attrs.get(key)
        return int(v) if isinstance(v, (int, float)) else default

    return HwOptions(
        ai("trf_db_passes"),
        max(1, ai("trf_db_blocks", 4)),
        ai("tu_calls"),
        ai("reduce_slices"),
        ai("packet_k"),
        ai("expanded_projs"),
        ai("vau_fmas"),
        bool(op.attrs.get("bcast1_row_split", False) or op.attrs.get("c0_dp_bcast1", False)),
        ai("slice_feature_bytes"),
        bool(op.attrs.get("commute_allreduce", False)),
    )


@dataclass(frozen=True, slots=True)
class CandSink:
    w: SliceWork
    io_m: IoMap
    need_ar: bool
    tp: str
    cands: list[CutCandidate]
    sp_meta: dict[str, SpCollectiveSpec]

    def add(
        self,
        cn: str,
        bch: StepChain,
        asp: Space,
        osp: Space,
        sram: int,
        buf: int,
        mode: str,
        ab_eff: int,
        ob_eff: int,
    ) -> None:
        ch = (
            monolithic_allreduce_steps(self.w.m, bch.steps, ob_eff, self.w.eff_c)
            if self.need_ar
            else bch
        )
        inc, outc = self.io_m[(asp, osp)]
        mc, nc = self.w.dims[1], self.w.dims[3]
        args = (cn, "__tmpl__", inc, outc, ch.steps, (ch.out_idx,) * len(outc), sram)
        self.cands.append(
            CutCandidate(
                *args, float(self.w.m.trf_half_kib), 4.0, mc, buf, cn, self.tp, "generated", mode
            )
        )
        if self.w.eff_c >= 2 and self.w.tcut is None:
            self.sp_meta[cn] = SpCollectiveSpec(
                bch.steps, self.w.tm.tag, self.w.eff_c, ab_eff, ob_eff, nc
            )


def emit_hw_modes(
    w: SliceWork,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
    *,
    ep_u: float,
    need_ar: bool,
    tp: str,
    hw: HwOptions,
) -> None:
    """Emit TRF-db W8A8, batched TU, ISR depth, PacketK=8, FP4-vs-FP8 gather, and VAU-vs-TU."""
    m, (gc, mc, kc, nc), (ab, wb, ob) = w.m, w.dims, w.nbs
    wants = (
        hw.trf_db_passes > 0
        or hw.tu_calls > 0
        or hw.reduce_slices > 0
        or hw.packet_k > 0
        or hw.expanded_projs > 0
        or hw.vau_fmas > 0
        or hw.bcast1_row_split
        or hw.commute_allreduce
    )
    if not wants or wb <= 0:
        return
    _, _, oeb = (pr.dtype_bytes(d) for d in w.dts)
    cl_n, nl, pcl = fac.ClusterSplit("N", 2), math.ceil(nc / 2), m.slices_per_chip // m.clusters
    pk = fac.pow2_divs(max(1, kc // 64), min(32, pcl))[-1]
    pn = fac.pow2_divs(max(1, nl // 8), max(1, pcl // pk))[-1]
    sl = fac.SliceFactor(1, pk, pn)
    asl, oact = min(m.slices_per_chip, 2 * pk * pn), min(m.slices_per_chip, 2 * pn)
    orun = min(256, max(8, int(nl * oeb // max(1, pn))))
    io_m = build_io(
        w, fac.split_cuts(cl_n, sl, w.tm.tag, w.eff_c, w.tcut, w.tag_io), asl, oact, orun
    )
    sub_u = laws.sto_trf(m, max(0.05, (wb / max(1, asl)) / m.slab_bytes), stationary=True)
    ost_u = laws.store(m, ob, orun, active_slices=oact) if ob > 0 else 0.0
    wdu = laws.gather(m, wb)
    sink = CandSink(w, io_m, need_ar, tp, cands, sp_meta)

    def emit_pair(tag: str, mac_u: float, dma_u: float, *, buf: int = 2) -> None:
        for asp, osp in SP_PAIRS:
            cn = f"{tag}_k{pk}_n{pn}_cN{w.ptag}_b{buf}_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
            if cn in seen:
                continue
            seen.add(cn)
            au, adb = (laws.gather(m, ab), ab) if (asp == Space.HBM and ab > 0) else (0.0, 0)
            bch = build_contraction_steps(
                buf, 2, dma_u, wb, au, adb, sub_u, mac_u, ost_u, ob, ep_u, osp, mc
            )
            sink.add(cn, bch, asp, osp, 4 if buf == 2 else 3, buf, tag, ab, ob)

    if hw.trf_db_passes > 0:
        base_m = (
            laws.mac(m, max(1, mc * kc * nc), fp8=True, tu_cmds=hw.trf_db_passes) + m.core_sync_us
        )
        unr = allaws.rolled_trf_db_w8a8_us(
            m, hw.trf_db_passes, hw.trf_db_blocks, unrolled_trf_db=True, base_layer_us=base_m
        )
        rol = allaws.rolled_trf_db_w8a8_us(
            m, hw.trf_db_passes, hw.trf_db_blocks, unrolled_trf_db=False, base_layer_us=base_m
        )
        emit_pair("w8a8_unrolled_trf_db", unr.total_us, wdu)
        emit_pair("w8a8_rolled_trf_db", rol.total_us, wdu)

    if hw.tu_calls > 0:
        bat = btlaws.batched_tu_contraction_us(
            m, "batched_group", calls=hw.tu_calls, groups=max(1, gc)
        )
        seq = btlaws.batched_tu_contraction_us(
            m, "sequential_8x", calls=hw.tu_calls, groups=max(1, gc)
        )
        emit_pair("tu_batched_group", bat.total_us, wdu)
        emit_pair("tu_sequential_calls", seq.total_us, wdu)

    if hw.reduce_slices > 0:
        intra = claws.inter_slice_reduce_main_us(
            m, min(16, hw.reduce_slices), active_slices=asl, rows=mc
        )
        xpe = claws.inter_slice_reduce_main_us(
            m, max(32, hw.reduce_slices), active_slices=asl, rows=mc
        )
        emit_pair("isr_intra_pe", intra.total_us, wdu)
        emit_pair("isr_cross_pe", xpe.total_us, wdu)

    if hw.packet_k > 0:
        nat = hlaws.w8a8_packet_k_main_us(m, mc, kc, nc, packet_k=hw.packet_k, weight_dma_us=wdu)
        w16 = hlaws.w8a8_packet_k_main_us(m, mc, kc, nc, packet_k=1, weight_dma_us=wdu)
        emit_pair("w8a8_packet_k8", nat.total_us, wdu)
        emit_pair("w8a16_lut_dequant", w16.total_us, wdu + w16.exposed_lut_us)

    if hw.expanded_projs > 0:
        cr = ptlaws.weight_gather_dequant_crossover_us(m, hw.expanded_projs, groups=max(1, gc))
        base_m = laws.mac(m, max(1, mc * kc * nc), fp8=True, tu_cmds=2) + m.core_sync_us
        emit_pair("weight_packed_4bit", base_m + max(1, gc) * cr.restore_saved_per_group_us, wdu)
        emit_pair("weight_expanded_fp8", base_m, wdu + max(1, gc) * cr.delta_gather_per_group_us)

    if hw.vau_fmas > 0:
        tu_c = sblaws.vau_vs_tu_contraction_us(m, use_tu_contract=True, vau_fmas=hw.vau_fmas)
        vau_c = sblaws.vau_vs_tu_contraction_us(m, use_tu_contract=False, vau_fmas=hw.vau_fmas)
        for tag, comp_u in (
            ("tu_contract_outer", tu_c.total_us),
            ("vau_scalar_fma", vau_c.total_us),
        ):
            for asp, osp in SP_PAIRS:
                cn = f"{tag}_k{pk}_n{pn}_cN{w.ptag}_b1_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
                if cn in seen:
                    continue
                seen.add(cn)
                st = (
                    Step("w_dma", Engine.DMA, wdu, (), (1,), 0, wb),
                    Step("mac", Engine.MAIN, comp_u, (0,), (0, 1)),
                )
                sink.add(cn, StepChain(st, len(st) - 1), asp, osp, 3, 1, tag, ab, ob)

    if hw.bcast1_row_split:
        aeb = pr.dtype_bytes(w.dts[0])
        f_sl_b = hw.slice_feature_bytes if hw.slice_feature_bytes > 0 else int((kc // pk) * aeb)
        fp8 = w.sh.fp8 or w.dts[1].lower() == "fp8"
        uops = round(
            max(m.tu_min_m_rows, mc) * kc * max(nc, m.tu_min_n_cols) * (m.slices_per_chip / asl)
        )
        base_m = laws.mac(m, uops, fp8=fp8, fp32=w.sh.fp32, tu_cmds=2) + w.qus + m.core_sync_us
        xcl_u = (ab / (m.cross_cluster_dm_repl_tbps * 1e6)) + m.sync_us if ab > 0 else m.sync_us
        emit_pair("dm_xcluster_bcast", base_m, wdu + xcl_u)
        if f_sl_b >= m.flit_bytes:
            tiles = max(1, math.ceil(ab / max(1, 4 * m.slices_per_chip * m.flit_bytes)))
            b1_u = m.broadcast1_start_us + tiles * m.broadcast1_tile_us
            emit_pair("bcast1_c0dp_4way", base_m + b1_u, wdu)

    full_ab = max(ab, math.ceil(gc * mc * w.sh.k * pr.dtype_bytes(w.dts[0])))
    if hw.commute_allreduce and need_ar and full_ab > 0 and ob > full_ab:
        fp8 = w.sh.fp8 or w.dts[1].lower() == "fp8"
        uops = round(
            max(m.tu_min_m_rows, mc) * kc * max(nc, m.tu_min_n_cols) * (m.slices_per_chip / asl)
        )
        base_m = laws.mac(m, uops, fp8=fp8, fp32=w.sh.fp32, tu_cmds=2) + w.qus + m.core_sync_us
        ar_pre = (
            pcie_floor_us(m, full_ab) if w.eff_c >= 4 else reduce_us(m, full_ab, w.eff_c, False)
        )
        ar_post = pcie_floor_us(m, ob) if w.eff_c >= 4 else reduce_us(m, ob, w.eff_c, False)
        no_ar_sink = CandSink(w, io_m, False, tp, cands, sp_meta)
        for asp, osp in SP_PAIRS:
            sp_s = f"k{pk}_n{pn}_cN{w.ptag}_b2_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
            au, adb = (laws.gather(m, ab), ab) if asp == Space.HBM else (0.0, 0)
            for tag, pre_ar in (("preproj_ar", True), ("postproj_ar", False)):
                cn = f"{tag}_{sp_s}"
                if cn in seen:
                    continue
                seen.add(cn)
                st = [Step("w_dma", Engine.DMA, wdu, (), (1,), 0, wb)]
                if au > 0.0:
                    st.append(Step("a_dma", Engine.DMA, au, (), (0,), 0, adb))
                ad = (len(st) - 1,) if au > 0.0 else ()
                if pre_ar:
                    ar_i = len(st)
                    st.append(Step("ar_preproj", Engine.COLLECTIVE, ar_pre, ad, (0,), full_ab))
                    st.append(Step("mac", Engine.MAIN, base_m, (0, ar_i), (0, 1)))
                else:
                    m_i = len(st)
                    st.append(Step("mac", Engine.MAIN, base_m, (0, *ad), (0, 1)))
                    st.append(Step("ar_postproj", Engine.COLLECTIVE, ar_post, (m_i,), (), ob))
                if osp == Space.HBM and ost_u > 0.0:
                    st.append(Step("o_store", Engine.DMA, ost_u, (len(st) - 1,), (), 0, ob))
                no_ar_sink.add(cn, StepChain(tuple(st), len(st) - 1), asp, osp, 4, 2, tag, ab, ob)
