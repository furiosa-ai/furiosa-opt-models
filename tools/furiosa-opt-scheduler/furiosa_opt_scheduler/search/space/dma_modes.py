"""Active DMA, gather, and multicast modes backed by alignment, burst, HBM, and port laws."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir.program import Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import (
    alignment_laws as allaws,
    batch_tu_laws as btlaws,
    collective_laws as claws,
    hbm_laws as hlaws,
    laws,
    port_laws as ptlaws,
    redistribute_laws as rdlaws,
    sparse_block_laws as sblaws,
    switch_laws as swlaws,
    window_sweep_laws as wslaws,
)
from ...machine.spec import Machine
from .burst_modes import channel_spread_modes
from .cuts import CutCandidate, Step, make_candidate
from .dispatch_modes import index_select_modes
from .fusion import build_io_cuts
from .stage_modes import preload_ring_modes, row_copy_modes
from .stos_modes import stos_shatter_modes, strided_dma_modes
from .transfer_modes import indirect_gather_modes


def attr_int(op: Op, key: str, default: int = 0) -> int:
    raw = op.attrs.get(key)
    return int(raw) if isinstance(raw, (int, float)) else default


def attr_float(op: Op, key: str, default: float = 0.0) -> float:
    raw = op.attrs.get(key)
    return float(raw) if isinstance(raw, (int, float)) else default


def dma_hw_modes(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    ip: Sequence[int],
    tb: int,
    m: Machine,
) -> Sequence[CutCandidate] | None:
    """Emit alignment, inner-pad burst, HBM cluster/PE/slice occupancy, and K-grouped DMA modes."""
    ip_t = tuple(ip)
    ic_h = build_io_cuts(op, list(ins), list(outs), Space.HBM).in_cuts
    oc_d = build_io_cuts(op, list(ins), list(outs), Space.DM).out_cuts
    out: list[CutCandidate] = []

    def emit(nm: str, s_nm: str, us: float, *, hbm_b: int = tb) -> None:
        st = (Step(s_nm, Engine.DMA, us, (), ip_t, 0, hbm_b),)
        out.append(make_candidate(nm, op, ic_h, oc_d, st, 2))

    if "chunk_stride_bytes" in op.attrs or bool(op.attrs.get("kblocked_fp8", False)):
        stride = max(1, attr_int(op, "chunk_stride_bytes", allaws.HBM_ALIGN_BYTES))
        al = allaws.hbm_kblocked_64kib_alignment_us(m, max(1, tb), allaws.HBM_ALIGN_BYTES)
        un = allaws.hbm_kblocked_64kib_alignment_us(m, max(1, tb), stride, layout="kblocked_fp8")
        st = allaws.hbm_kblocked_64kib_alignment_us(m, max(1, tb), stride, layout="strided_bf16")
        emit("dma_kblocked_aligned", "dma_kblk_al", al.total_us)
        if not un.aligned_64kib:
            emit("dma_kblocked_unaligned", "dma_kblk_un", un.total_us)
        emit("dma_strided_bf16", "dma_strided", st.total_us)
    if bool(op.attrs.get("inner_pad", False)) or "burst_mode" in op.attrs:
        sls, bps = max(1, attr_int(op, "slices", 128)), max(1, attr_int(op, "bytes_per_slice", 256))
        dns = btlaws.inner_pad_burst_cliff_us(m, "dense", slices=sls, bytes_per_slice=bps)
        pad = btlaws.inner_pad_burst_cliff_us(m, "inner_pad_1of2", slices=sls, bytes_per_slice=bps)
        emit("dma_dense_burst", "dma_dense", dns.total_us)
        emit("dma_inner_pad_cliff", "dma_inner_pad", pad.total_us)
    if "feature_slices" in op.attrs or "rows_per_cluster" in op.attrs:
        fsl = max(2, attr_int(op, "feature_slices", 8))
        bb = max(1, attr_int(op, "burst_bytes", 128))
        sw = claws.feature_split_stride_dma_us(m, max(1, tb), 2048, 1)
        fs = claws.feature_split_stride_dma_us(m, max(1, tb), bb, fsl)
        sr = claws.hbm_strided_row_read_us(
            m, max(1, attr_int(op, "rows_per_cluster", 64)), max(1, attr_int(op, "slices", 64)), bb
        )
        st_sw = (
            Step("dma_sw", Engine.DMA, sw.dma_us, (), ip_t, 0, tb),
            Step("main_sw", Engine.MAIN, sw.main_us, (0,), ()),
        )
        st_fs = (
            Step("dma_fs", Engine.DMA, max(fs.dma_us, sr.latency_us), (), ip_t, 0, tb),
            Step("main_fs", Engine.MAIN, fs.main_us, (0,), ()),
        )
        out.append(make_candidate("dma_single_wave", op, ic_h, oc_d, st_sw, 2))
        out.append(make_candidate("dma_feature_split", op, ic_h, oc_d, st_fs, 2))
    if "active_clusters" in op.attrs or bool(op.attrs.get("dual_cluster_shard", False)):
        c1 = hlaws.per_cluster_hbm_read_us(m, max(1, tb), active_clusters=1)
        c2 = hlaws.per_cluster_hbm_read_us(m, max(1, tb), active_clusters=m.clusters)
        emit("dma_dual_cluster", "dma_2cl", c2.latency_us)
        emit("dma_single_cluster", "dma_1cl", c1.latency_us)
    if "burst_parts" in op.attrs:
        parts, bb = max(1, attr_int(op, "burst_parts", 8)), max(1, attr_int(op, "burst_bytes", 512))
        ok = hlaws.min_contiguous_burst_us(m, max(1, tb), hlaws.MIN_CONTIGUOUS_BURST_BYTES, 4)
        sp = hlaws.min_contiguous_burst_us(m, max(1, tb), bb, parts)
        emit("dma_burst_4part", "dma_4p", ok.total_us)
        emit("dma_burst_split", "dma_sp", sp.total_us)
    if "k_groups" in op.attrs:
        kg = max(1, attr_int(op, "k_groups", 32))
        rows, gk = max(1, attr_int(op, "rows", 64)), max(1, attr_int(op, "group_k", 64))
        kc = hlaws.k_grouped_activation_dma_us(m, kg, rows, gk, k_grouped=True)
        rc = hlaws.k_grouped_activation_dma_us(m, kg, rows, gk, k_grouped=False)
        emit("dma_k_grouped", "dma_kgrp", kc.latency_us)
        emit("dma_row_major", "dma_rmaj", rc.latency_us)
    if "active_pes_per_cluster" in op.attrs:
        pes_cl = m.engines // m.clusters
        ap = min(pes_cl, max(1, attr_int(op, "active_pes_per_cluster", 2)))
        lo = ptlaws.per_pe_hbm_port_us(
            m, max(1, tb), active_clusters=m.clusters, active_pes_per_cluster=ap
        )
        hi = ptlaws.per_pe_hbm_port_us(
            m, max(1, tb), active_clusters=m.clusters, active_pes_per_cluster=pes_cl
        )
        emit("dma_full_pe_port", "dma_full_pe", hi.latency_us)
        emit("dma_partial_pe_port", "dma_part_pe", lo.latency_us)
    if "active_slices_per_pe" in op.attrs:
        sl_pe = m.slices_per_chip // m.engines
        asp = min(sl_pe, max(1, attr_int(op, "active_slices_per_pe", 32)))
        lo_s = sblaws.pe_slice_occupancy_hbm_us(m, max(1, tb), active_slices_per_pe=asp)
        hi_s = sblaws.pe_slice_occupancy_hbm_us(m, max(1, tb), active_slices_per_pe=sl_pe)
        emit("dma_full_slice_occ", "dma_full_sl", hi_s.latency_us)
        emit("dma_sparse_slice_occ", "dma_part_sl", lo_s.latency_us)
    out.extend(channel_spread_modes(op, ins, outs, ip, tb, m))
    out.extend(strided_dma_modes(op, ins, outs, ip, tb, m))
    out.extend(stos_shatter_modes(op, ic_h, oc_d, ip_t, tb, m))
    out.extend(row_copy_modes(op, ic_h, oc_d, ip_t, tb, m))
    out.extend(preload_ring_modes(op, ic_h, oc_d, ip_t, tb, m))
    return tuple(out) if out else None


def gather_hw_modes(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    ip: Sequence[int],
    gb: int,
    m: Machine,
) -> Sequence[CutCandidate] | None:
    """Emit gather dest-rate, indirect token cliff, and listed backpressure candidates."""
    ip_t = tuple(ip)
    ic_h = build_io_cuts(op, list(ins), list(outs), Space.HBM).in_cuts
    oc_d = build_io_cuts(op, list(ins), list(outs), Space.DM).out_cuts
    out: list[CutCandidate] = []

    def emit(nm: str, s_nm: str, us: float, hbm_b: int = gb) -> None:
        out.append(
            make_candidate(nm, op, ic_h, oc_d, (Step(s_nm, Engine.DMA, us, (), ip_t, 0, hbm_b),), 2)
        )

    if "dest_burst_bytes" in op.attrs:
        bb = max(1, attr_int(op, "dest_burst_bytes", 32))
        narrow = claws.dma_gather_dest_rate_us(m, max(1, gb), bb)
        wide = claws.dma_gather_dest_rate_us(m, max(1, gb), 256)
        emit("gather_burst_256b", "g_256b", wide.latency_us)
        emit("gather_burst_narrow", "g_narrow", narrow.latency_us)
    if "entry_bytes" in op.attrs and "entries" in op.attrs:
        eb, en = max(1, attr_int(op, "entry_bytes", 256)), max(1, attr_int(op, "entries", 256))
        rows = max(1, attr_int(op, "concurrent_rows", 16))
        ind = ptlaws.indirect_token_gather_cliff_us(
            m, eb, en, concurrent_rows=rows, contiguous_block_pool=False
        )
        blk = ptlaws.indirect_token_gather_cliff_us(
            m, eb, en, concurrent_rows=rows, contiguous_block_pool=True
        )
        emit("gather_block_pool", "g_blk", blk.gather_us, ind.total_bytes)
        emit("gather_indirect_token", "g_ind", ind.gather_us, ind.total_bytes)
    if "queued_tdma_ahead_us" in op.attrs:
        q_ahead = max(0.0, attr_float(op, "queued_tdma_ahead_us", 0.0))
        base_cp = max(0.1, attr_float(op, "base_cp_hold_us", m.gather_cp_hold_us))
        unblk = rdlaws.listed_gather_backpressure_us(m, base_cp, 0.0)
        backp = rdlaws.listed_gather_backpressure_us(m, base_cp, q_ahead)
        emit("gather_unblocked", "g_unblk", unblk.total_us)
        emit("gather_listed_backpressure", "g_backp", backp.total_us)
    out.extend(indirect_gather_modes(op, ins, outs, ip, gb, m))
    out.extend(index_select_modes(op, ic_h, oc_d, ip_t, gb, m))
    return tuple(out) if out else None


def multicast_hw_modes(
    op: Op,
    in_cuts: Sequence[ShapeTemplate],
    out_cuts: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    src_b: int,
    m: Machine,
) -> Sequence[CutCandidate]:
    """Emit DM tx wall, redistribute vs HBM multicast, Broadcast01, InterTranspose, TDMA fanout."""
    ic, oc, ip_k = tuple(in_cuts), tuple(out_cuts), tuple(ip_t)
    out: list[CutCandidate] = []

    def emit(nm: str, s_nm: str, eng: Engine, us: float, *, sram: int = 1, hbm_b: int = 0) -> None:
        out.append(make_candidate(nm, op, ic, oc, (Step(s_nm, eng, us, (), ip_k, 0, hbm_b),), sram))

    if "transfers_per_cluster" in op.attrs and "bytes_per_transfer" in op.attrs:
        tx_n = max(1, attr_int(op, "transfers_per_cluster", 2048))
        bpt = max(1, attr_int(op, "bytes_per_transfer", 64))
        wall = allaws.dm_cross_pe_tx_wall_us(m, tx_n, bpt, direct_bypass=False)
        byp = allaws.dm_cross_pe_tx_wall_us(m, tx_n, bpt, direct_bypass=True)
        emit("dm_tx_direct_bypass", "dm_bypass", Engine.DMA, max(m.sync_us, byp.total_us))
        emit("dm_tx_cross_pe", "dm_xpe_tx", Engine.DMA, wall.total_us)
    if bool(op.attrs.get("redistribute", False)) or "k_slices" in op.attrs:
        fan, ksl = max(2, attr_int(op, "fanout_slices", 16)), max(1, attr_int(op, "k_slices", 64))
        run_b, cls_n = (
            max(1, attr_int(op, "run_bytes", 128)),
            max(1, attr_int(op, "clusters", m.clusters)),
        )
        rd = rdlaws.dm_cross_pe_redistribute_us(m, max(1, src_b), fan, ksl, run_b, clusters=cls_n)
        hbm_u = rdlaws.hbm_multicast_load_us(
            m, max(1, src_b), fan, clusters=cls_n, run_bytes=run_b if run_b >= 256 else None
        )
        emit("hbm_multicast_load", "hbm_mcast_ld", Engine.DMA, hbm_u, sram=2, hbm_b=src_b)
        emit("dm_cross_pe_redist", "dm_redist", Engine.DMA, rd.latency_us, sram=2)
    if bool(op.attrs.get("two_hop_repack", False)) or bool(op.attrs.get("dm_slice_repack", False)):
        fan, ksl = max(2, attr_int(op, "fanout_slices", 16)), max(1, attr_int(op, "k_slices", 64))
        run_b, cls_n = (
            max(256, attr_int(op, "run_bytes", 256)),
            max(1, attr_int(op, "clusters", m.clusters)),
        )
        direct_u = rdlaws.hbm_multicast_load_us(
            m, max(1, src_b), fan, clusters=cls_n, run_bytes=run_b
        )
        stage_u = laws.gather(m, max(1, src_b))
        repack_u = rdlaws.dm_cross_pe_redistribute_us(
            m, max(1, src_b), fan, ksl, run_b, clusters=cls_n
        ).latency_us
        emit("hbm_direct_multicast", "hbm_dir_mcast", Engine.DMA, direct_u, sram=2, hbm_b=src_b)
        st_2h = (
            Step("hbm_burst_stage", Engine.DMA, stage_u, (), ip_k, 0, src_b),
            Step("dm_slice_repack", Engine.DMA, repack_u, (0,), ()),
        )
        out.append(make_candidate("dm_two_hop_repack", op, ic, oc, st_2h, 2))
    if bool(op.attrs.get("sharded_bcast01", False)):
        fl = max(
            1, attr_int(op, "flits_per_slice", max(1, math.ceil(src_b / max(1, m.flit_bytes))))
        )
        sb = swlaws.sharded_broadcast01_vs_custom_us(m, fl, max(2, attr_int(op, "ring_size", 16)))
        emit("sharded_bcast01", "bcast01", Engine.MAIN, sb.bcast01_us)
        emit("custom_bcast_serial", "custom_ser", Engine.MAIN, sb.custom_bcast_us)
    if bool(op.attrs.get("inter_transpose", False)):
        it = swlaws.intertranspose_vs_tdma_us(
            m,
            max(1, attr_int(op, "slice_bytes", max(256, src_b))),
            max(2, attr_int(op, "slice1", 16)),
        )
        emit("switch_inter_transpose", "inter_xpose", Engine.MAIN, it.inter_per_op_us)
        emit("tdma_dm_transpose", "tdma_xpose", Engine.DMA, it.tdma_per_op_us)
    if "fanout_mib" in op.attrs or "input_dim" in op.attrs:
        idim, chk = max(16, attr_int(op, "input_dim", 4096)), max(16, attr_int(op, "chunk", 16))
        fmib = max(0.01, attr_float(op, "fanout_mib", max(1, src_b) / 1_048_576.0))
        ring_c = wslaws.tdma_replicated_fanout_us(m, idim, chk, fmib, routing="ring")
        repl_c = wslaws.tdma_replicated_fanout_us(m, idim, chk, fmib, routing="replicated")
        if ring_c.ring_eligible:
            emit("tdma_ring_route", "tdma_ring", Engine.MAIN, max(m.sync_us, ring_c.total_us))
        emit("tdma_replicated_fanout", "tdma_repl_fan", Engine.DMA, repl_c.total_us, sram=2)
    return tuple(out)
