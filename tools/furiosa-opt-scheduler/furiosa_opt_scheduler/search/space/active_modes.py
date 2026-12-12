"""Active search-space builders for L17 DM-write-BW multicast and L18 sub-256B store RMW."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir.program import Engine, Op, Program, ShapeTemplate, Space, TensorSpec, dtype_bytes
from ...machine import (
    broadcast_rmw_laws as brl,
    dpe_rate_laws as drl,
    kernel_laws as kl,
    laws,
    merge_bcast_laws as mbl,
    pdma_fifo_laws as pfl,
)
from ...machine.spec import Machine
from .burst_modes import aligned_store_modes, int_attr as attr_int
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl
from .dma_modes import multicast_hw_modes
from .fusion import build_io_cuts
from .sram_modes import bcast_ring_reject, hbm_bcast_cand, iter_wave_modes, weight_mcast_modes
from .transfer_modes import multicast_sram_us


def switch_ring_cands(
    op: Op,
    in_cuts: Sequence[ShapeTemplate],
    out_cuts: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    src_b: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit SwitchConfig slice0>=32 ring-hop cliff and CustomBroadcast ring vs TDMA StoS."""
    ic, oc, ip_k = tuple(in_cuts), tuple(out_cuts), tuple(ip_t)
    out: list[CutCandidate] = []
    if "slice0" in op.attrs or bool(op.attrs.get("allow_switch_slice0", False)):
        hi_s0 = max(32, attr_int(op, "slice0", 64))
        c1 = drl.switch_slice0_ring_hop_us(m, max(1, src_b), slice0=1)
        c64 = drl.switch_slice0_ring_hop_us(m, max(1, src_b), slice0=hi_s0)
        s1 = (Step("sw_s0_1", Engine.MAIN, c1.switch_us, (), ip_k),)
        s64 = (Step(f"sw_s0_{hi_s0}", Engine.MAIN, c64.switch_us, (), ip_k),)
        out.append(make_candidate("switch_slice0_1", op, ic, oc, s1, 1))
        out.append(make_candidate(f"switch_slice0_{hi_s0}", op, ic, oc, s64, 1))
    if ("ring_size" in op.attrs and not bool(op.attrs.get("sharded_bcast01", False))) or bool(
        op.attrs.get("custom_broadcast", False)
    ):
        rsz = max(2, attr_int(op, "ring_size", 256))
        pkts = max(1, attr_int(op, "packets", max(1, math.ceil(src_b / max(1, m.flit_bytes)))))
        tdma_b = attr_int(op, "tdma_broadcast_bytes", 0)
        rc = pfl.switch_ring_broadcast_vs_stos_us(m, max(1, src_b), ring_size=rsz, packets=pkts)
        if tdma_b > 0:
            out.append(hbm_bcast_cand(op, ic, oc, ip_k, tdma_b, m))
        if not bcast_ring_reject(m, pkts, rsz, tdma_b):
            st_c = (Step("custom_bcast", Engine.MAIN, rc.custom_broadcast_us, (), ip_k),)
            out.append(make_candidate(f"custom_bcast_ring{rsz}", op, ic, oc, st_c, 1))
        src_pes = attr_int(op, "source_pes", 0)
        stos_u = (
            laws.sram_tdma_copy(m, max(1, src_b), source_pes=src_pes)
            if src_pes > 0
            else rc.tdma_stos_us
        )
        if tdma_b == 0 or src_pes > 0:
            out.append(
                make_candidate(
                    "tdma_stos_copy",
                    op,
                    ic,
                    oc,
                    (Step("tdma_stos", Engine.DMA, stos_u, (), ip_k),),
                    1,
                )
            )
    out.extend(weight_mcast_modes(op, ic, oc, ip_k, src_b, m))
    out.extend(multicast_hw_modes(op, ic, oc, ip_k, src_b, m))
    return out


def multicast_candidates(
    op: Op,
    ins: list[TensorSpec | None],
    outs: list[TensorSpec | None],
    ip: Sequence[int],
    nb: int,
    m: Machine,
) -> Sequence[CutCandidate]:
    """Emit DM-write-BW multicast, replica floor, switch/ring cliff, and StoS fanout modes."""
    ip_t = tuple(ip)
    base_io = build_io_cuts(op, ins, outs, Space.DM)
    base_us = laws.tdma(m, max(64, math.ceil(nb / m.slices_per_chip)), run_bytes=64)
    src_b = attr_int(op, "unique_hbm_bytes", ins[0].nbytes if (ins and ins[0]) else nb)
    clusters = max(1, attr_int(op, "clusters", m.clusters))
    out_b = outs[0].nbytes if (outs and outs[0]) else 0
    inferred_fan = max(1, round(out_b / max(1, src_b))) if out_b > src_b else 1
    fanout = max(1, attr_int(op, "fanout_slices", inferred_fan))
    inferred_dst = max(out_b, src_b * fanout) // clusters if fanout > 1 else 0
    dst_cl = attr_int(op, "dst_bytes_per_cluster", inferred_dst)
    in_sp = ins[0].space if (ins and ins[0] and ins[0].space != Space.UNKNOWN) else Space.HBM
    in_cuts = build_io_cuts(op, ins, outs, in_sp).in_cuts
    sw_cands = switch_ring_cands(op, in_cuts, base_io.out_cuts, ip_t, src_b, m)
    if sw_cands:
        return tuple(sw_cands)
    if fanout >= 16 and (src_b <= 4096 or bool(op.attrs.get("stos_fanout", False))):
        src_sl = max(1, attr_int(op, "src_slices", 32))
        live_r = max(1, attr_int(op, "live_rows", 16))
        sf = drl.stos_fanout_vs_hbm_multicast_us(
            m, fanout=fanout, src_slices=src_sl, live_rows=live_r, active_experts=1
        )
        return (
            make_candidate(
                "multicast_hbm_1280b",
                op,
                in_cuts,
                base_io.out_cuts,
                (Step("hbm_mcast", Engine.DMA, sf.hbm_multicast_us, (), ip_t, 0, src_b),),
                2,
            ),
            make_candidate(
                "multicast_stos_fanout",
                op,
                in_cuts,
                base_io.out_cuts,
                (Step("stos_fanout", Engine.DMA, sf.stos_fanout_us, (), ip_t),),
                2,
            ),
        )
    l17_on = dst_cl > src_b and (fanout > 1 or "dst_bytes_per_cluster" in op.attrs)
    if not l17_on:
        st = (Step("tdma", Engine.DMA, base_us, (), ip_t),)
        return (make_candidate("multicast_tdma", op, base_io.in_cuts, base_io.out_cuts, st),)
    irb = max(1, attr_int(op, "inner_row_bytes", 512))
    bc = brl.hbm_broadcast_sram_write_us(
        m,
        dst_cl,
        mode="hbm_broadcast",
        unique_hbm_bytes=max(1, src_b),
        inner_row_bytes=irb,
        fanout_slices=fanout,
        clusters=clusters,
    )
    rep_n = max(1, attr_int(op, "broadcast_replicas", max(1, fanout // clusters)))
    rep_c = mbl.tdma_slice_bcast_replica_us(
        m,
        src_hbm_bytes=max(1, src_b),
        dst_dm_bytes_per_cluster=max(1, dst_cl),
        broadcast_replicas=rep_n,
    )
    tdma_u = max(bc.broadcast_us, rep_c.bcast_us, multicast_sram_us(m, src_b, fanout))
    c_tdma = make_candidate(
        "multicast_tdma",
        op,
        in_cuts,
        base_io.out_cuts,
        (Step("tdma_bcast", Engine.DMA, tdma_u, (), ip_t, 0, src_b),),
        2,
    )
    ld_u = laws.gather(m, src_b) if src_b > 0 else m.gather_start_us
    vru_b = max(m.flit_bytes, src_b // max(1, min(64, fanout)))
    vru_u = kl.dmn_broadcast_us(m, vru_b, min(256, fanout))
    c_vru = make_candidate(
        "multicast_sharded_vru",
        op,
        in_cuts,
        base_io.out_cuts,
        (
            Step("sharded_load", Engine.DMA, ld_u, (), ip_t, 0, src_b),
            Step("vru_bcast", Engine.MAIN, vru_u, (0,), ()),
        ),
        2,
    )
    return (c_tdma, c_vru)


def unaligned_store_candidates(
    op: Op,
    ins: list[TensorSpec | None],
    outs: list[TensorSpec | None],
    ip: Sequence[int],
    store_b: int,
    m: Machine,
    *,
    prefix: str,
    scatter_layout: bool,
) -> Sequence[CutCandidate] | None:
    """Price sub-256B HBM store/DestinationIndirect RMW cliff vs 256-B aligned BurstDm staging."""
    atom_b = attr_int(op, "atom_bytes", attr_int(op, "dest_atom_bytes", 0))
    fb_b = (
        attr_int(op, "burst_bytes", 256 if "unique_dummy_addrs" in op.attrs else 0)
        if scatter_layout
        else attr_int(op, "slice_write_bytes", attr_int(op, "kept_bytes", 0))
    )
    run_b = attr_int(op, "run_bytes", attr_int(op, "slice_run_bytes", atom_b or fb_b))
    if run_b <= 0 or store_b <= 0:
        return None
    ip_t, oc = tuple(ip), build_io_cuts(op, ins, outs, Space.HBM).out_cuts
    raw_u = brl.unaligned_hbm_store_rmw_us(m, store_b, run_b).store_us
    ic_dm = (
        (make_tpl(ins[0], Space.DM), *(make_tpl(t, Space.HBM) for t in ins[1:]))
        if (scatter_layout and ins)
        else build_io_cuts(op, ins, outs, Space.DM).in_cuts
    )
    if l27 := aligned_store_modes(
        op, ic_dm, oc, ip_t, store_b, run_b, m, prefix=prefix, scatter_layout=scatter_layout
    ):
        return tuple(l27)
    if run_b % brl.HBM_WRITE_UNIT_BYTES == 0:
        st_a = (Step(f"{prefix}_aligned_256b", Engine.DMA, raw_u, (), ip_t, 0, store_b),)
        return (make_candidate(f"{prefix}_aligned_256b_dm", op, ic_dm, oc, st_a, 1),)
    aligned_run = math.ceil(run_b / brl.HBM_WRITE_UNIT_BYTES) * brl.HBM_WRITE_UNIT_BYTES
    stage_u = laws.tdma(m, max(64, math.ceil(store_b / m.slices_per_chip)), run_bytes=256)
    burst_u = brl.unaligned_hbm_store_rmw_us(m, store_b, aligned_run).store_us
    indirect = atom_b > 0 or any(
        bool(op.attrs.get(k, False))
        for k in ("destination_indirect", "table_scatter", "indirect_scatter")
    )
    if scatter_layout and indirect and run_b < brl.HBM_WRITE_UNIT_BYTES:
        # Sub-256B indirect/table scatter hits a 54x cliff at <=128B (15x for 129..255B).
        raw_u = max(raw_u, (54.0 if run_b <= 128 else 15.0) * burst_u)
    st_rmw = (Step(f"{prefix}_unaligned_rmw", Engine.DMA, raw_u, (), ip_t, 0, store_b),)
    st_bst = (
        Step("burst_dm_stage", Engine.DMA, stage_u, (), ip_t),
        Step("burst_store_256b", Engine.DMA, burst_u, (0,), (), 0, store_b),
    )
    return (
        make_candidate(f"{prefix}_unaligned_rmw_dm", op, ic_dm, oc, st_rmw, 1),
        make_candidate(f"{prefix}_burst_256b_dm", op, ic_dm, oc, st_bst, 2),
    )


def ve_div_candidates(op: Op, prog: Program, m: Machine) -> Sequence[CutCandidate]:
    """Price iterative vector_fp_div (~118 cyc/4-lane vec) vs Mode10 recip and iter wave modes."""
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    io = build_io_cuts(op, ins, outs, Space.DM)
    if it_c := iter_wave_modes(op, io.in_cuts, io.out_cuts, ip, nb, m):
        return tuple(it_c)
    if op.op_type not in ("div", "fp_div", "vector_fp_div") and not (
        op.attrs.get("vector_fp_div") or op.attrs.get("allow_recip_mul")
    ):
        return ()
    ot = outs[0] if outs else (ins[0] if ins else None)
    eb = max(0.5, dtype_bytes(ot.dtype) if ot else 2.0)
    rows = max(1, attr_int(op, "rows", infer_rows(ot)))
    cols = max(1, attr_int(op, "cols", max(1, round(nb / max(1.0, rows * eb)))))
    waves, w_rows = max(1, attr_int(op, "waves", max(1, math.ceil(rows / 16)))), min(rows, 16)
    tile_el = max(4, attr_int(op, "tile_elems", w_rows * cols))
    vec_us = 118.0 / (4.0 * 1000.0 * m.clock_ghz)
    div_u = waves * tile_el * vec_us
    recip_u = waves * (w_rows * vec_us + tile_el / (1000.0 * m.main_values_ns))
    s_div = (Step("ve_fp_div", Engine.MAIN, div_u, (), ip),)
    s_rec = (Step("ve_mode10_recip_mul", Engine.MAIN, recip_u, (), ip),)
    return (
        make_candidate("ve_fp_div_dm", op, io.in_cuts, io.out_cuts, s_div, 1),
        make_candidate("ve_recip_mul_dm", op, io.in_cuts, io.out_cuts, s_rec, 1),
    )
