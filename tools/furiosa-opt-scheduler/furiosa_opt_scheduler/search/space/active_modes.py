"""Active search-space builders for L17 DM-write-BW multicast and L18 sub-256B store RMW."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir.program import Engine, Op, Space, TensorSpec
from ...machine import broadcast_rmw_laws as brl, kernel_laws as kl, laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate, make_tpl
from .fusion import build_io_cuts


def attr_int(op: Op, key: str, default: int = 0) -> int:
    raw = op.attrs.get(key)
    return int(raw) if isinstance(raw, (int, float)) else default


def multicast_candidates(
    op: Op,
    ins: list[TensorSpec | None],
    outs: list[TensorSpec | None],
    ip: Sequence[int],
    nb: int,
    m: Machine,
) -> Sequence[CutCandidate]:
    """Emit L17 DM-write-BW multicast and VRU-sharded alternative when fanout expands DM bytes."""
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
    l17_on = dst_cl > src_b and (fanout > 1 or "dst_bytes_per_cluster" in op.attrs)
    if not l17_on:
        st = (Step("tdma", Engine.DMA, base_us, (), ip_t),)
        return (make_candidate("multicast_tdma", op, base_io.in_cuts, base_io.out_cuts, st),)
    irb = max(1, attr_int(op, "inner_row_bytes", 512))
    in_sp = ins[0].space if (ins and ins[0] and ins[0].space != Space.UNKNOWN) else Space.HBM
    in_cuts = build_io_cuts(op, ins, outs, in_sp).in_cuts
    bc = brl.hbm_broadcast_sram_write_us(
        m,
        dst_cl,
        mode="hbm_broadcast",
        unique_hbm_bytes=max(1, src_b),
        inner_row_bytes=irb,
        fanout_slices=fanout,
        clusters=clusters,
    )
    c_tdma = make_candidate(
        "multicast_tdma",
        op,
        in_cuts,
        base_io.out_cuts,
        (Step("tdma_bcast", Engine.DMA, bc.broadcast_us, (), ip_t, 0, src_b),),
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
    """When run_bytes is explicitly tagged, price L18 RMW vs 256-B aligned BurstDm staging."""
    run_b = attr_int(op, "run_bytes", attr_int(op, "slice_run_bytes", 0))
    if run_b <= 0 or store_b <= 0:
        return None
    ip_t = tuple(ip)
    oc = build_io_cuts(op, ins, outs, Space.HBM).out_cuts
    raw_u = brl.unaligned_hbm_store_rmw_us(m, store_b, run_b).store_us
    ic_dm = (
        (make_tpl(ins[0], Space.DM), *(make_tpl(t, Space.HBM) for t in ins[1:]))
        if (scatter_layout and ins)
        else build_io_cuts(op, ins, outs, Space.DM).in_cuts
    )
    if run_b % brl.HBM_WRITE_UNIT_BYTES == 0:
        st_a = (Step(f"{prefix}_aligned_256b", Engine.DMA, raw_u, (), ip_t, 0, store_b),)
        return (make_candidate(f"{prefix}_aligned_256b_dm", op, ic_dm, oc, st_a, 1),)
    aligned_run = math.ceil(run_b / brl.HBM_WRITE_UNIT_BYTES) * brl.HBM_WRITE_UNIT_BYTES
    stage_u = laws.tdma(m, max(64, math.ceil(store_b / m.slices_per_chip)), run_bytes=256)
    burst_u = brl.unaligned_hbm_store_rmw_us(m, store_b, aligned_run).store_us
    st_rmw = (Step(f"{prefix}_unaligned_rmw", Engine.DMA, raw_u, (), ip_t, 0, store_b),)
    st_bst = (
        Step("burst_dm_stage", Engine.DMA, stage_u, (), ip_t),
        Step("burst_store_256b", Engine.DMA, burst_u, (0,), (), 0, store_b),
    )
    return (
        make_candidate(f"{prefix}_unaligned_rmw_dm", op, ic_dm, oc, st_rmw, 1),
        make_candidate(f"{prefix}_burst_256b_dm", op, ic_dm, oc, st_bst, 2),
    )
