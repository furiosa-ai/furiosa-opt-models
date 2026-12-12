"""Active HBM3 burst-cliff, 16-channel spread, DM handoff, FP8 transpose, and Sub offload modes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...cost.contention import inter_hop_us, prune_inter_repack, scatter_bank_us, write_64b_us
from ...ir.program import Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import broadcast_rmw_laws as brl, laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate
from .fusion import build_io_cuts

SCATTER_160B_GBPS: Final[float] = 13.35
SCATTER_PACK_GBPS: Final[float] = 474.0
ZERO_UNALIGNED_GBPS: Final[float] = 76.0
ZERO_PAIR_GBPS: Final[float] = 985.0
WRITE_64B_GBPS: Final[float] = 15.0
WRITE_128B_GBPS: Final[float] = 37.0
STRIDED_TILE_64B_GBPS: Final[float] = 37.0
STAGED_DM_REGROUP_GBPS: Final[float] = 595.0
COALESCED_HBM_WRITE_GBPS: Final[float] = 810.0
HBM_CH16_TBPS: Final[float] = 1.13
MIXED_RW_STREAM_TBPS: Final[float] = 1.03
BULK_STORE_RATIO_MAX: Final[float] = 0.15
FP8_XP_16B_US: Final[float] = 2.48
FP8_XP_8B_US: Final[float] = 3.62


def int_attr(op: Op, key: str, default: int = 0) -> int:
    raw = op.attrs.get(key)
    return int(raw) if isinstance(raw, (int, float)) else default


def float_attr(op: Op, key: str, default: float = 0.0) -> float:
    raw = op.attrs.get(key)
    return float(raw) if isinstance(raw, (int, float)) else default


def channel_spread_tbps(m: Machine, hidden_slices: int, slice_bytes: int) -> float:
    """Price contiguous multi-stream HBM3 BW across hidden slice count and per-slice burst."""
    burst_f = min(1.0, max(1, slice_bytes) / 256.0)
    hs = max(1, hidden_slices)
    ch_f = min(1.0, 0.50 + 0.50 * (hs - 4) / 12.0) if hs >= 4 else 0.50 * (hs / 4.0)
    return HBM_CH16_TBPS * burst_f * ch_f * (m.stream_tbps / 1.40)


def aligned_store_modes(
    op: Op,
    ic_dm: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    store_b: int,
    run_b: int,
    m: Machine,
    *,
    prefix: str,
    scatter_layout: bool,
) -> list[CutCandidate]:
    """Emit dummy-slot scatter, InterTranspose pack, ZeroPair, and sub-256B HBM3 write cliffs."""
    ic_t, oc_t, ip_k = tuple(ic_dm), tuple(oc), tuple(ip_t)
    bw_sc = m.stream_tbps / 1.40
    out: list[CutCandidate] = []
    if scatter_layout and ("unique_dummy_addrs" in op.attrs or "dummy_dump_slots" in op.attrs):
        uniq = max(1, int_attr(op, "unique_dummy_addrs", 1))
        slots = max(16, int_attr(op, "dummy_dump_slots", 384))
        act_sl = max(1, int_attr(op, "active_slices", m.slices_per_chip))
        base_u = laws.store(m, store_b, 256, active_slices=act_sl)
        u_bad, u_rr = scatter_bank_us(base_u, uniq, act_sl), scatter_bank_us(base_u, slots, act_sl)
        st_bad = (Step(f"{prefix}_dummy_fixed", Engine.DMA, u_bad, (), ip_k, 0, store_b),)
        st_rr = (Step(f"{prefix}_dummy_rr", Engine.DMA, u_rr, (), ip_k, 0, store_b),)
        out.append(make_candidate(f"{prefix}_dummy_fixed_slot", op, ic_t, oc_t, st_bad, 1))
        out.append(make_candidate(f"{prefix}_dummy_round_robin", op, ic_t, oc_t, st_rr, 1))
        return out
    pack_n = int_attr(op, "scatter_pack", 0)
    if scatter_layout and run_b < brl.HBM_WRITE_UNIT_BYTES and pack_n >= 2:
        raw_u = store_b / (SCATTER_160B_GBPS * (run_b / 160.0) * bw_sc * 1_000.0)
        flits = max(1, math.ceil(store_b / max(1, m.slices_per_chip * m.flit_bytes)))
        xp_u = laws.inter_transpose(m, flits, slice1=min(8, pack_n), slice0=1)
        dma_u = store_b / (SCATTER_PACK_GBPS * bw_sc * 1_000.0)
        st_bad = (Step(f"{prefix}_unaligned_rmw", Engine.DMA, raw_u, (), ip_k, 0, store_b),)
        st_pk = (
            Step("scatter_inter_xp", Engine.SUB, xp_u, (), ip_k),
            Step("scatter_pack_256b", Engine.DMA, dma_u, (0,), (), 0, store_b),
        )
        out.append(make_candidate(f"{prefix}_unaligned_rmw_dm", op, ic_t, oc_t, st_bad, 1))
        out.append(make_candidate(f"{prefix}_inter_pack_256b_dm", op, ic_t, oc_t, st_pk, 2))
        return out
    is_zero = bool(op.attrs.get("zero_init", False)) or int_attr(op, "zero_pair", 0) >= 2
    if not scatter_layout and is_zero and run_b % brl.HBM_WRITE_UNIT_BYTES != 0:
        un_u = store_b / (ZERO_UNALIGNED_GBPS * bw_sc * 1_000.0)
        pr_u = store_b / (ZERO_PAIR_GBPS * bw_sc * 1_000.0)
        st_un = (Step(f"{prefix}_unaligned_rmw", Engine.DMA, un_u, (), ip_k, 0, store_b),)
        st_pr = (Step(f"{prefix}_zero_pair_256b", Engine.DMA, pr_u, (), ip_k, 0, store_b),)
        out.append(make_candidate(f"{prefix}_unaligned_rmw_dm", op, ic_t, oc_t, st_un, 1))
        out.append(make_candidate(f"{prefix}_zero_pair_256b_dm", op, ic_t, oc_t, st_pr, 1))
        return out
    outer_st = int_attr(op, "outer_tile_stride", 1)
    if (
        not scatter_layout
        and run_b < brl.HBM_WRITE_UNIT_BYTES
        and (outer_st > 1 or bool(op.attrs.get("strided_dm_tile", False)))
    ):
        dir_u = store_b / (STRIDED_TILE_64B_GBPS * (run_b / 64.0) * bw_sc * 1_000.0)
        stg_u = store_b / (STAGED_DM_REGROUP_GBPS * bw_sc * 1_000.0)
        hbm_u = store_b / (COALESCED_HBM_WRITE_GBPS * bw_sc * 1_000.0)
        st_dir = (Step(f"{prefix}_strided_tile_{run_b}b", Engine.DMA, dir_u, (), ip_k, 0, store_b),)
        st_stg = (
            Step("dm_burst_regroup", Engine.DMA, stg_u, (), ip_k),
            Step("coalesced_hbm_write", Engine.DMA, hbm_u, (0,), (), 0, store_b),
        )
        out.append(make_candidate(f"{prefix}_strided_tile_{run_b}b", op, ic_t, oc_t, st_dir, 1))
        out.append(make_candidate(f"{prefix}_staged_coalesced_hbm", op, ic_t, oc_t, st_stg, 2))
        return out
    if not scatter_layout and ("inter_slice0" in op.attrs or "inter_flits" in op.attrs):
        clk = 2.0 / m.clock_ghz
        def_fl = math.ceil(store_b / max(1, m.slices_per_chip * m.flit_bytes))
        flits, s0 = (
            max(1, int_attr(op, "inter_flits", def_fl)),
            max(1, int_attr(op, "inter_slice0", 16)),
        )
        kept_b = max(1, int_attr(op, "kept_bytes", run_b))
        dir_u = (
            max(0.78 * clk, laws.store(m, store_b, 256, active_slices=256))
            if kept_b >= 256 and kept_b % 256 == 0
            else 6.5 * clk
        )
        st_dir = (Step("direct_strided_hbm", Engine.DMA, dir_u, (), ip_k, 0, store_b),)
        out.append(make_candidate(f"{prefix}_direct_strided_256b", op, ic_t, oc_t, st_dir, 1))
        if not prune_inter_repack(kept_b, flits, s0):
            xp_u = inter_hop_us(flits * s0, m.clock_ghz)
            wide_u = laws.store(m, store_b, 256, active_slices=m.slices_per_chip)
            st_xp = (
                Step("sub_inter_xp", Engine.SUB, xp_u, (), ip_k),
                Step("inter_hbm_store", Engine.DMA, wide_u, (0,), (), 0, store_b),
            )
            out.append(make_candidate(f"{prefix}_sub_inter_repack", op, ic_t, oc_t, st_xp, 2))
        return out
    if (
        not scatter_layout
        and run_b < brl.HBM_WRITE_UNIT_BYTES
        and ("write_slices" in op.attrs or bool(op.attrs.get("pack_dm_store", False)))
    ):
        clk = 2.0 / m.clock_ghz
        w_sl = max(1, int_attr(op, "write_slices", int_attr(op, "active_slices", 512)))
        raw_u = max(
            4.80 * clk,
            store_b / (WRITE_64B_GBPS * bw_sc * 1_000.0),
            write_64b_us(run_b, w_sl, m.stream_tbps),
        )
        pk_dm = (3.50 + 2.10 * min(1.0, w_sl / 512.0)) * clk
        pk_hbm = max(1.15 * clk, store_b / (COALESCED_HBM_WRITE_GBPS * bw_sc * 1_000.0))
        st_raw = (Step(f"{prefix}_direct_{run_b}b", Engine.DMA, raw_u, (), ip_k, 0, store_b),)
        st_pk = (
            Step("pack_dm_view", Engine.DMA, pk_dm, (), ip_k),
            Step("pack_hbm_256b", Engine.DMA, pk_hbm, (0,), (), 0, store_b),
        )
        out.append(make_candidate(f"{prefix}_direct_{run_b}b_sl{w_sl}", op, ic_t, oc_t, st_raw, 1))
        out.append(make_candidate(f"{prefix}_packed_256b_sl{w_sl}", op, ic_t, oc_t, st_pk, 2))
        return out
    if (
        not scatter_layout
        and run_b < brl.HBM_WRITE_UNIT_BYTES
        and (bool(op.attrs.get("inter_repack_store", False)) or "slice_write_bytes" in op.attrs)
    ):
        emp_gbps = WRITE_64B_GBPS if run_b <= 64 else WRITE_128B_GBPS
        raw_u = store_b / (emp_gbps * bw_sc * 1_000.0)
        flits = max(1, math.ceil(store_b / max(1, m.slices_per_chip * m.flit_bytes)))
        xp_u = laws.inter_transpose(m, flits, slice1=4 if run_b <= 64 else 8, slice0=1)
        wide_u = laws.store(m, store_b, 256, active_slices=m.slices_per_chip)
        st_raw = (Step(f"{prefix}_write_{run_b}b", Engine.DMA, raw_u, (), ip_k, 0, store_b),)
        st_rep = (
            Step("store_inter_xp", Engine.SUB, xp_u, (), ip_k),
            Step("store_burst_256b", Engine.DMA, wide_u, (0,), (), 0, store_b),
        )
        out.append(make_candidate(f"{prefix}_write_{run_b}b_cliff", op, ic_t, oc_t, st_raw, 1))
        out.append(make_candidate(f"{prefix}_inter_repack_256b", op, ic_t, oc_t, st_rep, 2))
    return out


def channel_spread_modes(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    ip: Sequence[int],
    tb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit 16-channel HBM3 hidden-split, DM handoff/bulk store, FP8 transpose, and Sub offload."""
    ip_t = tuple(ip)
    ic_h = build_io_cuts(op, list(ins), list(outs), Space.HBM).in_cuts
    oc_d = build_io_cuts(op, list(ins), list(outs), Space.DM).out_cuts
    bw_sc, clk = m.stream_tbps / 1.40, 2.0 / m.clock_ghz
    out: list[CutCandidate] = []
    if "hidden_slices" in op.attrs and tb > 0:
        hs = max(1, int_attr(op, "hidden_slices", 4))
        sl_b = max(1, int_attr(op, "slice_bytes", 2048))
        u_cur = tb / (channel_spread_tbps(m, hs, sl_b) * 1e6)
        u_fast = tb / (channel_spread_tbps(m, 16, max(256, sl_b)) * 1e6)
        st_c = (Step(f"hbm_ch{hs}", Engine.DMA, u_cur, (), ip_t, 0, tb),)
        st_f = (Step("hbm_ch16", Engine.DMA, u_fast, (), ip_t, 0, tb),)
        out.append(make_candidate(f"dma_hbm_ch{hs}_b{sl_b}", op, ic_h, oc_d, st_c, 2))
        out.append(make_candidate("dma_hbm_ch16_256b", op, ic_h, oc_d, st_f, 2))
    if ("write_bytes" in op.attrs and "read_bytes" in op.attrs) or "dm_handoff_bytes" in op.attrs:
        rb = max(1, int_attr(op, "read_bytes", tb))
        wb = max(0, int_attr(op, "write_bytes", 0))
        hb = max(0, int_attr(op, "dm_handoff_bytes", 0))
        hp = max(1, int_attr(op, "handoff_pages", 4))
        main_u = max(0.0, float_attr(op, "main_stream_us", 0.0)) * clk
        rw_tbps = MIXED_RW_STREAM_TBPS * bw_sc
        rd_u, wr_u = rb / (rw_tbps * 1e6), wb / (rw_tbps * 1e6)
        cs_pen = max(0.0, float_attr(op, "loop_sync_us", 2.0)) * clk
        st_str = (
            Step("stream_rw", Engine.DMA, rd_u + wr_u + cs_pen, (), ip_t, 0, rb + wb),
            Step("stream_main", Engine.MAIN, main_u, (), ip_t),
        )
        bulk_w = wr_u if (wb / float(rb)) > BULK_STORE_RATIO_MAX else wr_u * 0.5
        st_blk = (
            Step("bulk_read", Engine.DMA, rd_u, (), ip_t, 0, rb),
            Step("bulk_main", Engine.MAIN, main_u, (), ip_t),
            Step("bulk_store", Engine.DMA, bulk_w, (0, 1), (), 0, wb),
        )
        out.append(make_candidate("dma_stream_overlap", op, ic_h, oc_d, st_str, 2))
        out.append(make_candidate("dma_postloop_bulk_store", op, ic_h, oc_d, st_blk, 3))
        if hb > 0 and hp <= 16:
            net_u = max(0.5, (max(0, rb + wb - 2 * hb)) / (rw_tbps * 1e6))
            st_ho = (
                Step("dm_handoff_rw", Engine.DMA, net_u, (), ip_t, 0, max(0, rb + wb - 2 * hb)),
                Step("dm_handoff_main", Engine.MAIN, main_u, (), ip_t),
            )
            out.append(make_candidate("dma_dm_handoff", op, ic_h, oc_d, st_ho, hp))
    if "transpose_packet_bytes" in op.attrs:
        blks = max(1, int_attr(op, "transpose_blocks", 1))
        st16 = (Step("xp_fp8_16b", Engine.MAIN, blks * FP8_XP_16B_US * clk, (), ip_t),)
        st8 = (Step("xp_fp8_8b", Engine.MAIN, blks * FP8_XP_8B_US * clk, (), ip_t),)
        out.append(make_candidate("transpose_fp8_pkt16", op, oc_d, oc_d, st16, 1))
        out.append(make_candidate("transpose_fp8_pkt8", op, oc_d, oc_d, st8, 1))
    if "sub_busy_us" in op.attrs and "offload_us" in op.attrs:
        sub_u = max(0.0, float_attr(op, "sub_busy_us", 10.3)) * clk
        main_u = max(0.0, float_attr(op, "main_busy_us", 9.0)) * clk
        off_u = max(0.1, float_attr(op, "offload_us", 1.3)) * clk
        st_keep = (
            Step("sub_existing", Engine.SUB, sub_u, (), ip_t),
            Step("main_plus_off", Engine.MAIN, main_u + off_u, (), ip_t),
        )
        st_off = (
            Step("sub_existing", Engine.SUB, sub_u, (), ip_t),
            Step("sub_offload", Engine.SUB, off_u, (), ip_t),
            Step("main_base", Engine.MAIN, main_u, (), ip_t),
        )
        out.append(make_candidate("offload_keep_main", op, oc_d, oc_d, st_keep, 1))
        out.append(make_candidate("offload_to_sub", op, oc_d, oc_d, st_off, 1))
    return out
