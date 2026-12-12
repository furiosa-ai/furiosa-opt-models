"""Peer PCIe link pricing, bridged manifold pass modes, and cross-branch sync placement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, NamedTuple

from ...cost.contention import sync_hoist_gain
from ...cost.timeline import PCIE_PEER_PDMA_GBPS, PCIE_PEER_TDMA_GBPS
from ...ir.program import Engine, Op, OpRole, Space, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate
from .fusion import build_io_cuts

PCIE_PEER_BCAST_PDMA_GBPS: Final[float] = 24.4
PCIE_PEER_A2A_PDMA_GBPS: Final[float] = 14.3
PCIE_PDMA_FIFO_STAGE1_US: Final[float] = 6.26
PCIE_BCAST2_CONTIG_GBPS: Final[float] = 41.0
PCIE_BCAST2_SWEET640_GBPS: Final[float] = 32.8
PCIE_BCAST2_MID320_GBPS: Final[float] = 20.5
PCIE_BCAST2_MIN80_GBPS: Final[float] = 10.0
PCIE_BCAST2_STRIDED_GBPS: Final[float] = 21.0
PCIE_BCAST2_MIN_BURST: Final[int] = 1_280
MANIFOLD_2PASS_4D_US: Final[float] = 106.40
MANIFOLD_4PASS_4D_US: Final[float] = 154.68
MANIFOLD_2PASS_4P_US: Final[float] = 201.65
MANIFOLD_4PASS_4P_US: Final[float] = 285.52


class PairAlt(NamedTuple):
    name: str
    us: float
    wire_bytes: int = 0


def peer_link_alts(op: Op, m: Machine, pay: int, *, hbm: bool, tag: str) -> Sequence[PairAlt]:
    """Price 1-peer 2-4 MB tdma (~35 GB/s + Main overlap) vs pdma (14-24 GB/s) and FIFO queue."""
    ck = str(op.attrs.get("collective", "")).lower()
    wants_p = bool(op.attrs.get("peer_tdma_vs_pdma", False)) or "pdma_stage1_control" in op.attrs
    if pay <= 0 or not wants_p:
        return ()
    sc, sp = m.pcie_upstream_gbps / 45.90, ("hbm" if hbm else "dm")
    ov_raw = op.attrs.get("overlap_main_us", 0.0)
    ov_u = max(0.0, float(ov_raw)) if isinstance(ov_raw, (int, float)) else 0.0
    tdma_u = pay / (PCIE_PEER_TDMA_GBPS * sc * 1_000.0)
    p_bw = (
        PCIE_PEER_A2A_PDMA_GBPS
        if ck == "all_to_all"
        else (PCIE_PEER_BCAST_PDMA_GBPS if ck == "broadcast" else PCIE_PEER_PDMA_GBPS)
    )
    pdma_u = pay / (p_bw * sc * 1_000.0)
    if bool(op.attrs.get("concurrent_tdma_pcie", False)):
        pdma_u *= 2.5
    if bool(op.attrs.get("pdma_stage1_control", False)):
        pdma_u += PCIE_PDMA_FIFO_STAGE1_US * (2.0 / m.clock_ghz)
    return (
        PairAlt(f"peer_tdma_ov_{tag}_{sp}", max(tdma_u, ov_u), pay),
        PairAlt(f"peer_pdma_{tag}_{sp}", pdma_u, pay),
    )


def bcast2_burst_gbps(bb: int, lsl: int, nb: int) -> float:
    """Price 2-chip PCIe broadcast burst-size frontier (80/320/640/1280 B/slice)."""
    if nb <= 1:
        if bb >= PCIE_BCAST2_MIN_BURST and lsl >= 128:
            return PCIE_BCAST2_CONTIG_GBPS
        if bb <= 80:
            return PCIE_BCAST2_MIN80_GBPS * (bb / 80.0)
        if bb <= 320:
            return PCIE_BCAST2_MIN80_GBPS + (PCIE_BCAST2_MID320_GBPS - PCIE_BCAST2_MIN80_GBPS) * (
                (bb - 80) / 240.0
            )
        hi640 = PCIE_BCAST2_SWEET640_GBPS if lsl >= 256 else PCIE_BCAST2_STRIDED_GBPS
        if bb <= 640:
            return PCIE_BCAST2_MID320_GBPS + (hi640 - PCIE_BCAST2_MID320_GBPS) * (
                (bb - 320) / 320.0
            )
        return hi640 + (PCIE_BCAST2_CONTIG_GBPS - hi640) * ((bb - 640) / 640.0)
    floor80 = PCIE_BCAST2_MIN80_GBPS * min(1.0, bb / 80.0)
    return max(floor80, PCIE_BCAST2_STRIDED_GBPS * min(1.0, bb / 640.0) * min(1.0, lsl / 128.0))


def bcast2_burst_alts(op: Op, m: Machine, pay: int, *, hbm: bool, tag: str) -> Sequence[PairAlt]:
    """Price 2-chip PCIe broadcast burst Pareto frontier (80/320/640/1280 B) & slice load cost."""
    if pay <= 0 or ("bcast_burst_bytes" not in op.attrs and "bcast_live_slices" not in op.attrs):
        return ()
    raw_bb = op.attrs.get("bcast_burst_bytes", 640)
    raw_sl = op.attrs.get("bcast_live_slices", 128)
    raw_nb = op.attrs.get("bcast_bursts_per_slice", 4)
    raw_ld = op.attrs.get("bcast_paired_load_bytes", 0)
    bb = max(1, int(raw_bb) if isinstance(raw_bb, (int, float)) else 640)
    lsl = max(1, int(raw_sl) if isinstance(raw_sl, (int, float)) else 128)
    nb = max(1, int(raw_nb) if isinstance(raw_nb, (int, float)) else 4)
    ld_b = max(0, int(raw_ld) if isinstance(raw_ld, (int, float)) else 0)
    sc, sp = m.pcie_upstream_gbps / 45.90, ("hbm" if hbm else "dm")
    ld_256 = laws.gather(m, ld_b, trusted=True) if ld_b > 0 else 0.0
    ld_128 = (ld_256 + 2.47 * (1.005 / m.gather_tbps)) if ld_b > 0 else 0.0
    contig_u = pay / (PCIE_BCAST2_CONTIG_GBPS * sc * 1_000.0) + ld_128
    out = [PairAlt(f"bcast2_contig_{tag}_{sp}", contig_u, pay)]
    if ld_b > 0:
        sw640_u = pay / (PCIE_BCAST2_SWEET640_GBPS * sc * 1_000.0) + ld_256
        out.append(PairAlt(f"bcast2_sweet640_{tag}_{sp}", sw640_u, pay))
    if (bb < PCIE_BCAST2_MIN_BURST or lsl < 256 or nb > 1) and not (
        ld_b > 0 and bb == 640 and lsl >= 256 and nb <= 1
    ):
        bw_st = bcast2_burst_gbps(bb, lsl, nb) * sc
        ld_u = ld_256 if lsl >= 256 else ld_128
        out.append(PairAlt(f"bcast2_strided{bb}_{tag}_{sp}", pay / (bw_st * 1_000.0) + ld_u, pay))
    return out


def special_other_cands(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    ip_t: Sequence[int],
    nb: int,
    m: Machine,
) -> Sequence[CutCandidate] | None:
    """Emit bridged manifold-site pass modes and cross-branch conditional sync placement modes."""
    ip_tup = tuple(ip_t)
    if op.op_type == "manifold_site" or "manifold_passes" in op.attrs:
        io_h = build_io_cuts(op, list(ins), list(outs), Space.HBM)
        scale_bw = 1.40 / m.stream_tbps
        raw_r = op.attrs.get("manifold_rows", 2048)
        rows = int(raw_r) if isinstance(raw_r, (int, float)) else 2048
        big = rows >= 3072
        br_u = (MANIFOLD_2PASS_4P_US if big else MANIFOLD_2PASS_4D_US) * scale_bw
        un_u = (MANIFOLD_4PASS_4P_US if big else MANIFOLD_4PASS_4D_US) * scale_bw
        return (
            make_candidate(
                "manifold_bridged_2pass",
                op,
                io_h.in_cuts,
                io_h.out_cuts,
                (Step("manifold_2pass", Engine.DMA, br_u, (), ip_tup, 0, nb),),
                2,
            ),
            make_candidate(
                "manifold_unbridged_4pass",
                op,
                io_h.in_cuts,
                io_h.out_cuts,
                (Step("manifold_4pass", Engine.DMA, un_u, (), ip_tup, 0, nb * 2),),
                2,
            ),
        )
    if op.role == OpRole.SYNC and "p_taken" in op.attrs:
        io_s = build_io_cuts(op, list(ins), list(outs), Space.DM)
        pt = float(op.attrs.get("p_taken", 0.5))
        ov_s = float(op.attrs.get("overlap_saved_us", 0.0))
        sc_u = float(op.attrs.get("sync_cost_us", m.sync_us))
        hoist_u = max(0.0, sc_u - sync_hoist_gain(pt, ov_s, sc_u))
        sink_u = max(0.0, pt * sc_u + pt * ov_s)
        return (
            make_candidate(
                "cond_sync_hoisted",
                op,
                io_s.in_cuts,
                io_s.out_cuts,
                (Step("cond_sync_hoist", Engine.SYNC, hoist_u, (), ip_tup),),
                1,
            ),
            make_candidate(
                "cond_sync_sunk",
                op,
                io_s.in_cuts,
                io_s.out_cuts,
                (Step("cond_sync_sink", Engine.SYNC, sink_u, (), ip_tup),),
                1,
            ),
        )
    return None
