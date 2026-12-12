"""Peer PCIe link pricing, bridged manifold pass modes, and cross-branch sync placement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, NamedTuple

from ...cost.contention import sync_hoist_gain
from ...cost.timeline import PCIE_PEER_PDMA_GBPS, PCIE_PEER_TDMA_GBPS
from ...ir.program import Engine, Op, OpRole, Space, TensorSpec
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate
from .fusion import build_io_cuts

PCIE_PEER_BCAST_PDMA_GBPS: Final[float] = 24.4
PCIE_PEER_A2A_PDMA_GBPS: Final[float] = 14.3
PCIE_PDMA_FIFO_STAGE1_US: Final[float] = 6.26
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
