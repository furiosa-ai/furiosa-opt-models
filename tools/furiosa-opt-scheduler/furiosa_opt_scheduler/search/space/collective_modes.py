"""Active 2-chip, 4-chip PCIe floor, 4-bit packed, commuted, and fused Shard<N> collectives."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final, NamedTuple

from ...cost.timeline import PCIE_UNIDIR_4CHIP_GBPS, PCIE_UNIDIR_SETUP_US
from ...ir.program import Op
from ...machine import decode_skew_laws as dsl, laws, window_sweep_laws as wsl
from ...machine.pdma_fifo_laws import pcie_prefix_bcast4_us
from ...machine.spec import Machine
from .peer_modes import PairAlt as PairAlt, peer_link_alts

CHIP_ONCE_DM_US: Final[float] = 2.25
AR_STRIDED_128B_GBPS: Final[float] = 25.0
AR_WIDE_256B_GBPS: Final[float] = 135.0
AR_STRIDED_DEC_EXTRA_US: Final[float] = 6.1
PCIE_BCAST2_CONTIG_GBPS: Final[float] = 41.0
PCIE_BCAST2_STRIDED_GBPS: Final[float] = 21.0
PCIE_BCAST2_MIN_BURST: Final[int] = 1_280
PCIE_OUT_AR_GBPS: Final[float] = 16.3
AR_ROUND_SYNC_US: Final[float] = 12.0
TP4_ONLY_COLLECTIVES = frozenset(
    {"reduce_scatter", "all_gather", "broadcast", "all_to_all", "fast_allreduce"}
)


class ClusterImbalance(NamedTuple):
    static_gap_us: float
    balanced_gap_us: float


def cluster_imbalance_us(
    m: Machine, group_loads: Sequence[float], base_work_us: float
) -> ClusterImbalance:
    """Price skewed multi-cluster CoreSync dead gap for static split vs snake-paired packing."""
    vals = [max(0.0, float(v)) for v in group_loads if float(v) > 0.0]
    if len(vals) < 2 or base_work_us <= 0.0:
        return ClusterImbalance(0.0, 0.0)
    tot = sum(vals)
    cl = max(2, m.clusters)
    half = math.ceil(len(vals) / cl)
    st_buckets = [sum(vals[i * half : (i + 1) * half]) for i in range(cl)]
    st_gap = ((max(st_buckets) - min(st_buckets)) / tot) * base_work_us + m.core_sync_us
    bal_buckets = [0.0] * cl
    for v in sorted(vals, reverse=True):
        idx = min(range(cl), key=lambda k: bal_buckets[k])
        bal_buckets[idx] += v
    bal_gap = ((max(bal_buckets) - min(bal_buckets)) / tot) * base_work_us + m.core_sync_us
    return ClusterImbalance(st_gap, bal_gap)


def pcie_floor_us(m: Machine, peer_bytes: int, *, peers: int = 3) -> float:
    """Price unidirectional multi-chip PCIe collective floor (~34 GB/s across peer copies)."""
    if peer_bytes <= 0 or peers <= 0:
        return 0.0
    bw_gbps = PCIE_UNIDIR_4CHIP_GBPS * (m.pcie_upstream_gbps / 45.90)
    return PCIE_UNIDIR_SETUP_US + (peers * peer_bytes) / (bw_gbps * 1_000.0)


def four_chip_alts(
    op: Op, m: Machine, pay: int, *, hbm: bool, tag: str, in_eb: float
) -> Sequence[PairAlt]:
    """Emit 34 GB/s 4-chip floor, 4-bit packed collective, and pre-projection commuted modes."""
    if pay <= 0:
        return ()
    ck = str(op.attrs.get("collective", "")).lower()
    use_floor = bool(op.attrs.get("allow_packed_4bit", False)) or ck in (
        "broadcast",
        "all_to_all",
        "fast_allreduce",
    )
    raw_ci, raw_co = op.attrs.get("commute_in_dim"), op.attrs.get("commute_out_dim")
    ci = int(raw_ci) if isinstance(raw_ci, (int, float)) else 0
    co = int(raw_co) if isinstance(raw_co, (int, float)) else 0
    can_commute = 0 < ci < co
    wants_ov = bool(op.attrs.get("allow_mc_overlap", False)) or "tdma_ops_in_closure" in op.attrs
    wants_rnd = bool(op.attrs.get("allreduce_rounds", False)) or "allreduce_chips" in op.attrs
    wants_pfx = bool(op.attrs.get("to_hbm_prefix", False)) or "pdma_prefix_rows" in op.attrs
    if not use_floor and not can_commute and not wants_ov and not wants_rnd and not wants_pfx:
        return ()
    sp = "hbm" if hbm else "dm"
    bounce = m.pdma_hbm_bounce_us if hbm else 0.0
    eb = max(0.5, in_eb)
    out: list[PairAlt] = []
    if wants_pfx:
        raw_nr = op.attrs.get("pdma_prefix_rows", 1)
        n_live = max(0, int(raw_nr) if isinstance(raw_nr, (int, float)) else 1)
        raw_ic = op.attrs.get("concurrent_ic_tdma_us", 0.0)
        ic_u = max(0.0, float(raw_ic)) if isinstance(raw_ic, (int, float)) else 0.0
        pfx_u = pcie_prefix_bcast4_us(m, pay, live_rows=n_live, concurrent_ic_tdma_us=ic_u)
        out.append(PairAlt(f"pcie_{tag}_prefix_{sp}", pfx_u, 3 * pay if n_live > 0 else 0))
        if not use_floor and not can_commute and not wants_ov and not wants_rnd:
            return out
    if wants_rnd:
        raw_nc = op.attrs.get("allreduce_chips", m.chips)
        nc = max(2, int(raw_nc) if isinstance(raw_nc, (int, float)) else max(2, m.chips))
        bw_out = PCIE_OUT_AR_GBPS * (m.pcie_upstream_gbps / 45.90)
        sync_u = AR_ROUND_SYNC_US * (2.0 / m.clock_ghz)
        b_1rnd = (nc - 1) * pay
        b_2rnd = round((2.0 * (nc - 1) / nc) * pay)
        u_1rnd = sync_u + b_1rnd / (bw_out * 1_000.0) + bounce
        u_2rnd = 2.0 * sync_u + b_2rnd / (bw_out * 1_000.0) + bounce
        out.append(PairAlt(f"pcie_{tag}_1rnd_bcast_{sp}", u_1rnd, b_1rnd))
        out.append(PairAlt(f"pcie_{tag}_2rnd_rs_ag_{sp}", u_2rnd, b_2rnd))
        if not use_floor and not can_commute and not wants_ov:
            return out

    def packed_4bit_us(nbytes: int) -> PairAlt:
        pay4 = max(1, math.ceil(nbytes * (0.5 / eb)))
        elems = max(1, round(nbytes / eb))
        pack_u = laws.ve(m, max(1, math.ceil(elems / m.slices_per_chip)))
        dec_u = laws.fp4_restore(m, elems)
        return PairAlt("", pcie_floor_us(m, pay4) + pack_u + dec_u + bounce, 3 * pay4)

    out.append(PairAlt(f"pcie_{tag}_floor34_{sp}", pcie_floor_us(m, pay) + bounce, 3 * pay))
    if use_floor:
        p4 = packed_4bit_us(pay)
        out.append(PairAlt(f"pcie_{tag}_fp4_{sp}", p4.us, p4.wire_bytes))
        raw_sb = op.attrs.get("store_burst_bytes", op.attrs.get("ar_store_burst_bytes", 0))
        sbb = int(raw_sb) if isinstance(raw_sb, (int, float)) else 0
        if 0 < sbb < 256:
            pay4 = max(1, math.ceil(pay * (0.5 / eb)))
            sc = m.stream_tbps / 1.40
            nar_u = (
                p4.us
                + pay4 / (AR_STRIDED_128B_GBPS * (sbb / 128.0) * sc * 1_000.0)
                + AR_STRIDED_DEC_EXTRA_US * (pay4 / 655_360.0) / sc
            )
            wid_u = p4.us + pay4 / (AR_WIDE_256B_GBPS * sc * 1_000.0)
            out.append(PairAlt(f"pcie_{tag}_fp4_strided{sbb}_{sp}", nar_u, p4.wire_bytes))
            out.append(PairAlt(f"pcie_{tag}_fp4_wide256_{sp}", wid_u, p4.wire_bytes))
    if can_commute:
        cpay = max(1, math.ceil(pay * ci / co))
        out.append(PairAlt(f"pcie_{tag}_commute_{sp}", pcie_floor_us(m, cpay) + bounce, 3 * cpay))
        if use_floor:
            cp4 = packed_4bit_us(cpay)
            out.append(PairAlt(f"pcie_{tag}_commute_fp4_{sp}", cp4.us, cp4.wire_bytes))
    if wants_ov:
        raw_ov = op.attrs.get("overlap_main_us", 0.0)
        ov_u = max(0.0, float(raw_ov)) if isinstance(raw_ov, (int, float)) else 0.0
        raw_td = op.attrs.get("tdma_ops_in_closure", 0)
        td_in = max(0, int(raw_td)) if isinstance(raw_td, (int, float)) else 0
        base_f = pcie_floor_us(m, pay) + bounce
        pre_u = max(base_f, ov_u) if td_in == 0 else (base_f + ov_u + m.multi_chip_once_us)
        post_u = base_f + ov_u + m.multi_chip_once_us
        out.append(PairAlt(f"pcie_{tag}_pre_acquire_{sp}", pre_u, 3 * pay))
        out.append(PairAlt(f"pcie_{tag}_post_acquire_{sp}", post_u, 3 * pay))
    return out


def shard_reduce_alts(op: Op, m: Machine, pay: int, *, hbm: bool, tag: str) -> Sequence[PairAlt]:
    """Emit fused Shard<N> collective crossover vs unfused path when shard_elems is tagged."""
    if pay <= 0 or "shard_elems" not in op.attrs:
        return ()
    raw_el = op.attrs.get("shard_elems", 5120)
    raw_ps = op.attrs.get("shard_passes", 1)
    sh_el = max(1, int(raw_el) if isinstance(raw_el, (int, float)) else 5120)
    passes = max(1, int(raw_ps) if isinstance(raw_ps, (int, float)) else 1)
    sp = "hbm" if hbm else "dm"
    base_u = laws.pcie_pair(m, pay) if hbm else laws.pcie_p2p(m, pay, to_hbm=False)
    fused = wsl.shard_reduce_and_c0_envelope_us(
        m, passes=passes, shard_elems=sh_el, fused_shard_reduce=True, base_step_us=base_u
    )
    unfused = wsl.shard_reduce_and_c0_envelope_us(
        m, passes=passes, shard_elems=sh_el, fused_shard_reduce=False, base_step_us=base_u
    )
    return (
        PairAlt(f"fused_shard_{tag}_{sp}", max(m.sync_us, fused.total_us)),
        PairAlt(f"unfused_shard_{tag}_{sp}", max(m.sync_us, unfused.total_us)),
    )


def dm_shuffle_alts(op: Op, m: Machine, pay: int, *, hbm: bool, tag: str) -> Sequence[PairAlt]:
    """Price 2x ChipOnce barrier cost per DM-to-DM chip_shuffle (merged vs split shuffles)."""
    if hbm or pay <= 0:
        return ()
    if "dm_shuffle_splits" not in op.attrs and not bool(op.attrs.get("split_dm_shuffle", False)):
        return ()
    raw_sp = op.attrs.get("dm_shuffle_splits", 2)
    splits = max(2, int(raw_sp) if isinstance(raw_sp, (int, float)) else 2)
    raw_ov = op.attrs.get("split_overlap_us", 0.0)
    ov_u = max(0.0, float(raw_ov) if isinstance(raw_ov, (int, float)) else 0.0)
    wire_u = laws.tdma_chip_shuffle(m, pay)
    once_u = 2.0 * CHIP_ONCE_DM_US * (2.0 / m.clock_ghz)
    merged_u = wire_u + once_u
    split_u = max(0.0, wire_u - ov_u) + splits * once_u
    return (
        PairAlt(f"dm_shuffle_merged_{tag}_dm", merged_u, pay),
        PairAlt(f"dm_shuffle_split{splits}_{tag}_dm", split_u, pay),
    )


def bcast2_burst_alts(op: Op, m: Machine, pay: int, *, hbm: bool, tag: str) -> Sequence[PairAlt]:
    """Price 2-chip PCIe broadcast burst contiguity (>=1280B on 256 slices vs strided 640B/128)."""
    if pay <= 0 or ("bcast_burst_bytes" not in op.attrs and "bcast_live_slices" not in op.attrs):
        return ()
    raw_bb = op.attrs.get("bcast_burst_bytes", 640)
    raw_sl = op.attrs.get("bcast_live_slices", 128)
    raw_nb = op.attrs.get("bcast_bursts_per_slice", 4)
    bb = max(1, int(raw_bb) if isinstance(raw_bb, (int, float)) else 640)
    lsl = max(1, int(raw_sl) if isinstance(raw_sl, (int, float)) else 128)
    nb = max(1, int(raw_nb) if isinstance(raw_nb, (int, float)) else 4)
    sc = m.pcie_upstream_gbps / 45.90
    sp = "hbm" if hbm else "dm"
    contig_u = pay / (PCIE_BCAST2_CONTIG_GBPS * sc * 1_000.0)
    out = [PairAlt(f"bcast2_contig_{tag}_{sp}", contig_u, pay)]
    if bb < PCIE_BCAST2_MIN_BURST or lsl < 256 or nb > 1:
        bw_st = PCIE_BCAST2_STRIDED_GBPS * min(1.0, bb / 640.0) * min(1.0, lsl / 128.0) * sc
        out.append(PairAlt(f"bcast2_strided{bb}_{tag}_{sp}", pay / (bw_st * 1_000.0), pay))
    return out


def tp2_small_alts(
    op: Op, m: Machine, pay: int, full_rows: int, *, hbm: bool, tag: str
) -> Sequence[PairAlt]:
    """Emit 1-hop BF16 DM-to-DM reduce_pair_hbm, fused AllReduceSmallNorm, and DM shuffle modes."""
    out: list[PairAlt] = list(shard_reduce_alts(op, m, pay, hbm=hbm, tag=tag))
    out.extend(dm_shuffle_alts(op, m, pay, hbm=hbm, tag=tag))
    out.extend(bcast2_burst_alts(op, m, pay, hbm=hbm, tag=tag))
    out.extend(peer_link_alts(op, m, pay, hbm=hbm, tag=tag))
    if pay <= 0 or not (0 < full_rows <= 64):
        return out
    sp = "hbm" if hbm else "dm"
    wire_u = pay / (m.pcie_send_dir_gbps * 1_000.0)
    bf16_c = dsl.tp2_small_batch_collective_and_items_us(
        m, live_rows=full_rows, use_1hop_bf16_reduce=True, use_fused_ar_norm=True
    )
    fp32_c = dsl.tp2_small_batch_collective_and_items_us(
        m, live_rows=full_rows, use_1hop_bf16_reduce=False, use_fused_ar_norm=False
    )
    bounce = 0.5 * m.pdma_hbm_bounce_us if hbm else 0.0
    onehop_u = bf16_c.chip_once_ar_us + wire_u + bounce
    doubling_u = max(fp32_c.chip_once_ar_us, laws.pcie_pair(m, pay * 2))
    out.extend(
        (
            PairAlt(f"reduce_pair_hbm_{tag}_{sp}", onehop_u),
            PairAlt(f"reduce_doubling_{tag}_{sp}", doubling_u),
        )
    )
    ck = str(op.attrs.get("collective", "")).lower()
    if bool(op.attrs.get("fuse_norm", False)) or ck == "allreduce_norm" or op.op_type == "ar_norm":
        out.append(
            PairAlt(f"allreduce_small_norm_{tag}_{sp}", 0.5 * bf16_c.ar_norm_layer_us + wire_u)
        )
        out.append(
            PairAlt(f"allreduce_unfused_norm_{tag}_{sp}", 0.5 * fp32_c.ar_norm_layer_us + wire_u)
        )
    return out
