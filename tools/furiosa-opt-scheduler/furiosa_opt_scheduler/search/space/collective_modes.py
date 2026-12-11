"""Active 2-chip, 4-chip PCIe floor, 4-bit packed, commuted, and fused Shard<N> collectives."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from ...cost.timeline import PCIE_UNIDIR_4CHIP_GBPS, PCIE_UNIDIR_SETUP_US
from ...ir.program import Op
from ...machine import decode_skew_laws as dsl, laws, window_sweep_laws as wsl
from ...machine.spec import Machine

TP4_ONLY_COLLECTIVES = frozenset(
    {"reduce_scatter", "all_gather", "broadcast", "all_to_all", "fast_allreduce"}
)


class PairAlt(NamedTuple):
    name: str
    us: float
    wire_bytes: int = 0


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
    if not use_floor and not can_commute:
        return ()
    sp = "hbm" if hbm else "dm"
    bounce = m.pdma_hbm_bounce_us if hbm else 0.0
    eb = max(0.5, in_eb)
    out: list[PairAlt] = []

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
    if can_commute:
        cpay = max(1, math.ceil(pay * ci / co))
        out.append(PairAlt(f"pcie_{tag}_commute_{sp}", pcie_floor_us(m, cpay) + bounce, 3 * cpay))
        if use_floor:
            cp4 = packed_4bit_us(cpay)
            out.append(PairAlt(f"pcie_{tag}_commute_fp4_{sp}", cp4.us, cp4.wire_bytes))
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


def tp2_small_alts(
    op: Op, m: Machine, pay: int, full_rows: int, *, hbm: bool, tag: str
) -> Sequence[PairAlt]:
    """Emit 1-hop BF16 DM-to-DM reduce_pair_hbm + fused AllReduceSmallNorm vs FP32 doubling."""
    out: list[PairAlt] = list(shard_reduce_alts(op, m, pay, hbm=hbm, tag=tag))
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
