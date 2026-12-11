"""Active 2-chip small-batch and fused Shard<N> collective candidates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from ...ir.program import Op
from ...machine import decode_skew_laws as dsl, laws, window_sweep_laws as wsl
from ...machine.spec import Machine


class PairAlt(NamedTuple):
    name: str
    us: float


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
