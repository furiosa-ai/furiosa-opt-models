"""Active 2-chip small-batch collective candidates (1-hop BF16 DM-to-DM vs FP32 doubling)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from ...ir.program import Op
from ...machine import decode_skew_laws as dsl, laws
from ...machine.spec import Machine


class PairAlt(NamedTuple):
    name: str
    us: float


def tp2_small_alts(
    op: Op, m: Machine, pay: int, full_rows: int, *, hbm: bool, tag: str
) -> Sequence[PairAlt]:
    """Emit 1-hop BF16 DM-to-DM reduce_pair_hbm + fused AllReduceSmallNorm vs FP32 doubling."""
    if pay <= 0 or not (0 < full_rows <= 64):
        return ()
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
    out: list[PairAlt] = [
        PairAlt(f"reduce_pair_hbm_{tag}_{sp}", onehop_u),
        PairAlt(f"reduce_doubling_{tag}_{sp}", doubling_u),
    ]
    ck = str(op.attrs.get("collective", "")).lower()
    if bool(op.attrs.get("fuse_norm", False)) or ck == "allreduce_norm" or op.op_type == "ar_norm":
        out.append(
            PairAlt(f"allreduce_small_norm_{tag}_{sp}", 0.5 * bf16_c.ar_norm_layer_us + wire_u)
        )
        out.append(
            PairAlt(f"allreduce_unfused_norm_{tag}_{sp}", 0.5 * fp32_c.ar_norm_layer_us + wire_u)
        )
    return out
