"""Hardware contraction options, DP head-projection recovery, and 256-B BF16 pair specs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from ...ir import program as pr
from ...machine import laws
from ...machine.spec import Machine
from .burst_modes import int_attr


@dataclass(frozen=True, slots=True)
class HwOptions:
    trf_db_passes: int = 0
    trf_db_blocks: int = 4
    tu_calls: int = 0
    reduce_slices: int = 0
    packet_k: int = 0
    expanded_projs: int = 0
    vau_fmas: int = 0
    bcast1_row_split: bool = False
    slice_feature_bytes: int = 0
    commute_allreduce: bool = False
    dp_head_proj: bool = False
    vocab_shards: int = 1
    allow_out_pad: bool = False
    peer_waves: int = 1
    bf16_pair_parts: int = 0


DEFAULT_HW = HwOptions()


def parse_hw_opts(op: pr.Op) -> HwOptions:
    a = op.attrs
    dp_head = bool(
        a.get("dp_head_proj") or a.get("allow_out_pad_2048") or int_attr(op, "peer_waves", 1) > 1
    )
    return HwOptions(
        int_attr(op, "trf_db_passes"),
        max(1, int_attr(op, "trf_db_blocks", 4)),
        int_attr(op, "tu_calls"),
        int_attr(op, "reduce_slices"),
        int_attr(op, "packet_k"),
        int_attr(op, "expanded_projs"),
        int_attr(op, "vau_fmas"),
        bool(a.get("bcast1_row_split") or a.get("c0_dp_bcast1")),
        int_attr(op, "slice_feature_bytes"),
        bool(a.get("commute_allreduce")),
        dp_head,
        max(1, int_attr(op, "vocab_shards", 1)),
        bool(a.get("allow_out_pad_2048")),
        max(1, int_attr(op, "peer_waves", 1)),
        int_attr(op, "bf16_pair_parts"),
    )


class HeadPairSpec(NamedTuple):
    tag: str
    mac_us: float
    dma_us: float


def head_pair_specs(
    m: Machine,
    mc: int,
    kc: int,
    nc: int,
    wb: int,
    wdu: float,
    *,
    fp8: bool,
    hw: HwOptions,
) -> list[HeadPairSpec]:
    """Build DP head-projection (odd-256, pad-2048, peer compaction) and 256-B BF16 pair specs."""
    out: list[HeadPairSpec] = []
    if hw.dp_head_proj:
        odd_pen = 1.30 if (nc % 512 == 256) else 1.0
        head_m = laws.mac(m, max(1, mc * kc * nc), fp8=fp8, tu_cmds=2) + m.core_sync_us
        tag = "dp_head_odd256" if odd_pen > 1.0 else "dp_head_even"
        out.append(HeadPairSpec(tag, head_m, wdu * odd_pen))
        o_pad = math.ceil(nc / 2048) * 2048
        if hw.allow_out_pad and o_pad > nc and (o_pad - nc) / nc < 0.02:
            out.append(HeadPairSpec("dp_head_pad2048", head_m * (o_pad / nc), wdu * (o_pad / nc)))
        if hw.vocab_shards >= 2 and wb * hw.vocab_shards > 536_870_912:
            out.append(
                HeadPairSpec("dp_head_replicated", head_m * hw.vocab_shards, wdu * hw.vocab_shards)
            )
        if hw.peer_waves > 1:
            out.append(
                HeadPairSpec("dp_head_compact_peers", head_m / hw.peer_waves, wdu / hw.peer_waves)
            )
    if hw.bf16_pair_parts > 0:
        clk, bw_sc = 2.0 / m.clock_ghz, m.stream_tbps / 1.40
        out.append(HeadPairSpec("bf16_pair_256b", 6.38 * clk, 10.0 / bw_sc))
        out.append(HeadPairSpec("bf16_pair_strided128", 22.8 * clk, 29.7 / bw_sc))
    return out
