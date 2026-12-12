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
class VocabPadSpec:
    """TP-sharded vocabulary padding geometry enforcing 2048-col and PacketBlock divisibility."""

    vocab: int
    tp: int = 2
    parts: int = 16
    passes: int = 16
    packet_block: int = 32


def padded_local_vocab(spec: VocabPadSpec) -> int:
    """Smallest V_local >= ceil(V/TP) divisible by 2048 and SliceOutputs * PacketBlock."""
    raw = math.ceil(max(1, spec.vocab) / max(1, spec.tp))
    out_sl = max(1, (256 // max(1, spec.parts)) * max(1, spec.passes))
    step = math.lcm(2048, out_sl * max(1, spec.packet_block))
    return math.ceil(raw / step) * step


def vocab_divisible(v_local: int, spec: VocabPadSpec) -> bool:
    """Check 2048-col alignment and SliceOutputs % PacketBlock == 0 for a local vocab shard."""
    out_sl = max(1, (256 // max(1, spec.parts)) * max(1, spec.passes))
    return (
        v_local > 0 and v_local % 2048 == 0 and v_local % (out_sl * max(1, spec.packet_block)) == 0
    )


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
    packet_block: int = 0
    vocab_total: int = 0
    head_parts: int = 16
    head_passes: int = 16


DEFAULT_HW = HwOptions()


def parse_hw_opts(op: pr.Op) -> HwOptions:
    a = op.attrs
    pkt_b = int_attr(op, "packet_block", int_attr(op, "vocab_packet_block", 0))
    v_tot = int_attr(op, "vocab_total", 0)
    dp_head = bool(
        a.get("dp_head_proj")
        or a.get("allow_out_pad_2048")
        or int_attr(op, "peer_waves", 1) > 1
        or pkt_b > 0
        or v_tot > 0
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
        pkt_b,
        v_tot,
        max(1, int_attr(op, "head_parts", 16)),
        max(1, int_attr(op, "head_passes", 16)),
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
    """Build DP head-projection (odd-256, pad-2048, TP PacketBlock, peer) and BF16 pair specs."""
    out: list[HeadPairSpec] = []
    if hw.dp_head_proj:
        odd_pen = 1.30 if (nc % 512 == 256) else 1.0
        head_m = laws.mac(m, max(1, mc * kc * nc), fp8=fp8, tu_cmds=2) + m.core_sync_us
        if hw.vocab_shards >= 2 and (hw.packet_block > 0 or hw.vocab_total > 0):
            v_tot = hw.vocab_total or nc * hw.vocab_shards
            vspec = VocabPadSpec(
                v_tot, hw.vocab_shards, hw.head_parts, hw.head_passes, max(1, hw.packet_block or 32)
            )
            v_pad = padded_local_vocab(vspec)
            out.append(
                HeadPairSpec(f"dp_head_tp_pad{v_pad}", head_m * (v_pad / nc), wdu * (v_pad / nc))
            )
            out.append(HeadPairSpec("dp_head_unsharded", head_m * (v_tot / nc), wdu * (v_tot / nc)))
            if not vocab_divisible(nc, vspec):
                return out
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
