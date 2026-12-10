"""Packed GQA head-slot, sharded Broadcast01, InterTranspose, Split3, and dual-cluster VE laws."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine


class GqaPackedHeadSlotsCost(NamedTuple):
    pack_factor: int
    slice_utilization: float
    gather_gbps: float
    gather_per_pass_us: float
    tu_total_us: float
    attention_us: float
    total_us: float


class ShardedBcast01Cost(NamedTuple):
    custom_bcast_us: float
    bcast01_us: float
    hbm_multicast_us: float
    speedup_vs_custom: float
    speedup_vs_hbm: float
    prefer_bcast01: bool


class InterTransposeCost(NamedTuple):
    tdma_per_op_us: float
    inter_per_op_us: float
    speedup: float
    tdma_total_us: float
    inter_total_us: float
    prefer_inter_transpose: bool


class HbmMultiUnitSplitCost(NamedTuple):
    rw_bytes: int
    sync_us: float
    transfer_us: float
    effective_gbps: float
    latency_us: float


class DualClusterSigmoidMulCost(NamedTuple):
    dual_cluster_us: float
    single_cluster_us: float
    effective_gbps: float
    speedup: float
    latency_us: float


def gqa_packed_head_slots_us(
    m: Machine,
    kv_heads: int,
    groups: int,
    head_dim: int,
    unpacked_passes: int,
    *,
    pack_factor: int = 1,
    double_buffer: bool = False,
    layer_base_us: float = 0.0,
) -> GqaPackedHeadSlotsCost:
    """Price idle KV-head PE slot packing (4x TU, 3.05x gather BW) and pair double-buffering."""
    require_nonneg(
        kv_heads - 1,
        groups - 1,
        head_dim - 1,
        unpacked_passes,
        pack_factor - 1,
        layer_base_us,
    )
    max_pack = max(1, m.engines // min(m.engines, kv_heads))
    pf = min(pack_factor, max_pack)
    util_base = min(1.0, kv_heads / float(m.engines))
    util_eff = min(1.0, (kv_heads * pf) / float(m.engines))
    passes = math.ceil(unpacked_passes / pf) if unpacked_passes > 0 else 0
    hd_scale = (groups * head_dim) / (6.0 * 256.0)
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    s_sc = m.sync_us / 0.75
    nom_gbps = 285.0 + 582.0 * max(0.0, util_eff - 0.25) / 0.75
    eff_gbps = nom_gbps * (m.gather_tbps / 1.005)
    gather_p = 28.12 * hd_scale * pf * (285.0 / nom_gbps) * d_sc
    tu_p = 42.72 * hd_scale * (0.25 / util_base) * m_sc
    tu_tot = passes * tu_p
    if double_buffer and passes >= 2:
        attend_u = 0.749 * tu_p
        rest_u = tu_p - attend_u
        pair_u = gather_p + max(gather_p, attend_u) + tu_p + rest_u + 7.82 * s_sc
        attn_u = (passes // 2) * pair_u + (passes % 2) * (gather_p + tu_p)
    else:
        attn_u = passes * (gather_p + tu_p)
    total_u = layer_base_us * d_sc + attn_u
    return GqaPackedHeadSlotsCost(pf, util_eff, eff_gbps, gather_p, tu_tot, attn_u, total_u)


def sharded_broadcast01_vs_custom_us(
    m: Machine,
    flits_per_slice: int,
    ring_size: int,
    *,
    slice0: int = 1,
    single_source_flits: int | None = None,
    hbm_multicast_us: float = 8.38,
) -> ShardedBcast01Cost:
    """Compare sharded Broadcast01 all-gather (2.31 us) vs serial CustomBroadcast (32.90 us)."""
    require_nonneg(flits_per_slice - 1, ring_size - 1, slice0 - 1, hbm_multicast_us)
    ss_flits = (
        flits_per_slice * ring_size * 2 if single_source_flits is None else single_source_flits
    )
    require_nonneg(ss_flits - 1)
    b_sc = m.broadcast_tick_us / 0.001
    s_sc = m.sync_us / 0.75
    d_sc = 1.005 / m.gather_tbps
    custom_u = 0.132 * s_sc + (ss_flits * ring_size) * 0.0005 * b_sc
    bcast01_u = m.broadcast1_start_us + (flits_per_slice * ring_size * slice0) * 0.0038671875 * b_sc
    hbm_u = hbm_multicast_us * d_sc
    return ShardedBcast01Cost(
        custom_u,
        bcast01_u,
        hbm_u,
        custom_u / bcast01_u,
        hbm_u / bcast01_u if hbm_u > 0.0 else 0.0,
        bcast01_u < custom_u and (hbm_u == 0.0 or bcast01_u < hbm_u),
    )


def intertranspose_vs_tdma_us(
    m: Machine,
    slice_bytes: int,
    slice1: int = 16,
    *,
    fused_op: Literal["bf16_cast", "silu"] = "silu",
    occurrences: int = 1,
    base_us: float = 0.0,
) -> InterTransposeCost:
    """Compare SwitchConfig::InterTranspose (1.23-2.01 us) vs 16-slice TDMA DM transpose (6.45)."""
    require_nonneg(slice_bytes - 1, slice1 - 1, occurrences, base_us)
    d_sc = 0.180 / m.sram_tdma_tbps
    s_sc = m.sync_us / 0.75
    b_sc = m.inter_transpose_tick_us / 0.0077
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    scale = (slice_bytes / 1024.0) * (slice1 / 16.0)
    tdma_op = 0.45 * s_sc + 6.00 * scale * d_sc
    match fused_op:
        case "bf16_cast":
            inter_op = m.tu_start_us + 0.63 * scale * b_sc
        case "silu":
            inter_op = m.tu_start_us + 0.63 * scale * b_sc + 0.78 * scale * m_sc
        case _:
            assert_never(fused_op)
    base = base_us * (1.005 / m.gather_tbps)
    tdma_tot = base + occurrences * tdma_op
    inter_tot = base + occurrences * inter_op
    return InterTransposeCost(
        tdma_op, inter_op, tdma_op / inter_op, tdma_tot, inter_tot, inter_op < tdma_op
    )


def hbm_multi_unit_split_us(
    m: Machine,
    payload_bytes: int,
    units: int,
    *,
    zero_copy: bool = False,
) -> HbmMultiUnitSplitCost:
    """Price multi-unit strided HBM-to-HBM split copy (7 units: 33.81 us) vs zero-copy (0 us)."""
    require_nonneg(payload_bytes, units - 1)
    if zero_copy or payload_bytes == 0:
        return HbmMultiUnitSplitCost(0, 0.0, 0.0, 0.0, 0.0)
    rw = 2 * payload_bytes
    s_sc = m.sync_us / 0.75
    d_sc = m.gather_tbps / 1.005
    sync_u = units * 1.15 * s_sc
    xfer_u = rw / (271.7 * d_sc * 1000.0)
    lat = sync_u + xfer_u
    return HbmMultiUnitSplitCost(rw, sync_u, xfer_u, rw / (lat * 1000.0), lat)


def dual_cluster_sigmoid_mul_us(
    m: Machine,
    rw_bytes: int,
    *,
    dual_cluster: bool = True,
    serial_loops: int = 6,
) -> DualClusterSigmoidMulCost:
    """Price dual-cluster 1-pass VRF SigmoidMul (17.62 us) vs 1-cluster serial loops (35.79 us)."""
    require_nonneg(rw_bytes, serial_loops - 1)
    if rw_bytes == 0:
        return DualClusterSigmoidMulCost(0.0, 0.0, 0.0, 1.0, 0.0)
    d_sc = m.gather_tbps / 1.005
    s_sc = m.sync_us / 0.75
    dual_u = rw_bytes / (255.4 * d_sc * 1000.0)
    single_u = rw_bytes / (147.8 * d_sc * 1000.0) + serial_loops * 0.89 * s_sc
    lat = dual_u if dual_cluster else single_u
    return DualClusterSigmoidMulCost(
        dual_u, single_u, rw_bytes / (lat * 1000.0), single_u / dual_u, lat
    )
