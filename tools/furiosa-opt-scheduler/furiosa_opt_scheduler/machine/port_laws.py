"""Weight-width gather crossover, per-PE HBM3 port, linear ISR, indirect gather, and ChunkWy."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine

DELTA_PROJ_SLICE_KIB: Final[int] = 14
RESTORE_OUTPACKET8_US: Final[float] = 4.30
DEFAULT_GATHER_BW_GBPS: Final[float] = 1056.0
POST_PROJ_FIFO_STALL_US: Final[float] = 8.04
RING_3BUF_CRIT_STALL_US: Final[float] = 8.65
POST_ACT_FIFO_STALL_US: Final[float] = 7.11
PER_PE_HBM_PORT_GBPS: Final[float] = 190.325
PER_CLUSTER_HBM_CAP_GBPS: Final[float] = 652.4
CHIP_HBM_PORT_CAP_GBPS: Final[float] = 1190.0
ISR_RING256_FIXED_US: Final[float] = 0.18
ISR_RING256_US_PER_F32: Final[float] = 0.025
BLOCK_POOL_MIN_BYTES: Final[int] = 4_096
INDIRECT_256B_B1_US: Final[float] = 0.318313
INDIRECT_256B_ROW_SLOPE: Final[float] = (1.292084 - 0.318313) / 63.0
INDIRECT_512B_B1_US: Final[float] = 0.068359
INDIRECT_512B_ROW_SLOPE: Final[float] = (0.094628 - 0.068359) / 63.0
CHUNK_WY_GROSS_US: Final[float] = 67.5
CHUNK_WY_PROJ_SHRINK_B1_US: Final[float] = 35.56
CHUNK_WY_PROJ_SHRINK_B128_US: Final[float] = 42.81

GatherPlacement = Literal["loop_top", "after_first_proj", "ring_3buf", "after_activation"]


class WeightGatherCrossoverCost(NamedTuple):
    select_packed_4bit: bool
    delta_bytes_per_group: int
    delta_gather_per_group_us: float
    restore_saved_per_group_us: float
    placement_stall_per_group_us: float
    net_per_group_us: float
    crossover_bw_gbps: float
    total_us: float


class PerPeHbmPortCost(NamedTuple):
    active_clusters: int
    active_pes: int
    total_pes: int
    effective_gbps: float
    latency_us: float
    full_pe_us: float
    slowdown_ratio: float
    pe_underutilized: bool


class InterSliceReduceLinearCost(NamedTuple):
    slices: int
    reduced_f32_elements: int
    reduce_us: float
    ns_per_element: float
    launch_overhead_us: float
    total_us: float


class IndirectTokenGatherCost(NamedTuple):
    total_bytes: int
    contiguous_us: float
    gather_us: float
    ns_per_entry: float
    effective_gbps: float
    cliff_ratio: float
    requires_block_pool: bool
    total_us: float


class ChunkWyRecurrenceCost(NamedTuple):
    gross_chunk_wy_us: float
    proj_shrink_us: float
    net_delta_us: float
    batch_opt_penalty_us: float
    indirect_gather_us: float
    total_us: float


def weight_gather_dequant_crossover_us(
    m: Machine,
    expanded_projs: int,
    *,
    groups: int = 1,
    gather_bw_gbps: float = DEFAULT_GATHER_BW_GBPS,
    restore_us_per_proj: float = RESTORE_OUTPACKET8_US,
    placement: GatherPlacement = "loop_top",
    base_step_us: float = 0.0,
) -> WeightGatherCrossoverCost:
    """Price expanding packed 4-bit weights to FP8 gather vs on-chip OutPacket=8 restore."""
    require_nonneg(
        expanded_projs, groups - 1, gather_bw_gbps - 1e-9, restore_us_per_proj, base_step_us
    )
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    b_proj = DELTA_PROJ_SLICE_KIB * 1024 * m.slices_per_chip
    g_proj = (b_proj / (gather_bw_gbps * 1000.0)) * d_sc
    r_proj = restore_us_per_proj * m_sc
    match placement:
        case "loop_top":
            stall = 0.0
        case "after_first_proj":
            stall = POST_PROJ_FIFO_STALL_US
        case "ring_3buf":
            stall = RING_3BUF_CRIT_STALL_US
        case "after_activation":
            stall = RING_3BUF_CRIT_STALL_US + POST_ACT_FIFO_STALL_US
        case unreachable:
            assert_never(unreachable)
    stall_u = stall * d_sc if expanded_projs > 0 else 0.0
    dg_u, rs_u = expanded_projs * g_proj, expanded_projs * r_proj
    net_u = dg_u - rs_u + stall_u
    cross_bw = (b_proj / 1000.0) / restore_us_per_proj if restore_us_per_proj > 0.0 else 0.0
    tot_u = base_step_us * m_sc + groups * net_u
    return WeightGatherCrossoverCost(
        g_proj > r_proj, expanded_projs * b_proj, dg_u, rs_u, stall_u, net_u, cross_bw, tot_u
    )


def per_pe_hbm_port_us(
    m: Machine, total_bytes: int, *, active_clusters: int = 2, active_pes_per_cluster: int = 4
) -> PerPeHbmPortCost:
    """Price HBM3 read bandwidth partitioned across active PEs per cluster (4/8 vs 8/8 PEs)."""
    pes_cl = m.engines // m.clusters
    require_nonneg(total_bytes, active_clusters - 1, active_pes_per_cluster - 1)
    if active_clusters > m.clusters or active_pes_per_cluster > pes_cl:
        raise ValueError("active clusters or PEs per cluster exceed machine limits")
    d_sc, act_pes = m.gather_tbps / 1.005, active_clusters * active_pes_per_cluster
    cl_bw = min(PER_CLUSTER_HBM_CAP_GBPS, active_pes_per_cluster * PER_PE_HBM_PORT_GBPS)
    eff = min(CHIP_HBM_PORT_CAP_GBPS, active_clusters * cl_bw) * d_sc
    full_bw = min(PER_CLUSTER_HBM_CAP_GBPS, pes_cl * PER_PE_HBM_PORT_GBPS)
    full = min(CHIP_HBM_PORT_CAP_GBPS, m.clusters * full_bw) * d_sc
    if total_bytes == 0:
        return PerPeHbmPortCost(
            active_clusters, act_pes, m.engines, eff, 0.0, 0.0, 1.0, act_pes < m.engines
        )
    lat_u, full_u = total_bytes / (eff * 1000.0), total_bytes / (full * 1000.0)
    return PerPeHbmPortCost(
        active_clusters, act_pes, m.engines, eff, lat_u, full_u, lat_u / full_u, act_pes < m.engines
    )


def inter_slice_reduce_linear_us(
    m: Machine,
    reduced_f32_elements: int,
    *,
    slices: int = 256,
    calls: int = 1,
    unbatched_call_overhead_us: float = 0.0,
) -> InterSliceReduceLinearCost:
    """Price 256-slice InterSliceReduce linear ring payload (~25 ns/FP32 elem) and batching."""
    require_nonneg(reduced_f32_elements, slices - 1, calls - 1, unbatched_call_overhead_us)
    sw_sc = m.switch_hop_us / (33.13 / 8192.0)
    red_u = (
        calls * ISR_RING256_FIXED_US
        + reduced_f32_elements * ISR_RING256_US_PER_F32 * (slices / 256.0)
    ) * sw_sc
    launch_u = (calls - 1) * unbatched_call_overhead_us * sw_sc
    ns_el = (red_u * 1000.0) / reduced_f32_elements if reduced_f32_elements > 0 else 0.0
    return InterSliceReduceLinearCost(
        slices, reduced_f32_elements, red_u, ns_el, launch_u, red_u + launch_u
    )


def indirect_token_gather_cliff_us(
    m: Machine,
    entry_bytes: int,
    entries: int,
    *,
    concurrent_rows: int = 1,
    contiguous_block_pool: bool = False,
    aux_sparse_us: float = 0.0,
    base_layer_us: float = 0.0,
) -> IndirectTokenGatherCost:
    """Price descriptor-serialized per-token indirect HBM gather vs contiguous block pages."""
    require_nonneg(entry_bytes - 1, entries, concurrent_rows - 1, aux_sparse_us, base_layer_us)
    tot_b, d_sc = entry_bytes * entries, 1.005 / m.gather_tbps
    contig_u = tot_b / (m.gather_tbps * 1e6)
    req_pool = (not contiguous_block_pool) and entry_bytes < BLOCK_POOL_MIN_BYTES
    if not req_pool or entries == 0:
        g_u = contig_u
    else:
        rd = concurrent_rows - 1
        u256 = INDIRECT_256B_B1_US + INDIRECT_256B_ROW_SLOPE * rd
        u512 = INDIRECT_512B_B1_US + INDIRECT_512B_ROW_SLOPE * rd
        if entry_bytes <= 256:
            pe_u = u256 * (256.0 / entry_bytes)
        elif entry_bytes <= 512:
            f = (entry_bytes - 256.0) / 256.0
            pe_u = u256 * (1.0 - f) + u512 * f
        else:
            f = (entry_bytes - 512.0) / (BLOCK_POOL_MIN_BYTES - 512.0)
            pe_u = u512 * (1.0 - f) + (entry_bytes / (1.005 * 1e6)) * f
        g_u = max(contig_u, entries * pe_u * d_sc)
    ns_e = (g_u * 1000.0) / entries if entries > 0 else 0.0
    gbps = tot_b / (g_u * 1000.0) if g_u > 0.0 else 0.0
    ratio = g_u / contig_u if contig_u > 0.0 else 1.0
    tot_u = base_layer_us * d_sc + g_u + aux_sparse_us * d_sc
    return IndirectTokenGatherCost(tot_b, contig_u, g_u, ns_e, gbps, ratio, req_pool, tot_u)


def chunk_wy_recurrence_us(
    m: Machine,
    live_rows: int,
    *,
    include_chunk_wy: bool = True,
    chunks: int = 1,
    chunk_len: int = 128,
    batched_coeff: bool = True,
    dual_cluster_w8a8: bool = True,
    dm_live_prefix: bool = True,
    indirect_entry_bytes: int = 0,
    indirect_entries: int = 0,
    aux_sparse_us: float = 0.0,
    base_layer_us: float = 0.0,
) -> ChunkWyRecurrenceCost:
    """Price 4-chip fused ChunkWy recurrence, batched hybrid optimizations, and indirect cliffs."""
    require_nonneg(
        live_rows - 1,
        chunks,
        chunk_len - 1,
        indirect_entry_bytes,
        indirect_entries,
        aux_sparse_us,
        base_layer_us,
    )
    m_sc, d_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us, 1.005 / m.gather_tbps
    gross_u = chunks * CHUNK_WY_GROSS_US * (chunk_len / 128.0) * m_sc if include_chunk_wy else 0.0
    s_frac = min(1.0, (live_rows - 1) / 127.0)
    shrink_u = (CHUNK_WY_PROJ_SHRINK_B1_US + 7.25 * s_frac) * m_sc if include_chunk_wy else 0.0
    net_u = max(0.0, gross_u - shrink_u)
    coeff_p = (
        0.0
        if batched_coeff
        else (48.24 if live_rows <= 8 else (13.09 if live_rows <= 64 else 22.73)) * m_sc
    )
    opt_p = (
        coeff_p
        + (0.0 if dual_cluster_w8a8 else 6.90 * d_sc)
        + (0.0 if (dm_live_prefix or live_rows > 8) else 6.50 * d_sc)
    )
    ind_u = (
        indirect_token_gather_cliff_us(
            m,
            indirect_entry_bytes,
            indirect_entries,
            concurrent_rows=live_rows,
            aux_sparse_us=aux_sparse_us,
        ).total_us
        if indirect_entries > 0
        else 0.0
    )
    return ChunkWyRecurrenceCost(
        gross_u, shrink_u, net_u, opt_p, ind_u, base_layer_us * m_sc + net_u + opt_p + ind_u
    )
