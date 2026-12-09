"""Pure RNGD compute, memory, link, and multi-chip collective physics laws."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

from .engine_laws import (
    EngineTransferCost as EngineTransferCost,
    GatherPlacementCost as GatherPlacementCost,
    SwitchVsTdmaChoice as SwitchVsTdmaChoice,
    TransferEngine as TransferEngine,
    TransferOp as TransferOp,
    WaveResidencyChoice as WaveResidencyChoice,
    dm_strided_transpose_us as dm_strided_transpose_us,
    gather_issuer_stall_us as gather_issuer_stall_us,
    is_switch_bound_transfer as is_switch_bound_transfer,
    single_wave_residency_choice as single_wave_residency_choice,
    switch_vs_tdma_choice as switch_vs_tdma_choice,
    te_f8_transpose_us as te_f8_transpose_us,
    transfer_engine_us as transfer_engine_us,
    ve_i32_intra_reduce_us as ve_i32_intra_reduce_us,
)
from .link_laws import (
    ShuffleChoice as ShuffleChoice,
    assert_never,
    chip_reduce as chip_reduce,
    collective_topology_us as collective_topology_us,
    intra_node_shuffle_us as intra_node_shuffle_us,
    pcie_cross_pair as pcie_cross_pair,
    pcie_p2p as pcie_p2p,
    pcie_pair as pcie_pair,
    pdma_hbm_shuffle as pdma_hbm_shuffle,
    prefer_tdma_chip_shuffle as prefer_tdma_chip_shuffle,
    require_nonneg,
    tdma_chip_shuffle as tdma_chip_shuffle,
)
from .spec import Machine


class DecodeStepCost(NamedTuple):
    dma_us: float
    main_us: float


def mac(
    m: Machine,
    ops: int,
    *,
    fp8: bool = False,
    fp32: bool = False,
    tu_cmds: int = 1,
    inline_switch_us: float = 0.0,
    whole_trf_refill: bool = False,
) -> float:
    require_nonneg(ops, inline_switch_us, tu_cmds - 1)
    scale = 2.0 if fp8 else (0.5 if fp32 else 1.0)
    dpe = ops / (m.macs_per_pe_us * m.engines * scale)
    return tu_cmds * m.tu_start_us + dpe * (2.5 if whole_trf_refill else 1.0) + inline_switch_us


def ve(
    m: Machine,
    per_slice: int,
    *,
    sub: bool = False,
    sfu: bool = False,
    tu_cmds: int = 1,
    repl_factor: int = 1,
    uses_stash: bool = False,
) -> float:
    require_nonneg(per_slice, tu_cmds - 1, repl_factor - 1)
    rate = m.main_values_ns if (sfu or not sub) else m.sub_bytes_ns
    mult = (2.0 if uses_stash else 1.0) * (m.sub_switch_slowdown if sub else 1.0)
    return tu_cmds * m.tu_start_us + (per_slice * repl_factor * mult) / (1000.0 * rate)


def sfu(
    m: Machine, per_slice: int, *, sub: bool = False, tu_cmds: int = 1, repl_factor: int = 1
) -> float:
    return ve(m, per_slice, sub=sub, sfu=True, tu_cmds=tu_cmds, repl_factor=repl_factor)


def fp4_restore(m: Machine, elems: int, *, width: float = 8.0) -> float:
    if elems < 0 or width <= 0.0:
        raise ValueError("elems must be nonnegative and width positive")
    return 0.0 if elems == 0 else elems / (m.slices_per_chip * width * 1000.0) + 0.23


def sto_trf(
    m: Machine, slabs: float, *, stationary: bool = False, sub_strided: bool = False
) -> float:
    require_nonneg(slabs)
    base = slabs * (m.stationary_us if stationary else m.slab_us)
    return base * m.sub_strided_factor if sub_strided else base


def wy_chunk_recurrence(
    m: Machine, seq_len: int, heads: int = 16, *, head_dim: int = 128, chunk_size: int = 64
) -> float:
    if seq_len < 0 or min(heads, head_dim, chunk_size) <= 0:
        raise ValueError("invalid chunk recurrence geometry")
    if seq_len == 0:
        return 0.0
    chunks, cs = math.ceil(seq_len / chunk_size), m.slices_per_chip // m.clusters
    ce = (heads / m.clusters) * chunk_size * head_dim / cs
    ie = (heads / m.clusters) * chunk_size * chunk_size / cs
    fl = max(1, math.ceil((ce * 2.0) / 32.0))
    aux = (
        3.0 * m.tu_start_us
        + 8.0 * fl * m.broadcast_tick_us
        + (ce * 2.0) / (1000.0 * m.sub_bytes_ns)
    )
    aux += broadcast(m, fl, 4, 4) + m.sync_us
    ops = heads * chunk_size * head_dim * (4 * chunk_size + 3 * head_dim)
    return chunks * (mac(m, ops) + ve(m, math.ceil(8.0 * ce + 4.0 * ie)) + aux)


def gdn_decode_step(
    m: Machine,
    state_bytes: int,
    rows: int,
    *,
    heads: int = 12,
    head_dim: int = 128,
    waves: int = 4,
    fp32: bool = True,
) -> DecodeStepCost:
    if state_bytes < 0 or min(rows, heads, head_dim, waves) < 1:
        raise ValueError("invalid GDN decode geometry")
    dma = gather(m, state_bytes, rows * heads) + store(
        m, state_bytes, 256, active_slices=m.slices_per_chip
    )
    ops = rows * heads * head_dim * head_dim * 2
    per_sl = math.ceil((ops * (2 if fp32 else 1)) / m.slices_per_chip)
    return DecodeStepCost(dma, mac(m, ops, fp32=fp32, tu_cmds=waves) + ve(m, per_sl, tu_cmds=waves))


def gather(
    m: Machine,
    size: int,
    indices: int = 0,
    *,
    trusted: bool = True,
    slice_kib: int | None = None,
    random_512b: bool = False,
) -> float:
    require_nonneg(size, indices)
    if size == 0 and (trusted or indices == 0):
        return 0.0
    if random_512b:
        tbps = m.random_512b_gather_tbps
    elif slice_kib is None:
        tbps = m.gather_tbps
    elif slice_kib <= 0:
        raise ValueError("slice_kib must be positive")
    else:
        frac = min(1.0, max(0.0, (slice_kib - 64) / 64.0))
        tbps = m.gather_64k_tbps + frac * (m.gather_128k_tbps - m.gather_64k_tbps)
    return m.gather_start_us + size / (tbps * 1e6) + (0.0 if trusted else indices * m.pert_index_us)


def burst(
    m: Machine,
    size: int,
    *,
    pe_fraction: float = 1.0,
    fanout: int = 1,
    run_bytes: int | None = None,
) -> float:
    if (
        size < 0
        or not (0.0 < pe_fraction <= 1.0)
        or fanout < 1
        or (run_bytes is not None and run_bytes <= 0)
    ):
        raise ValueError("invalid burst arguments")
    base = size * (1.0 + m.burst_fanout_slope * (fanout - 1)) / (1e6 * m.burst_tbps * pe_fraction)
    return base + m.burst_8b_read_us if (size > 0 and run_bytes and run_bytes <= 8) else base


def store(m: Machine, size: int, width: int, *, active_slices: int | None = None) -> float:
    if size < 0 or width <= 0 or (active_slices is not None and active_slices < 1):
        raise ValueError("invalid store arguments")
    if size == 0:
        return 0.0
    if width <= 8:
        base = m.burst_8b_write_us + size / 16384.0 * 3.83
    elif width == 128:
        base = size / 524288.0 * m.rmw128_us
    elif width == 256:
        base = max(size / 1_048_576.0 * 1.35, m.store_launch_us)
    else:
        base = size / 16384.0 * (3.83 if width <= 64 else 0.51)
    if active_slices is None or active_slices >= m.slices_per_chip:
        return base
    pe_frac = max(1, math.ceil(active_slices / 64)) / m.engines
    cliff = m.burst_8b_write_us * (64 - active_slices) / 64.0 if active_slices < 64 else 0.0
    narrow = (
        m.store_launch_us + (size / 1_048_576.0 * 1.35) * m.slices_per_chip / active_slices + cliff
    )
    return max(base, narrow) if width == 256 else max(base / pe_frac + cliff, narrow)


def broadcast(
    m: Machine,
    flits: int,
    slice1: int,
    slice0: int = 1,
    *,
    mode: Literal["flits", "tiles"] = "flits",
    sub: bool = False,
    fetch_bytes: int | None = None,
) -> float:
    fb = m.flit_bytes if fetch_bytes is None else fetch_bytes
    require_nonneg(flits, slice1 - 1, slice0 - 1, fb - 1)
    sf, mult = max(1, math.ceil(m.flit_bytes / fb)), (m.sub_strided_factor if sub else 1.0)
    if mode == "flits":
        return m.broadcast_start_us + flits * slice1 * slice0 * sf * m.broadcast_tick_us * mult
    if mode == "tiles":
        return m.broadcast1_start_us + flits * slice0 * sf * m.broadcast1_tile_us * mult
    assert_never(mode)


def transpose(
    m: Machine,
    flits: int,
    s1: int,
    s0: int,
    *,
    inner_stride_bytes: int = 0,
    fetch_bytes: int = 32,
    ppc: int = 1,
) -> float:
    require_nonneg(flits, s1 - 1, s0 - 1, inner_stride_bytes, fetch_bytes - 1, ppc - 1)
    hit = fetch_bytes <= 8 and inner_stride_bytes > 0 and inner_stride_bytes % 256 == 0 and ppc < 4
    fac = 1.0 + m.bank_conflict_512b_factor / ppc if hit else 1.0
    return m.tu_start_us + flits * s1 * s0 * m.transpose_tick_us * fac


def inter_transpose(m: Machine, blocks: int, slice1: int = 8, slice0: int = 8) -> float:
    require_nonneg(blocks, slice1 - 1, slice0 - 1)
    return m.tu_start_us + blocks * slice1 * slice0 * m.inter_transpose_tick_us


def tdma(m: Machine, per_slice_bytes: int, *, run_bytes: int | None = None) -> float:
    if per_slice_bytes < 0 or (run_bytes is not None and run_bytes <= 0):
        raise ValueError("invalid tdma arguments")
    rb = per_slice_bytes if run_bytes is None else run_bytes
    rate = 128_000 if per_slice_bytes <= 2048 and rb >= 64 and rb % 64 == 0 else 62_500
    return max(0.85, 0.18 + per_slice_bytes * 64 * (m.engines // m.clusters) / rate)


def sram_tdma_copy(
    m: Machine,
    nbytes: int,
    *,
    cross_cluster: bool = False,
    repl_factor: int = 1,
    waves: int = 1,
) -> float:
    require_nonneg(nbytes, repl_factor - 1, waves - 1)
    if nbytes == 0:
        return 0.0
    if cross_cluster and repl_factor >= 4:
        eff = nbytes * repl_factor
        return (
            m.broadcast_load_start_us
            + eff / (m.clusters * m.cross_cluster_dm_repl_tbps * 1e6)
            + 4 * waves * m.sync_us
        )
    tbps = m.dm_crosscluster_tbps if cross_cluster else m.sram_tdma_tbps
    return m.broadcast_load_start_us + nbytes / (tbps * 1e6) + (m.sync_us if cross_cluster else 0.0)


def custom_broadcast(m: Machine, size: int, ring_size: int | None = None) -> float:
    if size < 0 or (ring_size is not None and ring_size < 1):
        raise ValueError("invalid custom_broadcast arguments")
    if ring_size is not None:
        return 0.55 + (m.custom_broadcast_256_32k_us - 0.55) * (size / 32768.0) * (
            ring_size / 256.0
        )
    return 4.75 + ((size + 255) // 256) * 64 * m.switch_hop_us
