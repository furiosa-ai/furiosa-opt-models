"""Pure RNGD HBM DMA, switch broadcast, and transpose physics laws."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, assert_never

from .link_laws import require_nonneg
from .spec import Machine

FANOUT_TIER_SLICES = 8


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
    require_nonneg(size, fanout - 1)
    if not (0.0 < pe_fraction <= 1.0) or (run_bytes is not None and run_bytes <= 0):
        raise ValueError("invalid burst arguments")
    base = size * (1.0 + m.burst_fanout_slope * (fanout - 1)) / (1e6 * m.burst_tbps * pe_fraction)
    return base + m.burst_8b_read_us if (size > 0 and run_bytes and run_bytes <= 8) else base


def store(m: Machine, size: int, width: int, *, active_slices: int | None = None) -> float:
    if size < 0 or width <= 0 or (active_slices is not None and active_slices < 1):
        raise ValueError("invalid store arguments")
    if size == 0:
        return 0.0
    atom = math.gcd(width, 256)
    if width <= 8 or atom <= 8:
        base = m.burst_8b_write_us + size / 16384.0 * 3.83
    elif atom == 128:
        base = size / 524288.0 * m.rmw128_us
    elif atom == 256:
        base = max(size / 1_048_576.0 * 1.35, m.store_launch_us)
    else:
        base = size / 16384.0 * 3.83
    if active_slices is None or active_slices >= m.slices_per_chip:
        return base
    pe_frac = max(1, math.ceil(active_slices / 64)) / m.engines
    cliff = m.burst_8b_write_us * (64 - active_slices) / 64.0 if active_slices < 64 else 0.0
    narrow = (
        m.store_launch_us + (size / 1_048_576.0 * 1.35) * m.slices_per_chip / active_slices + cliff
    )
    return max(base, narrow) if atom == 256 else max(base / pe_frac + cliff, narrow)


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


@dataclass(frozen=True, slots=True)
class SwitchFanout:
    """Broadcast1 ring-fanout pricing capturing 2x switch traffic above slice1 = 8."""

    flits: int
    slice1: int
    slice0: int = 1
    ops: int = 1
    base_us: float = 0.0
    trf_pad_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.flits,
            self.slice1 - 1,
            self.slice0 - 1,
            self.ops,
            self.base_us,
            self.trf_pad_us,
        )

    @property
    def fanout_mult(self) -> float:
        return max(1.0, self.slice1 / float(FANOUT_TIER_SLICES))

    def switch_us(self, m: Machine) -> float:
        """Price Broadcast1 switch latency including fanout doubling when slice1 > 8."""
        if self.ops == 0 or self.flits == 0:
            return 0.0
        per_op = (
            m.broadcast1_start_us
            + self.flits * self.slice1 * self.fanout_mult * m.broadcast_tick_us
        )
        return self.ops * per_op

    def cost(self, m: Machine) -> float:
        """Return total latency combining base span, Broadcast1 switch traffic, and TRF padding."""
        return self.base_us + self.switch_us(m) + self.trf_pad_us


def strided_sram_to_dram_store(
    m: Machine,
    total_bytes: int,
    burst_bytes: int,
    active_slices: int = 128,
    *,
    aligned_256b: bool | None = None,
    repack_us: float = 0.0,
    static_us: float = 0.0,
) -> float:
    """Price sub-cacheline (<64 B), unaligned, and 256-B aligned sram->dram stores."""
    require_nonneg(total_bytes, burst_bytes - 1, active_slices - 1, repack_us, static_us)
    if total_bytes == 0:
        return 0.0
    rep = repack_us * (m.sync_us / 0.75)
    is_aligned = (
        burst_bytes >= 256 and burst_bytes % 256 == 0 if aligned_256b is None else aligned_256b
    )
    if is_aligned:
        sl_scale = m.slices_per_chip / min(m.slices_per_chip, active_slices)
        stream_us = (total_bytes / 1_048_576.0) * 1.35 * (1.40 / m.stream_tbps) * sl_scale
        return rep + max(static_us, m.store_launch_us, stream_us)
    bulk_us = store(m, total_bytes, max(64, burst_bytes), active_slices=active_slices)
    if burst_bytes >= 64:
        return rep + max(static_us, bulk_us)
    num_bursts = math.ceil(total_bytes / burst_bytes)
    slice_scale = max(1.0, 128.0 / active_slices)
    return rep + max(static_us, bulk_us, num_bursts * m.subburst_store_us * slice_scale)


def unaligned_dram_to_sram_read(
    m: Machine,
    total_bytes: int,
    burst_bytes: int,
    *,
    aligned_256b: bool | None = None,
    static_us: float = 0.0,
) -> float:
    """Price unaligned row-major HBM weight read amplification (~2x vs 256-B aligned)."""
    require_nonneg(total_bytes, burst_bytes - 1, static_us)
    if total_bytes == 0:
        return 0.0
    is_aligned = (burst_bytes % 256 == 0) if aligned_256b is None else aligned_256b
    base = (
        static_us * (1.005 / m.gather_tbps)
        if static_us > 0.0
        else total_bytes / (m.gather_tbps * 1e6)
    )
    return base if is_aligned else base * 2.0


def pe_dm_write_floor_us(m: Machine, bytes_per_pe: int) -> float:
    """Price per-PE DM write-port floor (64 B/cycle @ clock_ghz = 128 GB/s/PE)."""
    require_nonneg(bytes_per_pe)
    if bytes_per_pe == 0:
        return 0.0
    gbps = 64.0 * m.clock_ghz * (m.gather_tbps / 1.005)
    return bytes_per_pe / (gbps * 1000.0)


def binary_tail_pack_us(
    m: Machine,
    bulk_bytes: int,
    active_binary_tails: int,
    skipped_tail_checks: int = 0,
) -> float:
    """Price binary-power tail pack as bulk HBM copy plus CP/ClusterSync floor per tail."""
    require_nonneg(bulk_bytes, active_binary_tails, skipped_tail_checks)
    bulk_us = bulk_bytes / (m.stream_tbps * 1e6) if bulk_bytes > 0 else 0.0
    return bulk_us + (active_binary_tails * 2.1 + skipped_tail_checks * 0.55) * (m.sync_us / 0.75)


def hbm_leaf_linear(
    m: Machine,
    rows: int,
    k: int,
    n: int,
    *,
    dtype_bytes: int = 2,
) -> float:
    """Price one source-order serialized HBM-boundary linear leaf (act + wt + TU + store)."""
    require_nonneg(rows - 1, k - 1, n - 1, dtype_bytes - 1)
    act_b, wt_b, out_b = rows * k * dtype_bytes, k * n * dtype_bytes, rows * n * dtype_bytes
    wt_us = burst(m, wt_b, fanout=2)
    act_us = m.slice_tile_copy_us + act_b / (m.broadcast_load_tbps * 1e6)
    tu_us = m.tu_start_us + (rows * k * n) / (m.engines * m.macs_per_pe_us)
    st_us = m.rmw128_us + store(m, out_b, 256)
    return wt_us + act_us + tu_us + st_us + 2.0 * m.core_sync_us


def hbm_leaf_chain(
    m: Machine,
    rows: int,
    width: int,
    linears: Sequence[Sequence[int]],
    *,
    norms: int = 0,
    gated: int = 0,
    dtype_bytes: int = 2,
) -> float:
    """Price a source-order serialized HBM-boundary compute leaf chain."""
    require_nonneg(rows - 1, width - 1, norms, gated, dtype_bytes - 1)
    lins = sum(
        hbm_leaf_linear(m, rows, int(kn[0]), int(kn[1]), dtype_bytes=dtype_bytes) for kn in linears
    )
    elem_b = rows * width * dtype_bytes
    aux_one = gather(m, elem_b) + store(m, elem_b, 256) + m.tu_start_us + 2.0 * m.core_sync_us
    return lins + (norms + gated) * aux_one


def row_stage_us(m: Machine, nbytes: int, stage_burst: int, *, active_slices: int = 256) -> float:
    """Price direct 256B+ HBM row copy vs sub-256B DM-staged burst scatter."""
    require_nonneg(nbytes, stage_burst - 1, active_slices - 1)
    if nbytes == 0:
        return 0.0
    bw = nbytes / (m.stream_tbps * 1e6)
    if stage_burst >= 256:
        return max(m.store_launch_us, 0.80 * (2.0 / m.clock_ghz)) + bw
    sc = (256.0 / active_slices) * (1.40 / m.stream_tbps)
    return m.gather_start_us + bw + math.ceil(nbytes / stage_burst) * 0.00818 * sc


def xcluster_bcast_us(m: Machine, tile_bytes: int) -> float:
    """Price 1->2 cluster slice-repartitioning DM copy overhead during concurrent Broadcast<2>."""
    require_nonneg(tile_bytes)
    u = (0.40 + min(6.20, 8.80 * tile_bytes / 1_048_576.0)) * (1.40 / m.stream_tbps)
    return 0.0 if tile_bytes == 0 else u


def tdma_ring_us(dur_us: float, hbm_bytes: int, m: Machine) -> float:
    """Charge single-ring TDMA bandwidth sharing for overlapping HBM preload streams."""
    add = hbm_bytes / (m.stream_tbps * 1e6) if (dur_us > 0.0 and hbm_bytes > 0) else 0.0
    return max(0.0, dur_us) + add
