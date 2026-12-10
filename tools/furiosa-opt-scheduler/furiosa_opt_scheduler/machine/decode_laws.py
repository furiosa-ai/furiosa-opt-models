"""Decoder-layer micro-architecture laws: Sub-queue stalls, strided prefix stores, wide decode."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from .link_laws import require_nonneg
from .spec import Machine

SUB_SERIAL_SCALE = 0.17
SUB_FREE_SCALE = 0.16
PREFIX_STRIDE_SCALE = 0.56


class DmSpillCost(NamedTuple):
    live_bytes: int
    limit_bytes: int
    overflow_bytes: int
    fits: bool
    spill_us: float


class ChunkTileCost(NamedTuple):
    chunks: int
    pad_rows: int
    tail_us: float
    drain_us: float
    spill_us: float
    total_us: float


class ChunkPenalty(NamedTuple):
    spill_us: float
    drain_us: float


class PrefillWindowCost(NamedTuple):
    active_windows: int
    single_us: float
    multi_us: float
    merge_us: float
    saved_us: float
    prefer_multi: bool


class DmCastPassCost(NamedTuple):
    launch_us: float
    work_us: float
    per_site_us: float
    total_us: float
    prefer_fused: bool


def dm_spill_cost(m: Machine, live_bytes: int, *, active_slices: int = 512) -> DmSpillCost:
    """Price HBM evict/reload spill when stationary per-slice DM exceeds m.dm_slice_bytes."""
    require_nonneg(live_bytes, active_slices - 1)
    lim = m.dm_slice_bytes
    ovf = max(0, live_bytes - lim)
    if ovf == 0:
        return DmSpillCost(live_bytes, lim, 0, True, 0.0)
    sb = ovf * active_slices
    spill_u = sb / (m.burst_tbps * 1e6) + m.gather_start_us + sb / (m.gather_tbps * 1e6)
    return DmSpillCost(live_bytes, lim, ovf, False, spill_u)


def chunk_tile_cost(
    m: Machine,
    rows: int,
    chunk_rows: int,
    row_us: float,
    *,
    slice_row_bytes: int = 0,
    active_slices: int = 512,
) -> ChunkTileCost:
    """Price fixed-chunk tail waste, rolled-loop drain, and stationary DM working-set spill."""
    require_nonneg(rows, chunk_rows - 1, row_us, slice_row_bytes, active_slices - 1)
    if rows == 0:
        return ChunkTileCost(0, 0, 0.0, 0.0, 0.0, 0.0)
    chunks = max(1, math.ceil(rows / chunk_rows))
    pad_r = chunks * chunk_rows - rows
    tail_u = pad_r * row_us
    drain_u = (chunks - 1) * m.loop_barrier_drain_us
    spill_u = dm_spill_cost(m, chunk_rows * slice_row_bytes, active_slices=active_slices).spill_us
    return ChunkTileCost(
        chunks, pad_r, tail_u, drain_u, spill_u, rows * row_us + tail_u + drain_u + spill_u
    )


def stationary_chunk_penalties(
    m: Machine,
    stat: str,
    groups: int,
    eff_rows: int,
    m_waves: int,
    nl: int,
    nt: int,
    asl: int,
) -> ChunkPenalty:
    """Compute stationary DM spill (>64 KiB/slice) and small-chunk rolled-loop drain."""
    if groups > 1 or stat != "wei":
        return ChunkPenalty(0.0, 0.0)
    spill_u = 0.0
    if eff_rows >= 512:
        live_b = 3 * math.ceil((eff_rows * (nl / max(1, nt)) * 4.0) / max(1, asl))
        spill_u = dm_spill_cost(m, live_b, active_slices=max(1, asl)).spill_us
    drain_u = (m_waves - 1) * m.loop_barrier_drain_us if (eff_rows <= 64 and m_waves >= 4) else 0.0
    return ChunkPenalty(spill_u, drain_u)


def prefill_window_cost(
    m: Machine,
    rows: int,
    q_dim: int,
    ctx: int,
    kv_bytes: int,
    *,
    window_size: int = 512,
    q_chunk: int = 256,
) -> PrefillWindowCost:
    """Price causal prefill single-window vs multi-window shared-KV online-softmax crossover."""
    require_nonneg(rows, q_dim, ctx, kv_bytes, window_size - 1, q_chunk - 1)
    wins = max(1, math.ceil(ctx / window_size)) if ctx > 0 else 1
    if wins <= 1 or rows == 0 or q_dim == 0:
        return PrefillWindowCost(wins, 0.0, 0.0, 0.0, 0.0, False)
    q_chunks = max(1, math.ceil(rows / q_chunk))
    q_tiles = max(2, math.ceil(rows / 32))
    eff_kv = kv_bytes if kv_bytes > 0 else ctx * max(256, q_dim // 4) * 2
    win_u = m.gather_start_us + (eff_kv / wins) / (m.gather_tbps * 1e6)
    per_sl = max(1, math.ceil((q_chunk * q_dim) / m.slices_per_chip))
    merge_step = (per_sl * 5) / (1000.0 * m.main_values_ns) + 3.0 * m.tu_start_us + 2.0 * m.sync_us
    if wins == 2:
        masked_pen = max(1, q_chunks // 2) * (merge_step + 4.0 * m.broadcast1_start_us)
        merge_u = q_chunks * merge_step + masked_pen
        single_u = 0.0
        multi_u = merge_u
        return PrefillWindowCost(wins, single_u, multi_u, merge_u, 0.0, False)
    prefix_wins = wins - 2
    single_u = q_tiles * prefix_wins * win_u
    shared_gather = q_chunks * prefix_wins * win_u
    merge_u = q_chunks * (wins - 1) * merge_step
    multi_u = shared_gather + merge_u
    saved_u = max(0.0, single_u - multi_u)
    return PrefillWindowCost(wins, single_u, multi_u, merge_u, saved_u, multi_u < single_u)


def dm_cast_pass_us(
    m: Machine,
    rows: int,
    cols: int,
    *,
    fused_epilogue: bool = False,
    min_prefix_rows: int = 128,
    sites: int = 1,
    base_us: float = 0.0,
) -> DmCastPassCost:
    """Price standalone DM f32->bf16 prefix cast pass vs zero-tax fused producer epilogue."""
    require_nonneg(rows, cols, min_prefix_rows - 1, sites - 1, base_us)
    if fused_epilogue or rows == 0 or cols == 0:
        return DmCastPassCost(0.0, 0.0, 0.0, base_us, False)
    launch_u = m.if_branch_dma_drain_us + m.core_sync_us + 4.0 * m.dm_prefix_ctrl_us
    ve_u = (max(rows, min_prefix_rows) * cols) / (m.slices_per_chip * 1000.0 * m.main_values_ns)
    ctrl_u = (rows / 64.0) * (m.micro_tile_loop_overhead_us + m.dm_prefix_ctrl_us)
    work_u = ve_u + ctrl_u
    site_u = launch_u + work_u
    return DmCastPassCost(launch_u, work_u, site_u, base_us + sites * site_u, True)


@dataclass(frozen=True, slots=True)
class SubQueue:
    """In-order Sub-queue serialization when vector ops precede Main VRF/TRF fetches."""

    serial_ops: int = 0
    free_ops: int = 0

    def __post_init__(self) -> None:
        require_nonneg(self.serial_ops, self.free_ops)

    def stall_us(self, m: Machine) -> float:
        """Main stall added by Sub vector ops serialized ahead of VRF/TRF fetches."""
        return self.serial_ops * (m.tu_start_us * SUB_SERIAL_SCALE)

    def saved_us(self, m: Machine) -> float:
        """Exposed Main time hidden by Sub ops paired with VRF/TRF-free Main ops."""
        return self.free_ops * (m.tu_start_us * SUB_FREE_SCALE)


@dataclass(frozen=True, slots=True)
class PrefixStore:
    """Strided prefix-store penalty when per-row slice width falls below 256 B."""

    rows: int
    row_bytes: int
    slice_bytes: int

    def __post_init__(self) -> None:
        require_nonneg(self.rows, self.row_bytes, self.slice_bytes - 1)

    def cost(self, m: Machine) -> float:
        """Price contiguous (>=256 B/row/slice) vs strided (<256 B) prefix HBM store."""
        if self.rows == 0 or self.row_bytes == 0:
            return 0.0
        contig = max(m.store_launch_us, (self.rows * self.row_bytes) / (m.stream_tbps * 1e6))
        if self.slice_bytes >= 256:
            return contig
        stride = 256.0 / self.slice_bytes
        return contig + self.rows * stride * m.dm_prefix_ctrl_us * PREFIX_STRIDE_SCALE


@dataclass(frozen=True, slots=True)
class WideDecode:
    """Paged multi-trip decode pricing buffering, metadata hoist, and seam SRAM pressure."""

    rows: int
    ctx: int
    kv_bytes: int
    row_tile: int = 16
    key_tile: int = 64
    q_dim: int = 2048
    buffering: int = 2
    hoisted_meta: bool = True
    layers: int = 1
    hoist_pages: int = 0
    seam_pages: int = 0

    def __post_init__(self) -> None:
        require_nonneg(self.rows, self.ctx, self.kv_bytes, self.row_tile - 1, self.key_tile - 1)
        require_nonneg(
            self.q_dim - 1, self.buffering - 1, self.layers - 1, self.hoist_pages, self.seam_pages
        )

    def seam_spill_us(self, m: Machine) -> float:
        """Price HBM spill/reload penalty when hoisted decode + sibling seam exceeds SRAM."""
        if self.seam_pages == 0:
            return 0.0
        decode_pages = self.buffering * 4 + 2 + self.hoist_pages
        overflow = max(0, decode_pages + self.seam_pages - m.sram_pages)
        if overflow == 0:
            return 0.0
        spill_bytes = overflow * m.sram_page_bytes * m.slices_per_chip
        evict_us = spill_bytes / (m.burst_tbps * 1e6)
        reload_us = m.gather_start_us + spill_bytes / (m.gather_tbps * 1e6)
        return self.layers * (evict_us + reload_us)

    def cost(self, m: Machine) -> float:
        """Price wide paged decode across passes, trips, metadata hoist, and seam SRAM spills."""
        if self.rows == 0 or self.ctx == 0:
            return 0.0
        passes = max(1, math.ceil(self.rows / self.row_tile))
        trip_tok = self.key_tile * (32 if self.row_tile <= 16 else 16)
        trips = max(1, math.ceil(self.ctx / trip_tok))
        gather_u = m.gather_start_us + self.kv_bytes / (m.gather_tbps * 1e6)
        elems = passes * trips * trip_tok * self.row_tile * max(1, self.q_dim // 256)
        mac_u = (elems * 512) / (m.macs_per_pe_us * m.engines)
        sc_psl = max(1, math.ceil(elems / m.slices_per_chip))
        ve_u = passes * trips * (3.0 * m.tu_start_us + 2.0 * m.broadcast1_start_us)
        attend_u = mac_u + ve_u + sc_psl * 6.0 / (1000.0 * m.main_values_ns)
        if self.buffering <= 1:
            mem_u = passes * (2.0 * m.tu_start_us + self.key_tile / 16.0 * m.sync_us)
            core = gather_u + attend_u + mem_u
        else:
            merge_u = passes * (trips - 1) * (2.0 * m.tu_start_us + m.sync_us)
            core = max(gather_u, attend_u) + min(gather_u, attend_u) / (passes * trips) + merge_u
        meta_u = passes * (m.store_launch_us + m.sync_us + 5.0 * m.tu_start_us + m.core_sync_us)
        return self.layers * (core + (0.0 if self.hoisted_meta else meta_u)) + self.seam_spill_us(m)
