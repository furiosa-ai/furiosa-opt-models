"""Decoder-layer micro-architecture laws: Sub-queue stalls, strided prefix stores, wide decode."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .link_laws import require_nonneg
from .spec import Machine

SUB_SERIAL_SCALE = 0.17
SUB_FREE_SCALE = 0.16
PREFIX_STRIDE_SCALE = 0.56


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
