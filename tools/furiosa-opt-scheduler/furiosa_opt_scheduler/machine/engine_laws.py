"""Engine placement, micro-architecture floor, gather-hold, and single-wave residency laws."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal, NamedTuple

from .link_laws import assert_never, require_nonneg
from .spec import Machine


class TransferOp(str, Enum):
    BROADCAST1 = "Broadcast1"
    INTER_TRANSPOSE = "InterTranspose"
    CUSTOM_BROADCAST = "CustomBroadcast"
    LOCAL_TO_TRF = "LocalToTrf"
    COUNTED_STO_TRF = "CountedStoTrf"


class TransferEngine(str, Enum):
    MAIN = "Main"
    SUB = "Sub"


class EngineTransferCost(NamedTuple):
    engine: TransferEngine
    latency_us: float
    switch_bound: bool


class SwitchVsTdmaChoice(NamedTuple):
    prefer_switch: bool
    switch_us: float
    tdma_us: float
    reason: str


class GatherPlacementCost(NamedTuple):
    drain_us: float
    issuer_hold_us: float
    total_stall_us: float
    zero_dma_ahead: bool


class WaveResidencyChoice(NamedTuple):
    mode: Literal["single_wave_resident", "multi_tile_hbm"]
    waves: int
    single_wave_us: float
    multi_tile_us: float
    saved_us: float


def is_switch_bound_transfer(op: TransferOp) -> bool:
    """Return True when the transfer is ring-switch bound rather than local-engine bound."""
    match op:
        case TransferOp.BROADCAST1 | TransferOp.INTER_TRANSPOSE | TransferOp.CUSTOM_BROADCAST:
            return True
        case TransferOp.LOCAL_TO_TRF | TransferOp.COUNTED_STO_TRF:
            return False
        case unreachable:
            assert_never(unreachable)


def transfer_engine_us(
    m: Machine, op: TransferOp, main_base_us: float, *, engine: TransferEngine
) -> EngineTransferCost:
    """Price Main vs Sub transfer latency under switch-fabric parity and local ToTrf speedup."""
    require_nonneg(main_base_us)
    match op:
        case TransferOp.BROADCAST1 | TransferOp.INTER_TRANSPOSE | TransferOp.CUSTOM_BROADCAST:
            mult = m.sub_switch_parity if engine == TransferEngine.SUB else 1.0
            return EngineTransferCost(engine, main_base_us * mult, True)
        case TransferOp.LOCAL_TO_TRF:
            mult = m.local_to_trf_main_speedup if engine == TransferEngine.SUB else 1.0
            return EngineTransferCost(engine, main_base_us * mult, False)
        case TransferOp.COUNTED_STO_TRF:
            if engine == TransferEngine.MAIN:
                raise ValueError("CountedStoTrf is Sub-only on hardware")
            return EngineTransferCost(TransferEngine.SUB, main_base_us, False)
        case unreachable:
            assert_never(unreachable)


def switch_vs_tdma_choice(
    m: Machine,
    switch_us: float,
    payload_bytes: int,
    fanout: int,
    *,
    slice0: int = 1,
    fetch_bytes: int | None = None,
) -> SwitchVsTdmaChoice:
    """Broadcast1/InterTranspose beat TDMA only at slice0 == 1 and full 32 B flit fetches."""
    fb = m.flit_bytes if fetch_bytes is None else fetch_bytes
    require_nonneg(switch_us, payload_bytes, fanout - 1, slice0 - 1, fb - 1)
    if payload_bytes == 0:
        return SwitchVsTdmaChoice(True, switch_us, 0.0, "empty_payload")
    if fanout > 1:
        tdma_us = payload_bytes * (1.0 + m.burst_fanout_slope * (fanout - 1)) / (1e6 * m.burst_tbps)
        onchip_us = switch_us + m.gather_start_us + payload_bytes / (m.gather_tbps * 1e6)
    else:
        tdma_us = m.broadcast_load_start_us + payload_bytes / (m.sram_tdma_tbps * 1e6)
        onchip_us = switch_us
    if slice0 > 1:
        return SwitchVsTdmaChoice(False, onchip_us, tdma_us, "slice0_serialization")
    if fb < m.flit_bytes:
        return SwitchVsTdmaChoice(False, onchip_us, tdma_us, "sub_flit_fetch")
    if onchip_us <= tdma_us:
        return SwitchVsTdmaChoice(True, onchip_us, tdma_us, "switch_optimal")
    return SwitchVsTdmaChoice(False, onchip_us, tdma_us, "tdma_faster")


def te_f8_transpose_us(
    m: Machine, per_slice_bytes: int, *, in_rows: int = 8, tu_cmds: int = 0
) -> float:
    """Price 8-bit f8e4m3 TE transpose ceiling (max_in_rows = 8, 8 B/cycle per slice)."""
    require_nonneg(per_slice_bytes, tu_cmds)
    if in_rows < 1 or in_rows > m.te_f8_max_in_rows:
        raise ValueError(f"f8e4m3 TE in_rows ({in_rows}) must be in [1, {m.te_f8_max_in_rows}]")
    if per_slice_bytes == 0:
        return 0.0
    eff_bpc = m.te_f8_bytes_per_cycle * (in_rows / m.te_f8_max_in_rows)
    return tu_cmds * m.tu_start_us + per_slice_bytes / (eff_bpc * 1000.0)


def ve_i32_intra_reduce_us(
    m: Machine,
    per_slice_elems: int,
    *,
    lane_width: int = 4,
    steps: int = 1,
    setup_us_per_step: float = 0.0,
) -> float:
    """Price VE i32 intra-slice AddSat reduction under the 4-wide narrow-split ceiling."""
    require_nonneg(per_slice_elems, steps - 1, setup_us_per_step)
    if lane_width < 1 or lane_width > m.ve_i32_reduce_width:
        raise ValueError(
            f"i32 intra-slice reduce lane_width ({lane_width}) must be in "
            f"[1, {m.ve_i32_reduce_width}]"
        )
    if per_slice_elems == 0:
        return 0.0
    rate = m.main_values_ns * (lane_width / m.ve_i32_reduce_width)
    return steps * (per_slice_elems / (rate * 1000.0) + setup_us_per_step)


def dm_strided_transpose_us(
    m: Machine, nbytes: int, *, chunk_bytes: int = 256, cross_cluster: bool = False
) -> float:
    """Price strided DM->DM transpose (~0.25 TB/s at 256 B chunks vs HBM ~1.1 TB/s)."""
    require_nonneg(nbytes, chunk_bytes - 1)
    if nbytes == 0:
        return 0.0
    if cross_cluster:
        return m.broadcast_load_start_us + nbytes / (m.dm_crosscluster_tbps * 1e6) + m.sync_us
    tbps = m.dm_strided_256b_tbps * min(1.0, chunk_bytes / 256.0)
    return m.broadcast_load_start_us + nbytes / (tbps * 1e6)


def chunk_dma_us(m: Machine, nbytes: int, chunks: int, *, waves: int = 1) -> float:
    """Price chunked HBM DMA floor including per-chunk sequential TDMA launch latency."""
    require_nonneg(nbytes, chunks, waves - 1)
    if nbytes == 0 and chunks == 0:
        return 0.0
    fixed = waves * (2.0 * m.gather_start_us + m.store_launch_us)
    return (
        fixed
        + nbytes / (m.gather_tbps * 1e6)
        + chunks * (m.gather_start_us + 0.2 * m.store_launch_us)
    )


def slice_tdma_us(m: Machine, nbytes: int, slices: int, *, branches: int = 0) -> float:
    """Price slice-tiled TDMA with binary-split descriptors for non-power-of-2 widths."""
    require_nonneg(nbytes, slices - 1, branches)
    if nbytes == 0:
        return 0.0
    splits = int(slices).bit_count()
    desc_us = splits * (m.broadcast_load_start_us + m.sync_us)
    data_us = dm_strided_transpose_us(m, nbytes, chunk_bytes=256 if splits == 1 else 64)
    return data_us + desc_us + branches * (m.dm_prefix_ctrl_us + m.sync_us)


def gather_issuer_stall_us(
    m: Machine, queued_dma_us: float, *, active_compute_behind: bool = True
) -> GatherPlacementCost:
    """Price DmaCommandGather issuer-hold and DMA-queue drain under zero-DMA-ahead law."""
    require_nonneg(queued_dma_us)
    hold = m.gather_issuer_hold_us if (queued_dma_us > 0.0 or active_compute_behind) else 0.0
    clean = queued_dma_us == 0.0 and not active_compute_behind
    return GatherPlacementCost(queued_dma_us, hold, queued_dma_us + hold, clean)


def single_wave_residency_choice(
    m: Machine,
    rows: int,
    row_bytes: int,
    *,
    multi_tile_rows: int = 64,
    sync_count: int = 1,
    extra_multi_tile_us: float = 0.0,
) -> WaveResidencyChoice:
    """For R <= slices_per_chip (512), 1-row/slice single-wave DM beats HBM spill/re-read."""
    require_nonneg(rows - 1, row_bytes - 1, multi_tile_rows - 1, sync_count, extra_multi_tile_us)
    padded_rows = math.ceil(rows / multi_tile_rows) * multi_tile_rows
    rt_bytes = padded_rows * row_bytes
    store_us = max(rt_bytes / 1_048_576.0 * 1.35, m.store_launch_us)
    gather_us = m.gather_start_us + rt_bytes / (m.gather_tbps * 1e6)
    multi_us = store_us + gather_us + sync_count * m.sync_us + extra_multi_tile_us
    fits_dm = row_bytes <= m.sram_pages * m.sram_page_bytes
    if rows <= m.slices_per_chip and fits_dm:
        return WaveResidencyChoice("single_wave_resident", 1, 0.0, multi_us, multi_us)
    waves = max(2, math.ceil(rows / m.slices_per_chip))
    return WaveResidencyChoice("multi_tile_hbm", waves, multi_us, multi_us, 0.0)


@dataclass(frozen=True, slots=True)
class InterReduce:
    """Inter-slice reduction pricing separating intra-PE trees from cross-PE cluster sync."""

    ops: int
    slices: int

    def __post_init__(self) -> None:
        require_nonneg(self.ops, self.slices - 1)

    def cost(self, m: Machine) -> float:
        """Price inter-slice reduction hops; 1-slice reductions pay zero inter-slice sync."""
        if self.ops == 0 or self.slices <= 1:
            return 0.0
        pe_sl = m.slices_per_chip // m.engines
        if self.slices <= pe_sl:
            stages = math.ceil(math.log2(self.slices))
            return self.ops * (m.tu_start_us * 0.4 + stages * m.sync_us * 0.16)
        hops = math.ceil(math.log2(math.ceil(self.slices / pe_sl)))
        return self.ops * (m.core_sync_us + hops * m.sync_us * 0.56)


@dataclass(frozen=True, slots=True)
class QueueBreak:
    """TDMA queue-break barrier from interleaved DM->DM broadcasts and strided DM compaction."""

    bcast_breaks: int = 0
    strided_bytes: int = 0
    chunk_bytes: int = 64

    def __post_init__(self) -> None:
        require_nonneg(self.bcast_breaks, self.strided_bytes, self.chunk_bytes - 1)

    def cost(self, m: Machine) -> float:
        """Price TDMA sync barriers between gathers plus strided DM->DM compaction overhead."""
        b = self.bcast_breaks * (m.guarded_sync_us + m.core_sync_us)
        return b + dm_strided_transpose_us(m, self.strided_bytes, chunk_bytes=self.chunk_bytes)


@dataclass(frozen=True, slots=True)
class WideDecode:
    """Paged multi-trip decode pricing 2-buf overlap, 1-buf serialization, and meta hoist."""

    rows: int
    ctx: int
    kv_bytes: int
    row_tile: int = 16
    key_tile: int = 64
    q_dim: int = 2048
    buffering: int = 2
    hoisted_meta: bool = True
    layers: int = 1

    def __post_init__(self) -> None:
        require_nonneg(self.rows, self.ctx, self.kv_bytes, self.row_tile - 1, self.key_tile - 1)
        require_nonneg(self.q_dim - 1, self.buffering - 1, self.layers - 1)

    def cost(self, m: Machine) -> float:
        """Price wide paged decode across passes and trips, penalizing 1-buf and unhoisted meta."""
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
        return self.layers * (core + (0.0 if self.hoisted_meta else meta_u))
