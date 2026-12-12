"""Single-FIFO queue serialization, collective engine overlap, and runtime-if drain laws."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, assert_never

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine


class CollectiveEngine(StrEnum):
    """Hardware engine lowering cross-chip collectives relative to GEMM TDMA loads."""

    TDMA_SHARED_FIFO = "tdma_shared_fifo"
    PCIE_PDMA = "pcie_pdma"


@dataclass(frozen=True, slots=True)
class ChunkedSendCost:
    """Cost breakdown for a chunked per-direction PCIe send loop."""

    send_per_chunk_us: float
    loop_us: float
    prologue_us: float
    total_us: float
    pcie_bound: bool


@dataclass(frozen=True, slots=True)
class GatherFifoCost:
    """Single DmaCommandGather FIFO saturation cost inside a collective-in window."""

    fifo_sum_us: float
    exposed_us: float
    hoist_delay_us: float
    total_us: float
    saturated: bool


@dataclass(frozen=True, slots=True)
class BranchDrainCost:
    """Fixed-schedule runtime-if in-flight DMA drain cost gated by compiler capability."""

    drain_us: float
    cancelled_overlap_us: float
    total_us: float
    drained: bool


@dataclass(frozen=True, slots=True)
class CollectiveEngineCost:
    """Cross-chip collective plus GEMM overlap wall time by collective engine."""

    engine: CollectiveEngine
    wall_us: float
    barrier_us: float
    overlapped: bool


@dataclass(frozen=True, slots=True)
class ChunkedSendLoop:
    """Per-direction PCIe-out saturation and chunk-coalescing prologue penalty."""

    chunk_bytes: int
    chunks_per_layer: int
    main_chunk_us: float = 0.0
    coalesce_chunks: int = 1
    prologue_chunk_us: float | None = None
    layers: int = 1
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.chunk_bytes,
            self.chunks_per_layer - 1,
            self.main_chunk_us,
            self.coalesce_chunks - 1,
            self.layers - 1,
            self.base_us,
        )
        if self.prologue_chunk_us is not None:
            require_nonneg(self.prologue_chunk_us)

    def evaluate(self, m: Machine) -> ChunkedSendCost:
        """Price chunked PCIe send saturation, zero Main-hoist return, and coalescing prologue."""
        send_bytes_us = self.chunk_bytes / (m.pcie_send_dir_gbps * 1000.0)
        per_chunk_send = send_bytes_us + m.multi_chip_once_us
        pcie_bound = per_chunk_send >= self.main_chunk_us
        if self.coalesce_chunks == 1:
            prologue = 0.0
            loop_layer = self.chunks_per_layer * max(per_chunk_send, self.main_chunk_us)
        else:
            sync_groups = math.ceil(self.chunks_per_layer / self.coalesce_chunks)
            send_total = self.chunks_per_layer * send_bytes_us + sync_groups * m.multi_chip_once_us
            compute_total = self.chunks_per_layer * self.main_chunk_us
            p_chunk = (
                max(per_chunk_send, self.main_chunk_us)
                if self.prologue_chunk_us is None
                else self.prologue_chunk_us
            )
            prologue = (self.coalesce_chunks - 1) * p_chunk
            loop_layer = max(send_total, compute_total) + prologue
        loop_tot = self.layers * loop_layer
        return ChunkedSendCost(
            send_per_chunk_us=per_chunk_send,
            loop_us=loop_tot,
            prologue_us=self.layers * prologue,
            total_us=self.base_us + loop_tot,
            pcie_bound=pcie_bound,
        )

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class GatherFifoWindow:
    """Single DmaCommandGather FIFO sum inside a Main-idle collective-in window."""

    queued_us: Sequence[float]
    urgent_us: float
    window_tail_us: float
    hoisted_us: float = 0.0
    layers: int = 1
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            *self.queued_us,
            self.urgent_us,
            self.window_tail_us,
            self.hoisted_us,
            self.layers - 1,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> GatherFifoCost:
        """Sum all queued gathers on the single FIFO and expose delay past window_tail_us."""
        scale = 1.005 / m.gather_tbps
        ordered_sum = (sum(self.queued_us) + self.urgent_us) * scale
        hoisted_sum = ordered_sum + self.hoisted_us * scale
        tail = self.window_tail_us * scale
        ord_exp = max(0.0, ordered_sum - tail)
        hoi_exp = max(0.0, hoisted_sum - tail)
        delay = self.layers * (hoi_exp - ord_exp)
        exposed = self.layers * hoi_exp
        return GatherFifoCost(
            fifo_sum_us=hoisted_sum,
            exposed_us=exposed,
            hoist_delay_us=delay,
            total_us=self.base_us + exposed,
            saturated=hoisted_sum > tail,
        )

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class RuntimeIfDrain:
    """Fixed-schedule runtime-if DMA drain barrier tagged by compiler capability flag."""

    cross_branch_overlap_us: float
    branch_boundaries: int
    if_branch_drains_dma: bool = True
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(self.cross_branch_overlap_us, self.branch_boundaries, self.base_us)

    def evaluate(self, m: Machine) -> BranchDrainCost:
        """Cancel cross-branch overlap and add drain penalty when runtime-if drains DMAs."""
        if not self.if_branch_drains_dma:
            return BranchDrainCost(0.0, 0.0, self.base_us, False)
        drain = self.branch_boundaries * m.if_branch_dma_drain_us
        return BranchDrainCost(
            drain_us=drain,
            cancelled_overlap_us=self.cross_branch_overlap_us,
            total_us=self.base_us + drain + self.cross_branch_overlap_us,
            drained=True,
        )

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class CollectiveEngineOverlap:
    """TDMA shared-FIFO serialization vs separate PCIe-PDMA collective-GEMM overlap."""

    collective_us: float
    gemm_us: float
    engine: CollectiveEngine = CollectiveEngine.TDMA_SHARED_FIFO
    tiles: int = 1
    tile_prologue_us: float = 0.0
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.collective_us, self.gemm_us, self.tiles - 1, self.tile_prologue_us, self.base_us
        )

    def evaluate(self, m: Machine) -> CollectiveEngineCost:
        """Price collective-GEMM wall time; fine TDMA tiling adds MultiChipOnce barriers."""
        match self.engine:
            case CollectiveEngine.TDMA_SHARED_FIFO:
                bar = (self.tiles - 1) * (2.0 * m.multi_chip_once_us + self.tile_prologue_us)
                wall = self.collective_us + self.gemm_us + bar
                return CollectiveEngineCost(self.engine, self.base_us + wall, bar, False)
            case CollectiveEngine.PCIE_PDMA:
                bar = self.tiles * m.multi_chip_once_us
                wall = max(self.collective_us, self.gemm_us) + self.tile_prologue_us + bar
                ov = self.collective_us > 0.0 and self.gemm_us > 0.0
                return CollectiveEngineCost(self.engine, self.base_us + wall, bar, ov)
            case unreachable:
                assert_never(unreachable)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).wall_us


def pcie_dram_to_dram_gather_us(
    m: Machine, remote_bytes_per_chip: int, *, static_us: float = 0.0
) -> float:
    """Price 256-B aligned dram->dram PCIe gather over the upstream link."""
    require_nonneg(remote_bytes_per_chip, static_us)
    if remote_bytes_per_chip == 0:
        return 0.0
    return max(static_us, m.store_launch_us + remote_bytes_per_chip / (m.pcie_upstream_gbps * 1e3))


def pcie_allreduce_algorithm_us(
    m: Machine,
    wire_bytes_per_chip: int,
    *,
    algorithm: Literal["rs_ag", "recursive_doubling"] = "rs_ag",
    chips: int = 4,
) -> float:
    """Compare multi-chip BF16 ReduceScatter+AllGather vs FP32 recursive doubling."""
    require_nonneg(wire_bytes_per_chip, chips - 1)
    if wire_bytes_per_chip == 0 or chips < 2:
        return 0.0
    if algorithm == "rs_ag":
        wire = 2.0 * pcie_dram_to_dram_gather_us(m, wire_bytes_per_chip // 2)
        return wire + m.multi_chip_sync_us + m.multi_chip_once_us + m.core_sync_us
    if algorithm == "recursive_doubling":
        wire = (wire_bytes_per_chip / 1_048_576.0) * m.tdma_shuffle_us_per_mib
        return wire + 2.0 * m.multi_chip_sync_us + m.multi_chip_once_us
    assert_never(algorithm)


def slab_prefetch_hol_stall_us(
    m: Machine,
    prefetch_dma_us: float,
    chunks: int,
    block_input_dma_us: float,
    block_store_dma_us: float,
    contraction_us: float,
    interior_passes: int,
    *,
    base_us: float = 0.0,
) -> float:
    """Price in-order TDMA head-of-line blocking when a slab prefetch chunk delays block store."""
    require_nonneg(
        prefetch_dma_us,
        chunks - 1,
        block_input_dma_us,
        block_store_dma_us,
        contraction_us,
        interior_passes,
        base_us,
    )
    scale = 1.005 / m.gather_tbps
    queued = (prefetch_dma_us / chunks + block_input_dma_us + block_store_dma_us) * scale
    return base_us + interior_passes * chunks * max(0.0, queued - contraction_us)
