"""Single-chip RNGD physical hierarchy from HBM and DMA down to tensor units."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .time import Duration, Overhead, Rate

__all__ = [
    "Chip",
    "Cluster",
    "Dma",
    "Dpe",
    "Hbm",
    "MemoryContention",
    "Pe",
    "Sram",
    "Switch",
    "Te",
    "TensorUnit",
    "Ve",
]


@dataclass(frozen=True, slots=True)
class Chip:
    """One RNGD chip composed from HBM, DMA, and clusters."""

    clock: float = 2.0e9
    hbm: Hbm = field(default_factory=lambda: Hbm())
    dma: Dma = field(default_factory=lambda: Dma())
    clusters: int = 2
    cluster: Cluster = field(default_factory=lambda: Cluster())

    @property
    def slices(self) -> int:
        return self.clusters * self.cluster.pes * self.cluster.pe.slices

    @property
    def dm(self) -> int:
        return self.slices * self.cluster.pe.sram.dm


@dataclass(frozen=True, slots=True)
class Cluster:
    """One cluster of PEs joined by an on-chip switch."""

    pes: int = 4
    switch: Switch = field(default_factory=lambda: Switch())
    pe: Pe = field(default_factory=lambda: Pe())


@dataclass(frozen=True, slots=True)
class Pe:
    """One processing element owning slices, code SRAM, data SRAM, and tensor units."""

    slices: int = 64
    code: int = 34 * 1024 * 1024
    instruction_size: int = 64
    sram: Sram = field(default_factory=lambda: Sram())
    tu: TensorUnit = field(default_factory=lambda: TensorUnit())


@dataclass(frozen=True, slots=True)
class TensorUnit:
    """Compute engines inside one processing element (`Main` / `Sub`)."""

    dpe: Dpe = field(default_factory=lambda: Dpe())
    ve: Ve = field(default_factory=lambda: Ve())
    te: Te = field(default_factory=lambda: Te())


@dataclass(frozen=True, slots=True)
class Dpe:
    """Dot-product engine physical rates and systolic array tile minimums."""

    fp8: Rate = field(default_factory=lambda: Rate(256e12, 0.03))
    bf16: Rate = field(default_factory=lambda: Rate(128e12, 0.03))
    peak_fp8: float = 256e12
    peak_bf16: float = 128e12
    launch: Overhead = field(default_factory=lambda: Overhead(Duration(0.6), Duration(0.05)))
    array_rows: int = 16
    array_cols: int = 32


@dataclass(frozen=True, slots=True)
class Ve:
    """Vector engine throughput, VRF slot cap, and reduction latency."""

    ops_per_cycle: int = 64
    vrf_slots: int = 2
    reduce_width: int = 4
    reduction_latency: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.8), Duration(0.1))
    )


@dataclass(frozen=True, slots=True)
class Te:
    """Transpose engine throughput and input-row capacity by element bit-width."""

    bytes_per_cycle: int = 8
    narrow_rows: int = 8
    wide_rows: int = 2

    def max_rows(self, elem_bits: int) -> int:
        """Returns input-row cap for one transpose pass at element bit-width `elem_bits`."""
        return self.narrow_rows if elem_bits <= 8 else self.wide_rows


@dataclass(frozen=True, slots=True)
class Sram:
    """Per-slice physical on-chip memory capacities."""

    dm: int = 512 * 1024
    trf: int = 64 * 1024
    vrf: int = 16 * 1024
    page: int = 32 * 1024


class MemoryContention(StrEnum):
    """HBM bus contention state for concurrent DMA traffic."""

    UNCONTENDED = "Uncontended"
    CONTENDED = "Contended"


@dataclass(frozen=True, slots=True)
class Hbm:
    """Off-chip HBM3 subsystem; peak pin bandwidth derives from physical clock, width, refresh."""

    clock: float = 2.6e9
    bus_width: int = 640
    refresh_fraction: float = 0.05
    sequential: Rate = field(default_factory=lambda: Rate(1.40e12, 0.05))
    gather: Rate = field(default_factory=lambda: Rate(1.18e12, 0.05))
    read_write: Rate = field(default_factory=lambda: Rate(0.67e12, 0.05))
    partial_burst_penalty: Overhead = field(
        default_factory=lambda: Overhead(Duration(17.5), Duration(2.0))
    )

    @property
    def peak(self) -> float:
        return self.clock * self.bus_width * (1.0 - self.refresh_fraction)


@dataclass(frozen=True, slots=True)
class Dma:
    """Tensor and PCIe DMA engine fixed overheads and command FIFO depth."""

    launch: Overhead = field(default_factory=lambda: Overhead(Duration(0.9), Duration(0.1)))
    sync: Overhead = field(default_factory=lambda: Overhead(Duration(1.2), Duration(0.1)))
    fifo_depth: int = 4


@dataclass(frozen=True, slots=True)
class Switch:
    """Intra-cluster on-chip switch fabric."""

    rate: Rate = field(default_factory=lambda: Rate(0.81e12, 0.05))
    hop_latency: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.00404), Duration(0.0005))
    )
