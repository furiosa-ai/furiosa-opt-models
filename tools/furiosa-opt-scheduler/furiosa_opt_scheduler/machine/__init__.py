"""Hierarchical RNGD physical hardware model, memory limits, and unit-safe time types."""

from __future__ import annotations

from dataclasses import dataclass, field

from .chip import (
    Chip,
    Cluster,
    Dma,
    Dpe,
    Hbm,
    MemoryContention,
    Pe,
    Sram,
    Switch,
    Te,
    TensorUnit,
    Ve,
)
from .compiler import Compiler
from .time import Duration, Interval, Overhead, Rate

__all__ = [
    "Chip", "Cluster", "Compiler", "Dma", "Dpe", "Duration", "Hbm",
    "Interconnect", "Interval", "Machine", "MemoryContention", "Overhead", "Pe", "Rate",
    "Sram", "Switch", "Te", "TensorUnit", "Ve",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class Machine:
    """Single-chip or multi-chip RNGD physical hardware model."""

    chips: int = 1
    chip: Chip = field(default_factory=lambda: Chip())
    interconnect: Interconnect = field(default_factory=lambda: Interconnect())
    background: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.background < min(self.interconnect.peak, self.chip.hbm.peak):
            raise ValueError("background bytes/s must be nonnegative and below PCIe and HBM peaks")

    @property
    def link_share(self) -> float:
        return 1 - self.background / self.interconnect.peak


@dataclass(frozen=True, slots=True)
class Interconnect:
    """Chip-to-chip PCIe interconnect."""

    rate: Rate = field(default_factory=lambda: Rate(45.9e9, 0.05))
    collective_scale: float = 0.70
    peak: float = 64e9
    sync: Overhead = field(default_factory=lambda: Overhead(Duration(15.0), Duration(1.5)))
    collective_hop: Overhead = field(default_factory=lambda: Overhead(Duration(5.0), Duration(0.5)))

    @property
    def collective_rate(self) -> Rate:
        return self.rate * self.collective_scale
