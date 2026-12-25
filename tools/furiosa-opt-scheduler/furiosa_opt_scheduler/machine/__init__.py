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


@dataclass(frozen=True, slots=True)
class Interconnect:
    """Chip-to-chip PCIe interconnect."""

    rate: Rate = field(default_factory=lambda: Rate(45.9e9, 0.05))
    peak: float = 64e9
    sync: Overhead = field(default_factory=lambda: Overhead(Duration(15.0), Duration(1.5)))
