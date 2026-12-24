"""Hierarchical RNGD physical hardware model, compiler debt, and unit-safe time types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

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
    "Calibration", "Chip", "Cluster", "Compiler", "Dma", "Dpe", "Duration", "Hbm",
    "Interconnect", "Interval", "Machine", "MemoryContention", "Overhead", "Pe", "Rate",
    "Sram", "Switch", "Te", "TensorUnit", "Ve",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class Machine:
    """Single-chip or multi-chip RNGD physical hardware model."""

    chips: int = 1
    chip: Chip = field(default_factory=lambda: Chip())
    interconnect: Interconnect = field(default_factory=lambda: Interconnect())
    calibrations: tuple[Calibration, ...] = ()

    def rates(self) -> tuple[Rate, ...]:
        """Calibratable physical rates in canonical order (HBM seq/gather/rw, DPE)."""
        hbm = self.chip.hbm
        dpe = self.chip.cluster.pe.tu.dpe
        return (hbm.sequential, hbm.gather, hbm.read_write, dpe.fp8, dpe.bf16)

    def rate_bounds(self) -> tuple[tuple[float, float], ...]:
        """Physical `(lower, upper)` bounds for each calibratable rate in `rates()` order."""
        hbm = self.chip.hbm
        dpe = self.chip.cluster.pe.tu.dpe
        hbm_peak = hbm.peak
        return (
            (0.1 * hbm_peak, hbm_peak),
            (0.1 * hbm_peak, hbm_peak),
            (0.1 * hbm_peak, hbm_peak),
            (0.1 * dpe.peak_fp8, dpe.peak_fp8),
            (0.1 * dpe.peak_bf16, dpe.peak_bf16),
        )

    def with_rates(self, nominals: Sequence[float]) -> Machine:
        """Returns a copy with updated nominal rates matching `rates()` order."""
        if len(nominals) != 5:
            raise ValueError(f"expected 5 rate nominals, got {len(nominals)}")
        sequential, gather, read_write, fp8, bf16 = nominals
        hbm = self.chip.hbm
        dpe = self.chip.cluster.pe.tu.dpe
        new_hbm = replace(
            hbm,
            sequential=replace(hbm.sequential, nominal=sequential),
            gather=replace(hbm.gather, nominal=gather),
            read_write=replace(hbm.read_write, nominal=read_write),
        )
        new_dpe = replace(
            dpe,
            fp8=replace(dpe.fp8, nominal=fp8),
            bf16=replace(dpe.bf16, nominal=bf16),
        )
        new_tu = replace(self.chip.cluster.pe.tu, dpe=new_dpe)
        new_pe = replace(self.chip.cluster.pe, tu=new_tu)
        new_cluster = replace(self.chip.cluster, pe=new_pe)
        return replace(self, chip=replace(self.chip, hbm=new_hbm, cluster=new_cluster))


@dataclass(frozen=True, slots=True)
class Interconnect:
    """Chip-to-chip PCIe interconnect."""

    rate: Rate = field(default_factory=lambda: Rate(45.9e9, 0.05))
    peak: float = 64e9
    sync: Overhead = field(default_factory=lambda: Overhead(Duration(15.0), Duration(1.5)))


@dataclass(frozen=True, slots=True)
class Calibration:
    """Device microbenchmark provenance attached to a calibrated rate or overhead."""

    source: str
    clock: float
    chips: int
    samples: int
