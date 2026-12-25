from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import Machine
CODE_REGION_BYTES = 2_621_440
DEFAULT_DM_PPN_SUBUNITS = 2
__all__ = ["Compiler"]


@dataclass(frozen=True, slots=True)
class Compiler:
    sram_reserve: float = 0.125
    dm_ppn_subunits: int = DEFAULT_DM_PPN_SUBUNITS
    enforce_ppn: bool = True
    code_region_bytes: int = CODE_REGION_BYTES

    def __post_init__(self) -> None:
        if not (0.0 <= self.sram_reserve < 1.0):
            raise ValueError(f"sram_reserve must be in [0, 1): {self.sram_reserve!r}")
        if self.dm_ppn_subunits < 1:
            raise ValueError(f"dm_ppn_subunits must be positive: {self.dm_ppn_subunits!r}")
        if self.code_region_bytes < 1:
            raise ValueError("code region must be positive")

    def dm_limit(self, machine: Machine) -> int:
        return max(0, int(machine.chip.dm * (1.0 - self.sram_reserve)))

    def slice_dm_limit(self, machine: Machine) -> int:
        return max(0, int(machine.chip.cluster.pe.sram.dm * (1.0 - self.sram_reserve)))

    def ppn_bytes(self, machine: Machine) -> int:
        """Chip-wide DM page size in bytes (`slices * page`), validated positive."""
        slices = machine.chip.slices
        page = machine.chip.cluster.pe.sram.page
        if slices < 1 or page < 1:
            raise ValueError(f"DM page geometry must be positive: slices={slices}, page={page}")
        return slices * page

    def ppn_limit(self, machine: Machine) -> int:
        """DM page-granularity capacity in PPN subunits (`(dm_limit // ppn_bytes) * subunits`)."""
        return (self.dm_limit(machine) // self.ppn_bytes(machine)) * self.dm_ppn_subunits
