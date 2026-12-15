"""Compiler snapshot debt separating pure hardware physics from compiler overhead."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .time import Duration, Overhead

if TYPE_CHECKING:
    from . import Machine

__all__ = [
    "DEFAULT_BRANCH_DISPATCH",
    "DEFAULT_CODE_LIMIT",
    "DEFAULT_DM_PPN_BYTES",
    "DEFAULT_DM_PPN_SUBUNITS",
    "Compiler",
]

DEFAULT_CODE_LIMIT = 0x280000
DEFAULT_DM_PPN_BYTES = 16 * 1024 * 1024
DEFAULT_DM_PPN_SUBUNITS = 2
DEFAULT_BRANCH_DISPATCH = Overhead(Duration(1.75), Duration(0.25))


@dataclass(frozen=True, slots=True)
class Compiler:
    """Compiler snapshot debt (`sram_reserve`, `extra_sync`, `branch_dispatch`, `code_limit`)."""

    rev: str = "ideal"
    sram_reserve: float = 0.0
    extra_sync: Overhead = field(default_factory=lambda: Overhead(Duration.ZERO, Duration.ZERO))
    code_limit: int = DEFAULT_CODE_LIMIT
    dm_ppn_bytes: int = DEFAULT_DM_PPN_BYTES
    dm_ppn_subunits: int = DEFAULT_DM_PPN_SUBUNITS
    enforce_ppn: bool = False
    branch_dispatch: Overhead = field(default_factory=lambda: DEFAULT_BRANCH_DISPATCH)

    def __post_init__(self) -> None:
        if not (0.0 <= self.sram_reserve < 1.0):
            raise ValueError(f"sram_reserve must be in [0, 1): {self.sram_reserve!r}")
        if self.code_limit < 1:
            raise ValueError(f"code_limit must be positive: {self.code_limit!r}")
        if self.dm_ppn_bytes < 1:
            raise ValueError(f"dm_ppn_bytes must be positive: {self.dm_ppn_bytes!r}")
        if self.dm_ppn_subunits < 1:
            raise ValueError(f"dm_ppn_subunits must be positive: {self.dm_ppn_subunits!r}")

    @classmethod
    def ideal(cls) -> Compiler:
        return cls()

    def dm_limit(self, machine: Machine) -> int:
        return max(1, int(machine.chip.dm * (1.0 - self.sram_reserve)))

    def slice_dm_limit(self, machine: Machine) -> int:
        """Per-slice DM byte capacity after reserving `sram_reserve` headroom."""
        return max(1, int(machine.chip.cluster.pe.sram.dm * (1.0 - self.sram_reserve)))

    def ppn_limit(self, machine: Machine) -> int:
        """DM page-granularity capacity in PPN subunits (`(dm_limit // ppn_bytes) * subunits`)."""
        return (self.dm_limit(machine) // self.dm_ppn_bytes) * self.dm_ppn_subunits

    def code_budget(self, machine: Machine) -> int:
        """Per-cluster single-task PERT code-size ceiling capped by physical PE code SRAM."""
        return min(self.code_limit, machine.chip.cluster.pe.code)
