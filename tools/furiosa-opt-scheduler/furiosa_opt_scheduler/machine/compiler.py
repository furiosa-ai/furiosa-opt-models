"""Compiler snapshot debt separating pure hardware physics from compiler overhead."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .time import Duration, Overhead

if TYPE_CHECKING:
    from . import Machine

__all__ = ["DEFAULT_CODE_LIMIT", "Compiler"]

DEFAULT_CODE_LIMIT = 0x280000


@dataclass(frozen=True, slots=True)
class Compiler:
    """Compiler snapshot debt (`sram_reserve`, `extra_sync`, and single-task `code_limit`)."""

    rev: str = "ideal"
    sram_reserve: float = 0.0
    extra_sync: Overhead = field(default_factory=lambda: Overhead(Duration.ZERO, Duration.ZERO))
    code_limit: int = DEFAULT_CODE_LIMIT

    def __post_init__(self) -> None:
        if not (0.0 <= self.sram_reserve < 1.0):
            raise ValueError(f"sram_reserve must be in [0, 1): {self.sram_reserve!r}")
        if self.code_limit < 1:
            raise ValueError(f"code_limit must be positive: {self.code_limit!r}")

    @classmethod
    def ideal(cls) -> Compiler:
        return cls()

    def dm_limit(self, machine: Machine) -> int:
        return max(1, int(machine.chip.dm * (1.0 - self.sram_reserve)))

    def code_budget(self, machine: Machine) -> int:
        """Per-cluster single-task PERT code-size ceiling capped by physical PE code SRAM."""
        return min(self.code_limit, machine.chip.cluster.pe.code)
