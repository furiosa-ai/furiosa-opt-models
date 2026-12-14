"""Compiler snapshot debt separating pure hardware physics from compiler overhead."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .time import Duration, Overhead

if TYPE_CHECKING:
    from . import Machine

__all__ = ["Compiler"]


@dataclass(frozen=True, slots=True)
class Compiler:
    """Compiler snapshot debt (`sram_reserve` and `extra_sync`); ideal target has zero debt."""

    rev: str = "ideal"
    sram_reserve: float = 0.0
    extra_sync: Overhead = field(default_factory=lambda: Overhead(Duration.ZERO, Duration.ZERO))

    def __post_init__(self) -> None:
        if not (0.0 <= self.sram_reserve < 1.0):
            raise ValueError(f"sram_reserve must be in [0, 1): {self.sram_reserve!r}")

    @classmethod
    def ideal(cls) -> Compiler:
        return cls()

    def dm_limit(self, machine: Machine) -> int:
        return max(1, int(machine.chip.dm * (1.0 - self.sram_reserve)))
