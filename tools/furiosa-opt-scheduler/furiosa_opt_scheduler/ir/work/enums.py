"""Hardware engine/memory enums, work-graph edges, allocations, and volume scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "Allocation",
    "ComputeUnit",
    "Edge",
    "Engine",
    "HbmDirection",
    "LinkKind",
    "MemorySpace",
    "scale_count",
    "scale_opt",
]


class Engine(StrEnum):
    MAIN, SUB, TDMA, PDMA, PCIE = "Main", "Sub", "Tdma", "Pdma", "Pcie"


class ComputeUnit(StrEnum):
    MAIN, SUB = "Main", "Sub"

    @property
    def engine(self) -> Engine:
        return Engine.MAIN if self is ComputeUnit.MAIN else Engine.SUB


class LinkKind(StrEnum):
    PCIE, SWITCH, CHIP_SYNC = "Pcie", "Switch", "ChipSync"


class MemorySpace(StrEnum):
    DM, TRF, VRF, HBM, SPM = "Dm", "Trf", "Vrf", "Hbm", "Spm"

    @classmethod
    def parse(cls, text: str) -> MemorySpace:
        k = text.strip().lower()
        alt = {"sram": cls.DM, "dram": cls.HBM}
        if hit := alt.get(k) or next((m for m in cls if m.value.lower() == k), None):
            return hit
        raise ValueError(f"unknown memory space: {text!r}")


class HbmDirection(StrEnum):
    READ, WRITE, RW, GATHER = "Read", "Write", "Rw", "Gather"

    @property
    def is_write(self) -> bool:
        return self in (HbmDirection.WRITE, HbmDirection.RW)

    @classmethod
    def parse(cls, text: str) -> HbmDirection:
        k = text.strip().lower()
        alt = {
            "load": cls.READ,
            "store": cls.WRITE,
            "scatter": cls.WRITE,
            "rmw": cls.RW,
            "readwrite": cls.RW,
            "read_write": cls.RW,
        }
        if hit := alt.get(k) or next((m for m in cls if m.value.lower() == k), None):
            return hit
        raise ValueError(f"unknown HBM direction: {text!r}")


def scale_count(value: int, factor: float) -> int:
    """Scales an integer work volume by `factor`, preserving exact integer multiplication."""
    if value <= 0 or factor <= 0.0:
        return 0
    if isinstance(factor, int) or (factor >= 1.0 and factor.is_integer()):
        return value * int(factor)
    raw, near = value * factor, round(value * factor)
    return max(1, near if abs(raw - near) <= 1e-9 * max(1.0, abs(raw)) else math.ceil(raw))


def scale_opt(value: int | None, factor: float) -> int | None:
    """Scales an optional integer work volume by `factor`."""
    return None if value is None else scale_count(value, factor)


@dataclass(frozen=True, slots=True)
class Edge:
    source: str
    target: str
    reason: str


@dataclass(frozen=True, slots=True)
class Allocation:
    origin: str
    memory: MemorySpace
    allocated: int
    live: int
    axes: tuple[str, ...] = ()
    slice_allocated: int = 0
