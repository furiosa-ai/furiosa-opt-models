"""Hardware engine/memory enums, work-graph edges, allocations, and volume scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from ...result import Err, Ok, Result

__all__ = [
    "Allocation",
    "ComputeUnit",
    "Edge",
    "Engine",
    "HbmCliff",
    "HbmDirection",
    "LinkKind",
    "Memory",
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
    ALL_GATHER = "AllGather"


class MemorySpace(StrEnum):
    DM, TRF, VRF, HBM, SPM = "Dm", "Trf", "Vrf", "Hbm", "Spm"

    @classmethod
    def parse(cls, text: str) -> Result[MemorySpace, str]:
        k = text.strip().lower()
        alt = {"sram": cls.DM, "dram": cls.HBM}
        if hit := alt.get(k) or next((m for m in cls if m.value.lower() == k), None):
            return Ok(hit)
        return Err(f"unknown memory space: {text!r}")


class HbmCliff(StrEnum):
    """Physical HBM access cliff determined algebraically from source/destination mappings."""

    NONE, DOUBLE_PADDED, STRIDED_CHUNK, ORDER_MISMATCH = (
        "None",
        "DoublePadded",
        "StridedChunk",
        "OrderMismatch",
    )


class HbmDirection(StrEnum):
    READ, WRITE, RW, GATHER = "Read", "Write", "Rw", "Gather"

    @property
    def is_write(self) -> bool:
        return self in (HbmDirection.WRITE, HbmDirection.RW)

    @classmethod
    def parse(cls, text: str) -> Result[HbmDirection, str]:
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
            return Ok(hit)
        return Err(f"unknown HBM direction: {text!r}")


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


@dataclass(frozen=True, slots=True)
class Memory:
    """On-chip memory footprint across chip DM, per-slice DM, TRF, and VRF."""

    dm: int = 0
    slice_dm: int = 0
    trf: int = 0
    vrf: int = 0

    def combine(self, other: Memory) -> Memory:
        """Additive monoid combination across co-resident allocations."""
        return Memory(
            dm=self.dm + other.dm,
            slice_dm=self.slice_dm + other.slice_dm,
            trf=self.trf + other.trf,
            vrf=self.vrf + other.vrf,
        )

    def max(self, other: Memory) -> Memory:
        """Componentwise peak across sequential or disjoint lifetimes."""
        return Memory(
            dm=max(self.dm, other.dm),
            slice_dm=max(self.slice_dm, other.slice_dm),
            trf=max(self.trf, other.trf),
            vrf=max(self.vrf, other.vrf),
        )
