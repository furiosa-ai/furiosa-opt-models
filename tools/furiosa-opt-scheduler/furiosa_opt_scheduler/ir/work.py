"""Shared hardware-block work graph projected from schedule and compiler IRs."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import ClassVar, Literal

from .mapping import Scalar

__all__ = [
    "Allocation", "ComputeUnit", "Dpe", "Edge", "Engine", "Graph", "Hbm", "HbmDirection",
    "Item", "Link", "LinkKind", "MemorySpace", "Sram", "Switch", "Te", "Ve",
]  # fmt: skip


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
        if (space := MEMORY_SPACE_ALIASES.get(text.strip().lower())) is not None:
            return space
        raise ValueError(f"unknown memory space: {text!r}")


@dataclass(frozen=True, slots=True)
class Graph:
    """Common hardware-block work graph consumed by `cost` and `refine.diff`."""

    items: tuple[Item, ...]
    edges: tuple[Edge, ...]
    allocations: tuple[Allocation, ...] = ()


class HbmDirection(StrEnum):
    READ, WRITE, RW, GATHER = "Read", "Write", "Rw", "Gather"

    @property
    def is_write(self) -> bool:
        return self in (HbmDirection.WRITE, HbmDirection.RW)

    @classmethod
    def parse(cls, text: str) -> HbmDirection:
        if (direction := HBM_DIRECTION_ALIASES.get(text.strip().lower())) is not None:
            return direction
        raise ValueError(f"unknown HBM direction: {text!r}")


def scale_count(value: int, factor: float) -> int:
    """Scales an integer work volume by `factor`, preserving exact integer multiplication."""
    if factor in (1, 1.0) or value <= 0:
        return max(0, value)
    is_int = isinstance(factor, int) or (factor >= 1.0 and factor.is_integer())
    return value * int(factor) if is_int else max(1, math.ceil(value * factor))


@dataclass(frozen=True, slots=True)
class Dpe:
    origin: str
    macs: int
    dtype: Scalar
    unit: ComputeUnit
    rows: int | None = None
    active_slices: int | None = None

    @property
    def engine(self) -> Engine:
        return self.unit.engine

    def scale(self, factor: float) -> Dpe:
        if factor == 1:
            return self
        r = None if self.rows is None else scale_count(self.rows, factor)
        return replace(self, macs=scale_count(self.macs, factor), rows=r)


@dataclass(frozen=True, slots=True)
class Ve:
    origin: str
    ops: int
    vrf_slots: int
    unit: ComputeUnit
    inter_slice: bool = False
    slice_ops: int | None = None
    sfu_ops: int = 0
    reduce_stages: int = 0
    linear_stages: int = 1

    @property
    def engine(self) -> Engine:
        return self.unit.engine

    def scale(self, factor: float) -> Ve:
        if factor == 1:
            return self
        so = None if self.slice_ops is None else scale_count(self.slice_ops, factor)
        return replace(self, ops=scale_count(self.ops, factor), slice_ops=so)


@dataclass(frozen=True, slots=True)
class Te:
    origin: str
    bytes_count: int
    in_rows: int
    dtype: Scalar
    slice_bytes: int | None = None
    engine: ClassVar[Engine] = Engine.MAIN

    def scale(self, factor: float) -> Te:
        b, r = scale_count(self.bytes_count, factor), scale_count(self.in_rows, factor)
        sb = None if self.slice_bytes is None else scale_count(self.slice_bytes, factor)
        return self if factor == 1 else replace(self, bytes_count=b, in_rows=r, slice_bytes=sb)


@dataclass(frozen=True, slots=True)
class Hbm:
    origin: str
    bytes_count: int
    burst: int
    direction: HbmDirection
    channel: Literal[Engine.TDMA, Engine.PDMA]
    active_clusters: int | None = None
    active_pes: int | None = None
    active_slices: int | None = None
    replicas: int = 1
    stride: int | None = None
    requests: int | None = None

    def __post_init__(self) -> None:
        if self.channel not in (Engine.TDMA, Engine.PDMA) or self.burst < 1 or self.replicas < 1:
            raise ValueError(f"invalid HBM {self.channel!r} b={self.burst} r={self.replicas}")

    @property
    def engine(self) -> Engine:
        return self.channel

    def scale(self, factor: float) -> Hbm:
        if factor == 1:
            return self
        r = None if self.requests is None else scale_count(self.requests, factor)
        return replace(self, bytes_count=scale_count(self.bytes_count, factor), requests=r)


@dataclass(frozen=True, slots=True)
class Sram:
    origin: str
    bytes_count: int
    active_pes: int
    cross_cluster: bool
    active_slices: int | None = None
    burst: int = 256
    slice_bytes: int | None = None
    cross_pe: bool = False

    @property
    def engine(self) -> Engine:
        return Engine.SUB if self.slice_bytes and self.active_slices is None else Engine.TDMA

    def scale(self, factor: float) -> Sram:
        if factor == 1:
            return self
        s = None if self.slice_bytes is None else scale_count(self.slice_bytes, factor)
        return replace(self, bytes_count=scale_count(self.bytes_count, factor), slice_bytes=s)


@dataclass(frozen=True, slots=True)
class Switch:
    origin: str
    bytes_count: int
    ring_size: int
    config: str
    slice0: int | None = None
    slice_bytes: int | None = None
    engine: ClassVar[Engine] = Engine.TDMA

    def __post_init__(self) -> None:
        if self.ring_size < 1:
            raise ValueError(f"invalid Switch ring_size={self.ring_size}")

    def scale(self, factor: float) -> Switch:
        if factor == 1:
            return self
        s = None if self.slice_bytes is None else scale_count(self.slice_bytes, factor)
        return replace(self, bytes_count=scale_count(self.bytes_count, factor), slice_bytes=s)


@dataclass(frozen=True, slots=True)
class Link:
    origin: str
    bytes_count: int
    chips: int
    kind: LinkKind
    engine: ClassVar[Engine] = Engine.PCIE

    def __post_init__(self) -> None:
        if self.chips < 1:
            raise ValueError(f"invalid Link chips={self.chips}")

    def scale(self, factor: float) -> Link:
        b = scale_count(self.bytes_count, factor)
        return self if factor == 1 else replace(self, bytes_count=b)


Item = Dpe | Ve | Te | Hbm | Sram | Switch | Link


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


MEMORY_SPACE_ALIASES = {
    "dm": MemorySpace.DM, "sram": MemorySpace.DM, "trf": MemorySpace.TRF, "vrf": MemorySpace.VRF,
    "hbm": MemorySpace.HBM, "dram": MemorySpace.HBM, "spm": MemorySpace.SPM,
}  # fmt: skip
HBM_DIRECTION_ALIASES = {
    "read": HbmDirection.READ, "load": HbmDirection.READ, "gather": HbmDirection.GATHER,
    "write": HbmDirection.WRITE, "store": HbmDirection.WRITE, "scatter": HbmDirection.WRITE,
    "rw": HbmDirection.RW, "rmw": HbmDirection.RW, "readwrite": HbmDirection.RW,
    "read_write": HbmDirection.RW,
}  # fmt: skip
