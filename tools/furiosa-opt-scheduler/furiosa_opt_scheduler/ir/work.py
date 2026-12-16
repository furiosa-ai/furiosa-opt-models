"""Shared hardware-block work graph projected from schedule and compiler IRs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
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
        k = text.strip().lower()
        alt = {"sram": cls.DM, "dram": cls.HBM}
        if hit := alt.get(k) or next((m for m in cls if m.value.lower() == k), None):
            return hit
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
        k = text.strip().lower()
        alt = {"load": cls.READ, "store": cls.WRITE, "scatter": cls.WRITE, "rmw": cls.RW}
        rw = cls.RW if k in ("readwrite", "read_write") else None
        if hit := alt.get(k) or rw or next((m for m in cls if m.value.lower() == k), None):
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
    return None if value is None else scale_count(value, factor)


@dataclass(frozen=True, slots=True)
class Dpe:
    origin: str
    macs: int
    dtype: Scalar
    unit: ComputeUnit
    rows: int | None = None
    active_slices: int | None = None
    axes: tuple[str, ...] = field(default=(), compare=False)

    @property
    def engine(self) -> Engine:
        return self.unit.engine

    def scale(self, factor: float) -> Dpe:
        m, r = scale_count(self.macs, factor), scale_opt(self.rows, factor)
        return self if factor == 1 else replace(self, macs=m, rows=r)


@dataclass(frozen=True, slots=True)
class Ve:
    origin: str
    ops: int
    vrf_slots: int
    unit: ComputeUnit
    inter_slice: bool = False
    dtype: Scalar = Scalar.BF16
    slice_ops: int | None = None
    sfu_ops: int = 0
    reduce_stages: int = 0
    linear_stages: int = 1
    axes: tuple[str, ...] = field(default=(), compare=False)

    @property
    def engine(self) -> Engine:
        return self.unit.engine

    def scale(self, factor: float) -> Ve:
        o, so = scale_count(self.ops, factor), scale_opt(self.slice_ops, factor)
        return self if factor == 1 else replace(self, ops=o, slice_ops=so)


@dataclass(frozen=True, slots=True)
class Te:
    origin: str
    bytes_count: int
    in_rows: int
    dtype: Scalar
    slice_bytes: int | None = None
    axes: tuple[str, ...] = field(default=(), compare=False)
    engine: ClassVar[Engine] = Engine.MAIN

    def scale(self, factor: float) -> Te:
        b, r = scale_count(self.bytes_count, factor), scale_count(self.in_rows, factor)
        sb = scale_opt(self.slice_bytes, factor)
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
    axes: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        if self.channel not in (Engine.TDMA, Engine.PDMA) or self.burst < 1 or self.replicas < 1:
            raise ValueError(f"invalid HBM {self.channel!r} b={self.burst} r={self.replicas}")

    @property
    def engine(self) -> Engine:
        return self.channel

    def scale(self, factor: float) -> Hbm:
        b, r = scale_count(self.bytes_count, factor), scale_opt(self.requests, factor)
        return self if factor == 1 else replace(self, bytes_count=b, requests=r)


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
    unit: ComputeUnit | None = None
    axes: tuple[str, ...] = field(default=(), compare=False)

    @property
    def engine(self) -> Engine:
        return Engine.SUB if self.slice_bytes and self.active_slices is None else Engine.TDMA

    def scale(self, factor: float) -> Sram:
        b, s = scale_count(self.bytes_count, factor), scale_opt(self.slice_bytes, factor)
        return self if factor == 1 else replace(self, bytes_count=b, slice_bytes=s)


@dataclass(frozen=True, slots=True)
class Switch:
    origin: str
    bytes_count: int
    ring_size: int
    config: str
    slice0: int | None = None
    slice_bytes: int | None = None
    unit: ComputeUnit | None = None
    axes: tuple[str, ...] = field(default=(), compare=False)
    engine: ClassVar[Engine] = Engine.TDMA

    def __post_init__(self) -> None:
        if self.ring_size < 1:
            raise ValueError(f"invalid Switch ring_size={self.ring_size}")

    def scale(self, factor: float) -> Switch:
        b, s = scale_count(self.bytes_count, factor), scale_opt(self.slice_bytes, factor)
        return self if factor == 1 else replace(self, bytes_count=b, slice_bytes=s)


@dataclass(frozen=True, slots=True)
class Link:
    origin: str
    bytes_count: int
    chips: int
    kind: LinkKind
    axes: tuple[str, ...] = field(default=(), compare=False)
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
    slice_allocated: int = 0
