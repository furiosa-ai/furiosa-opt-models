"""Shared hardware-block work graph projected from schedule and compiler IRs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import ClassVar, Literal

from ..mapping import DpePrecision, Scalar
from .enums import (
    Allocation,
    ComputeUnit,
    Edge,
    Engine,
    HbmCliff,
    HbmDirection,
    LinkKind,
    Memory,
    MemorySpace,
    scale_count,
    scale_opt,
)

__all__ = [
    "Allocation",
    "ComputeUnit",
    "Dpe",
    "Edge",
    "Engine",
    "Graph",
    "Hbm",
    "HbmCliff",
    "HbmDirection",
    "Item",
    "Link",
    "LinkKind",
    "Memory",
    "MemorySpace",
    "Sram",
    "Switch",
    "Te",
    "Ve",
    "scale_count",
]


@dataclass(frozen=True, slots=True)
class Graph:
    """Common hardware-block work graph consumed by `cost` and `refine.diff`."""

    items: tuple[Item, ...]
    edges: tuple[Edge, ...]
    allocations: tuple[Allocation, ...] = ()


@dataclass(frozen=True, slots=True)
class Dpe:
    origin: str
    macs: int
    dtype: Scalar
    unit: ComputeUnit
    rows: int | None = None
    active_slices: int | None = None
    axes: tuple[str, ...] = field(default=(), compare=False)
    inter_slice: bool = False
    fetch: Switch | None = None
    uses_ve: bool | None = None

    @property
    def engine(self) -> Engine:
        return self.unit.engine

    @property
    def occupies_ve(self) -> bool:
        if self.uses_ve is not None:
            return self.uses_ve or self.inter_slice
        return self.inter_slice or self.dtype.dpe_precision is DpePrecision.FP8

    def scale(self, factor: float) -> Dpe:
        if factor == 1:
            return self
        m, r = scale_count(self.macs, factor), scale_opt(self.rows, factor)
        ft = self.fetch.scale(factor) if self.fetch is not None else None
        return replace(self, macs=m, rows=r, fetch=ft)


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
    commit_bytes: int = 0

    @property
    def engine(self) -> Engine:
        return self.unit.engine

    def scale(self, factor: float) -> Ve:
        if factor == 1:
            return self
        return replace(
            self,
            ops=scale_count(self.ops, factor),
            slice_ops=scale_opt(self.slice_ops, factor),
            commit_bytes=scale_count(self.commit_bytes, factor),
        )


@dataclass(frozen=True, slots=True)
class Te:
    origin: str
    bytes_count: int
    in_rows: int
    dtype: Scalar
    slice_bytes: int | None = None
    axes: tuple[str, ...] = field(default=(), compare=False)
    unit: ComputeUnit = ComputeUnit.MAIN

    @property
    def engine(self) -> Engine:
        return self.unit.engine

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
    cliff: HbmCliff = HbmCliff.NONE
    axes: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        assert self.channel in (Engine.TDMA, Engine.PDMA) and self.burst >= 1 and self.replicas >= 1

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
    fanout: int = 1
    axes: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        assert self.fanout >= 1

    @property
    def engine(self) -> Engine:
        if self.slice_bytes:
            if self.unit is not None:
                return self.unit.engine
            if self.active_slices is None:
                return Engine.SUB
        return Engine.TDMA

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
    slice1: int | None = None
    time0: int = 1

    def __post_init__(self) -> None:
        assert self.ring_size >= 1

    @property
    def engine(self) -> Engine:
        return self.unit.engine if self.unit is not None else Engine.TDMA

    def scale(self, factor: float) -> Switch:
        b, s = scale_count(self.bytes_count, factor), scale_opt(self.slice_bytes, factor)
        return self if factor == 1 else replace(self, bytes_count=b, slice_bytes=s)


@dataclass(frozen=True, slots=True)
class Link:
    origin: str
    bytes_count: int
    chips: int
    kind: LinkKind
    channel: Literal[Engine.TDMA, Engine.PDMA] = Engine.PDMA
    axes: tuple[str, ...] = field(default=(), compare=False)
    engine: ClassVar[Engine] = Engine.PCIE

    def __post_init__(self) -> None:
        assert self.chips >= 1 and self.channel in (Engine.TDMA, Engine.PDMA)

    def scale(self, factor: float) -> Link:
        b = scale_count(self.bytes_count, factor)
        return self if factor == 1 else replace(self, bytes_count=b)


Item = Dpe | Ve | Te | Hbm | Sram | Switch | Link
