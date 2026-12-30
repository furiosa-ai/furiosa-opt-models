from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import ClassVar, Literal

from ...machine import Chip
from ...machine.chip import Drain
from ..mapping import DpePrecision, Scalar
from .enums import (
    Allocation,
    ComputeUnit,
    Engine,
    HbmCliff,
    HbmDirection,
    LinkKind,
    Memory,
    MemorySpace,
)

__all__ = [
    "Allocation",
    "ComputeUnit",
    "Dpe",
    "Engine",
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
]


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
    fetch_packets: int = 0
    read_bytes: int | None = None
    output: Scalar | None = None
    fetch_bytes: int = 0
    commit_bytes: int = 0
    drain: Drain = Drain()
    dwell: int = 1
    trf_rows_per_bank: int = 0
    trf_read_bytes: int = 64
    pe_mask: int = 0

    @property
    def trf_bank_conflict(self) -> bool:
        return self.trf_rows_per_bank > 4 and self.trf_read_bytes >= 64

    def mapped(self, chip: Chip, rows: int) -> Dpe:
        return replace(self.issued(chip, rows), rows=rows)

    def issued(self, chip: Chip, lanes: int) -> Dpe:
        """VISA already counts issued MACs; TrfMacRows measures fetch reuse, not tile height."""
        fetch, packets = self.fetch, 0
        if fetch and fetch.slice_bytes and fetch.slice0 and fetch.slice1:
            width = chip.cluster.switch.packet_bytes
            packets = (fetch.slice_bytes + width - 1) // width * fetch.slice0 * fetch.slice1
        reads = self.dtype.byte_size((self.macs + lanes - 1) // lanes)
        drain = self.drain
        if self.inter_slice and drain.ring == 1:
            dpe = chip.cluster.pe.tu.dpe
            wide = self.dtype.dpe_precision == DpePrecision.FP8
            ring = dpe.fp8_cols if wide else dpe.bf16_cols
            narrow = self.output is not Scalar.F32
            columns = (dpe.mac_rows // (2 if wide else 1)) if narrow else 2
            drain = Drain(ring, columns, max(1, lanes // columns), narrow, wide)
        return replace(self, fetch_packets=packets, read_bytes=reads, drain=drain)

    @property
    def engine(self) -> Engine:
        return self.unit.engine

    @property
    def occupies_ve(self) -> bool:
        if self.uses_ve is not None:
            return self.uses_ve or self.inter_slice
        return self.inter_slice or self.dtype.dpe_precision is DpePrecision.FP8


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
    linear_stages: int = 0
    axes: tuple[str, ...] = field(default=(), compare=False)
    commit_bytes: int = 0
    fetch_bytes: int = 0
    interleaved_owner: bool = False
    run: int | None = None
    registers: tuple[range, ...] = ()
    scratch: int | None = None
    packets: int | None = None
    route_first: bool = True
    dwell: int = 1
    owners: int = 1
    bank_saturated: bool = False
    pe_mask: int = 0

    def allocate(self, sizes: Iterable[int]) -> Ve:
        registers: list[range] = []
        start = 0
        for size in sizes:
            end = start + (size + 31) // 32
            registers.append(range(start, end))
            start = end
        return replace(self, registers=tuple(registers), scratch=start if start else None)

    @property
    def engine(self) -> Engine:
        return self.unit.engine


@dataclass(frozen=True, slots=True)
class Te:
    origin: str
    bytes_count: int
    in_rows: int
    dtype: Scalar
    slice_bytes: int | None = None
    axes: tuple[str, ...] = field(default=(), compare=False)
    unit: ComputeUnit = ComputeUnit.MAIN
    bank_saturated: bool = False
    pe_mask: int = 0

    @property
    def engine(self) -> Engine:
        return self.unit.engine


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
    lists: int = 0
    cliff: HbmCliff = HbmCliff.NONE
    axes: tuple[str, ...] = field(default=(), compare=False)
    pe_mask: int = 0

    def __post_init__(self) -> None:
        assert (
            self.channel in (Engine.TDMA, Engine.PDMA)
            and self.burst >= 1
            and self.replicas >= 1
            and self.lists >= 0
        )

    @property
    def engine(self) -> Engine:
        return self.channel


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
    pe_mask: int = 0
    target: MemorySpace | None = None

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
    target: MemorySpace | None = None
    active_slices: int | None = None

    def __post_init__(self) -> None:
        assert self.ring_size >= 1

    @property
    def engine(self) -> Engine:
        return self.unit.engine if self.unit is not None else Engine.TDMA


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


Item = Dpe | Ve | Te | Hbm | Sram | Switch | Link
