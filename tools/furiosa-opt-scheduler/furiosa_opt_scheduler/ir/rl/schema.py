"""Declarative Pydantic wire schemas and boundary enums for compiler `rlir-structure` JSON."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field

from ...result import Ok
from ..schedule.values import OpId
from ..schema import InputModel
from ..work import Allocation, Item, MemorySpace
from .loops import NonNegInt, RawLoopInfo, StrictIntField, UnsupportedCommand
from .work import RawWork

__all__ = [
    "RL_SCHEMA_PREFIX", "RawAddressEntry", "RawAddressRegion", "RawRlAddresses", "RawRlCommand",
    "RawRlDocument", "RawStaticOffset", "RlCommandKind", "RlContext", "RlSchema",
]  # fmt: skip

RL_SCHEMA_PREFIX = "rlir-structure/"


class RlSchema(StrEnum):
    """Supported `rlir-structure` wire schema identifiers."""

    V1 = "rlir-structure/v1"
    V2 = "rlir-structure/v2"


class RlContext(StrEnum):
    """Compiler execution contexts recognized in RLIR command dumps."""

    DMA, PCIE, MAIN, SUB, CORE, CONTROL = "dma", "pcie", "main", "sub", "core", "control"


class RlCommandKind(StrEnum):
    """Compiler command kinds projected onto hardware work items."""

    SYNC_DMA, GATHER, SCATTER = "SyncTensorDmaData", "DmaCommandGather", "DmaCommandScatter"
    DMA = "DmaCommand"
    CLUSTER_SYNC, CHIP_SYNC, LOOP = "ClusterSync", "ChipSync", "loop"


RlContextField = Annotated[RlContext | str, Field(union_mode="left_to_right")]
RlKindField = Annotated[RlCommandKind | str, Field(union_mode="left_to_right")]


class RawStaticOffset(InputModel):
    inner: StrictIntField | None = None


class RawAddressEntry(InputModel):
    static: RawStaticOffset | None = Field(default=None, alias="Static")
    inner: StrictIntField | None = None


class RawAddressRegion(InputModel):
    address_map: dict[str, RawAddressEntry | str | int | None] = Field(default_factory=dict)

    def max_offset(self) -> int:
        """Computes the maximum static address offset recorded in this region."""
        offsets = (
            entry.static.inner
            if isinstance(entry, RawAddressEntry) and entry.static is not None
            else entry.inner
            if isinstance(entry, RawAddressEntry)
            else None
            for entry in self.address_map.values()
        )
        return max((off for off in offsets if off is not None), default=0)


class RawRlAddresses(InputModel):
    sram: RawAddressRegion | None = None
    trf: RawAddressRegion | None = None
    vrf: RawAddressRegion | None = None
    spm: RawAddressRegion | None = None

    def allocations(self) -> tuple[Allocation, ...]:
        """Extracts peak static offsets and buffer counts per on-chip memory region."""
        regions = (
            ("sram", MemorySpace.DM, self.sram),
            ("trf", MemorySpace.TRF, self.trf),
            ("vrf", MemorySpace.VRF, self.vrf),
            ("spm", MemorySpace.SPM, self.spm),
        )
        return tuple(
            Allocation(origin, memory, region.max_offset(), len(region.address_map))
            for origin, memory, region in regions
            if region is not None and region.address_map
        )


class RawRlCommand(InputModel):
    context: RlContextField = ""
    kind: RlKindField = ""
    name: str = ""
    path: str = ""
    scope: str | None = None
    scopes: tuple[str, ...] = ()
    begin: int = 0
    end: int = 0
    inputs: tuple[int, ...] = ()
    outputs: tuple[int, ...] = ()
    work: RawWork | None = None
    loop_info: RawLoopInfo | None = None

    def scope_origin(self) -> str | None:
        """Returns innermost `"op:{id}"` scope tag from `scopes` or `scope`, if present."""
        raw = (*reversed(self.scopes), *((self.scope,) if self.scope else ()))
        parts = (p for entry in raw for p in reversed(entry.split("/")))
        return next((p for p in parts if p.startswith("op:") and p[3:].isdigit()), None)

    def op_id(self) -> OpId | None:
        """Returns canonical `OpId` from innermost `"op:{id}"` scope tag, if present."""
        orig = self.scope_origin()
        return OpId(int(orig[3:])) if orig is not None else None

    def project(self, chips: int) -> Item | UnsupportedCommand | None:
        """Projects typed `work` onto `work.Item`, failing closed when hardware work lacks it."""
        origin = self.scope_origin() or self.name or self.path
        cycles = max(0, self.end - self.begin)
        if self.work is not None:
            res = self.work.project(origin, chips)
            if isinstance(res, Ok):
                return res.value
            return UnsupportedCommand(origin, str(self.context), str(self.kind), res.error, cycles)
        match (self.context, self.kind):
            case (
                (
                    RlContext.DMA,
                    RlCommandKind.DMA
                    | RlCommandKind.GATHER
                    | RlCommandKind.SCATTER
                    | RlCommandKind.SYNC_DMA,
                )
                | (RlContext.PCIE, _)
                | (RlContext.CORE, RlCommandKind.CLUSTER_SYNC | RlCommandKind.CHIP_SYNC)
            ):
                return UnsupportedCommand(
                    origin,
                    str(self.context),
                    str(self.kind),
                    "missing typed work metadata",
                    cycles,
                )
            case (RlContext.MAIN | RlContext.SUB, kind) if kind != RlCommandKind.LOOP:
                return UnsupportedCommand(
                    origin,
                    str(self.context),
                    str(self.kind),
                    "missing typed work metadata",
                    cycles,
                )
            case _:
                return None


class RawRlDocument(InputModel):
    schema_id: RlSchema = Field(alias="schema")
    function: str | None = None
    chips: StrictIntField = 1
    tasks: StrictIntField | None = None
    pe_text: tuple[NonNegInt, ...] | None = Field(default=None, alias="pe_text_bytes")
    commands: tuple[RawRlCommand, ...]
    addresses: RawRlAddresses | None = None
