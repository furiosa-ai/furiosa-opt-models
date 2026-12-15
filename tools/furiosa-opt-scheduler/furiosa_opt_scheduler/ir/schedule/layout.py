"""Device tensor layout models and re-exported mapping algebra."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from typing import Literal

from pydantic import Field

from ..mapping import (
    STRICT,
    Broadcast,
    DpePrecision,
    Mapping,
    MappingDoc,
    Modulo,
    Padding,
    PaddingKind,
    Pair,
    Resize,
    Scalar,
    StrictModel,
    Stride,
    Symbol,
    parse,
    render,
    size,
)
from ..work import MemorySpace

__all__ = [
    "STRICT", "BaseTensor", "Broadcast", "Broadcast01", "Broadcast1", "CustomBroadcast",
    "DmTensor", "DpePrecision", "DpeTensor", "Forwarding", "HbmTensor", "InterTranspose",
    "Mapping", "MappingDoc", "Modulo", "Padding", "PaddingKind", "Pair", "Resize", "Scalar",
    "SpmTensor", "Stride", "StrictModel", "SwitchConfig", "Symbol", "Tensor", "Transpose",
    "TransposedBroadcast1", "TrfTensor", "VrfTensor", "parse", "render", "rewrite_tile", "size",
]  # fmt: skip


class Forwarding(StrictModel):
    kind: Literal["Forwarding"] = "Forwarding"


class SliceSwitch(StrictModel):
    slice1: int = Field(ge=1)
    slice0: int = Field(ge=1)


class Broadcast01(SliceSwitch):
    kind: Literal["Broadcast01"] = "Broadcast01"
    time0: int = Field(ge=1)


class Broadcast1(SliceSwitch):
    kind: Literal["Broadcast1"] = "Broadcast1"


class Transpose(SliceSwitch):
    kind: Literal["Transpose"] = "Transpose"


class InterTranspose(SliceSwitch):
    kind: Literal["InterTranspose"] = "InterTranspose"
    time0: int = Field(ge=1)


class CustomBroadcast(StrictModel):
    kind: Literal["CustomBroadcast"] = "CustomBroadcast"
    ring_size: int = Field(ge=2)


class TransposedBroadcast1(SliceSwitch):
    kind: Literal["TransposedBroadcast1"] = "TransposedBroadcast1"


SwitchConfig = (
    Forwarding | Broadcast01 | Broadcast1 | Transpose
    | InterTranspose | CustomBroadcast | TransposedBroadcast1
)  # fmt: skip


class BaseTensor(StrictModel):
    """Common metadata and memory-residency rules shared by tensor layout variants."""

    name: str
    scalar: Scalar
    chip: Mapping

    def legal_memories(
        self, *, dma_only: bool = False, indirect: bool = False, pure_io: bool = False
    ) -> tuple[MemorySpace, ...]:
        """Determines permitted memory residency options for an operation outputting this tensor."""
        return (
            (MemorySpace.HBM,)
            if (dma_only or indirect or pure_io)
            else (MemorySpace.DM, MemorySpace.HBM)
        )


class HbmTensor(BaseTensor):
    """Exact mirror of `HbmTensor<D, Chip, Element>`."""

    kind: Literal["Hbm"] = "Hbm"
    element: Mapping

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.scalar.byte_size(size(self.element, sizes))

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return size(self.chip, sizes) * self.slice_size(sizes)


class DmTensor(BaseTensor):
    """Exact mirror of `DmTensor<D, Chip, Cluster, Slice, Element>`."""

    kind: Literal["Dm"] = "Dm"
    cluster: Mapping
    slice: Mapping
    element: Mapping

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.scalar.byte_size(size(self.element, sizes))

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return (
            size(self.chip, sizes)
            * size(self.cluster, sizes)
            * size(self.slice, sizes)
            * self.slice_size(sizes)
        )

    def legal_memories(
        self, *, dma_only: bool = False, indirect: bool = False, pure_io: bool = False
    ) -> tuple[MemorySpace, ...]:
        if dma_only:
            return (MemorySpace.DM,) if not indirect else (MemorySpace.HBM,)
        return (MemorySpace.HBM,) if (indirect or pure_io) else (MemorySpace.DM, MemorySpace.HBM)


class SpmTensor(BaseTensor):
    """Exact mirror of `SpmTensor<D, Chip, Cluster, Pe, Element>`."""

    kind: Literal["Spm"] = "Spm"
    cluster: Mapping
    pe: Mapping
    element: Mapping

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.scalar.byte_size(size(self.element, sizes))

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return (
            size(self.chip, sizes)
            * size(self.cluster, sizes)
            * size(self.pe, sizes)
            * self.slice_size(sizes)
        )


class TrfTensor(BaseTensor):
    """Exact mirror of `TrfTensor<D, Chip, Cluster, Slice, Lane, Element>`."""

    kind: Literal["Trf"] = "Trf"
    cluster: Mapping
    slice: Mapping
    lane: Mapping
    element: Mapping

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.scalar.byte_size(size(self.lane, sizes) * size(self.element, sizes))

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return (
            size(self.chip, sizes)
            * size(self.cluster, sizes)
            * size(self.slice, sizes)
            * self.slice_size(sizes)
        )

    def legal_memories(
        self, *, dma_only: bool = False, indirect: bool = False, pure_io: bool = False
    ) -> tuple[MemorySpace, ...]:
        return (MemorySpace.TRF,)


class VrfTensor(BaseTensor):
    """Exact mirror of `VrfTensor<D, Chip, Cluster, Slice, Element>`."""

    kind: Literal["Vrf"] = "Vrf"
    cluster: Mapping
    slice: Mapping
    element: Mapping

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.scalar.byte_size(size(self.element, sizes))

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return (
            size(self.chip, sizes)
            * size(self.cluster, sizes)
            * size(self.slice, sizes)
            * self.slice_size(sizes)
        )

    def legal_memories(
        self, *, dma_only: bool = False, indirect: bool = False, pure_io: bool = False
    ) -> tuple[MemorySpace, ...]:
        return (MemorySpace.VRF,)


class DpeTensor(BaseTensor):
    """Exact mirror of `DpeTensor<D, Chip, Cluster, Slice, Time, Lane, Packet>`."""

    kind: Literal["Dpe"] = "Dpe"
    cluster: Mapping
    slice: Mapping
    time: Mapping
    lane: Mapping
    packet: Mapping

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        elems = size(self.time, sizes) * size(self.lane, sizes) * size(self.packet, sizes)
        return self.scalar.byte_size(elems)

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        c, cl, sl = size(self.chip, sizes), size(self.cluster, sizes), size(self.slice, sizes)
        return c * cl * sl * self.slice_size(sizes)


Tensor = HbmTensor | DmTensor | SpmTensor | TrfTensor | VrfTensor | DpeTensor


def rewrite_tile(text: str, tile: int, base_tile: int | None = None) -> str:
    """Rewrites `{tile}` and whole-token `Tile{base_tile}` occurrences to `tile`."""
    out = text.replace("{tile}", str(tile))
    if not base_tile or base_tile == tile:
        return out
    needle, repl, parts, pos = f"Tile{base_tile}", f"Tile{tile}", list[str](), 0
    while (hit := out.find(needle, pos)) >= 0:
        end = hit + len(needle)
        ok_l = hit == 0 or not (out[hit - 1].isalnum() or out[hit - 1] == "_")
        ok_r = end == len(out) or not (out[end].isalnum() or out[end] == "_")
        parts.append(out[pos:hit] + repl if ok_l and ok_r else out[pos:end])
        pos = end
    return "".join((*parts, out[pos:]))


for model in (HbmTensor, DmTensor, SpmTensor, TrfTensor, VrfTensor, DpeTensor):
    model.model_rebuild()
