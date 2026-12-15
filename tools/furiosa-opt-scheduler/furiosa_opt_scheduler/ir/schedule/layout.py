"""Device tensor layout models and re-exported mapping algebra."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from typing import Literal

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
from .method import (
    Broadcast01,
    Broadcast1,
    CustomBroadcast,
    Forwarding,
    InterTranspose,
    SliceSwitch,
    SwitchConfig,
    Transpose,
    TransposedBroadcast1,
)

__all__ = [
    "STRICT", "BaseTensor", "Broadcast", "Broadcast01", "Broadcast1", "CustomBroadcast",
    "DmTensor", "DpePrecision", "DpeTensor", "Forwarding", "HbmTensor", "InterTranspose",
    "Mapping", "MappingDoc", "Modulo", "Padding", "PaddingKind", "Pair", "Resize", "Scalar",
    "SliceSwitch", "SpmTensor", "Stride", "StrictModel", "SwitchConfig", "Symbol", "Tensor",
    "Transpose", "TransposedBroadcast1", "TrfTensor", "VrfTensor", "parse", "render",
    "rewrite_tile", "size",
]  # fmt: skip


class BaseTensor(StrictModel):
    """Common metadata, axis lookup, rescaling, and memory-residency rules for tensor layouts."""

    name: str
    scalar: Scalar
    chip: Mapping

    def fields(self) -> tuple[tuple[str, Mapping], ...]:
        """Returns `(field_name, mapping)` pairs owned by this tensor layout."""
        match self:
            case HbmTensor():
                return (("chip", self.chip), ("element", self.element))
            case DmTensor() | VrfTensor():
                return (
                    ("chip", self.chip), ("cluster", self.cluster),
                    ("slice", self.slice), ("element", self.element),
                )  # fmt: skip
            case SpmTensor():
                return (
                    ("chip", self.chip), ("cluster", self.cluster),
                    ("pe", self.pe), ("element", self.element),
                )  # fmt: skip
            case TrfTensor():
                return (
                    ("chip", self.chip), ("cluster", self.cluster), ("slice", self.slice),
                    ("lane", self.lane), ("element", self.element),
                )  # fmt: skip
            case DpeTensor():
                return (
                    ("chip", self.chip), ("cluster", self.cluster), ("slice", self.slice),
                    ("time", self.time), ("lane", self.lane), ("packet", self.packet),
                )  # fmt: skip
            case _:
                return (("chip", self.chip),)

    def axes(self) -> frozenset[str]:
        """Returns all symbolic axis names referenced anywhere in this tensor's mappings."""
        return frozenset(ax for _, m in self.fields() for ax in m.axes())

    def rescale(self, axis: str, old: int, new: int) -> Tensor:
        """Rescales mappings referencing `axis` or `Tile{old}` to `new`, preserving others."""
        if not isinstance(
            self, HbmTensor | DmTensor | SpmTensor | TrfTensor | VrfTensor | DpeTensor
        ):
            raise TypeError(f"unsupported tensor: {type(self).__name__}")
        pairs = self.fields()
        upd = {k: m.rescale(axis, old, new) for k, m in pairs}
        return self if all(upd[k] is m for k, m in pairs) else self.model_copy(update=upd)

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        """Evaluates per-slice byte footprint."""
        match self:
            case HbmTensor() | DmTensor() | SpmTensor() | VrfTensor():
                return self.scalar.byte_size(self.element.allocated(sizes))
            case TrfTensor():
                return self.scalar.byte_size(
                    self.lane.allocated(sizes) * self.element.allocated(sizes)
                )
            case DpeTensor():
                elems = (
                    self.time.allocated(sizes)
                    * self.lane.allocated(sizes)
                    * self.packet.allocated(sizes)
                )
                return self.scalar.byte_size(elems)
            case _:
                return 0

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        """Evaluates total byte footprint across chip, cluster, and slice dimensions."""
        match self:
            case HbmTensor():
                spatial = self.chip.allocated(sizes)
            case DmTensor() | TrfTensor() | VrfTensor() | DpeTensor():
                spatial = (
                    self.chip.allocated(sizes)
                    * self.cluster.allocated(sizes)
                    * self.slice.allocated(sizes)
                )
            case SpmTensor():
                spatial = (
                    self.chip.allocated(sizes)
                    * self.cluster.allocated(sizes)
                    * self.pe.allocated(sizes)
                )
            case _:
                spatial = 1
        return spatial * self.slice_size(sizes)

    def chip_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        """Evaluates per-chip byte footprint across cluster and slice dimensions."""
        return self.total_size(sizes) // max(1, self.chip.allocated(sizes))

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


class DmTensor(BaseTensor):
    """Exact mirror of `DmTensor<D, Chip, Cluster, Slice, Element>`."""

    kind: Literal["Dm"] = "Dm"
    cluster: Mapping
    slice: Mapping
    element: Mapping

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


class TrfTensor(BaseTensor):
    """Exact mirror of `TrfTensor<D, Chip, Cluster, Slice, Lane, Element>`."""

    kind: Literal["Trf"] = "Trf"
    cluster: Mapping
    slice: Mapping
    lane: Mapping
    element: Mapping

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
