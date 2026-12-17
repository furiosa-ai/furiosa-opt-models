"""Nameless canonical device tensor layouts (`Hbm | Dm | Spm | Trf | Vrf | Dpe`)."""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping as PyMapping
from typing import Annotated, Literal, Protocol, Self, runtime_checkable

from pydantic import BeforeValidator, Field

from ..mapping import Mapping, MappingNode, Scalar
from ..mapping import render as render_mapping
from ..mapping.nodes import RawDict
from ..schema import StrictModel

__all__ = [
    "DeviceTensor",
    "Dm",
    "Dpe",
    "Hbm",
    "Spm",
    "Trf",
    "UnscaledTensor",
    "Vrf",
    "unwrap_tagged",
]


@runtime_checkable
class RawSeq(Protocol):
    def __iter__(self) -> Iterator[object]: ...


def unwrap_tagged(value: object, *, freeze_lists: bool = True) -> object:
    """Normalizes externally-tagged `{Tag: body}` objects and optionally freezes lists."""
    unwrapped = MappingNode.unwrap(value)
    if not freeze_lists or not isinstance(unwrapped, RawDict):
        return unwrapped

    def freeze(node: object) -> object:
        if isinstance(node, RawDict):
            return {str(k): freeze(v) for k, v in node.items()}
        if isinstance(node, RawSeq) and not isinstance(node, str | bytes):
            return tuple(freeze(x) for x in node)
        return node

    return freeze(unwrapped)


class DeviceTensor(StrictModel):
    """Nameless base for structured device tensor layouts keyed externally by `ValId`."""

    scalar: Scalar
    chip: Mapping

    def fields(self) -> tuple[tuple[str, Mapping], ...]:
        match self:
            case Hbm():
                return (("chip", self.chip), ("element", self.element))
            case Dm() | Vrf():
                return (
                    ("chip", self.chip), ("cluster", self.cluster),
                    ("slice", self.slice), ("element", self.element),
                )  # fmt: skip
            case Spm():
                return (
                    ("chip", self.chip), ("cluster", self.cluster),
                    ("pe", self.pe), ("element", self.element),
                )  # fmt: skip
            case Trf():
                return (
                    ("chip", self.chip), ("cluster", self.cluster), ("slice", self.slice),
                    ("lane", self.lane), ("element", self.element),
                )  # fmt: skip
            case Dpe():
                return (
                    ("chip", self.chip), ("cluster", self.cluster), ("slice", self.slice),
                    ("time", self.time), ("lane", self.lane), ("packet", self.packet),
                )  # fmt: skip
            case _:
                return (("chip", self.chip),)

    def axes(self) -> frozenset[str]:
        return frozenset(ax for _, m in self.fields() for ax in m.axes())

    def axis_sizes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for _, m in self.fields():
            for sym, sz in m.axis_sizes().items():
                out[sym] = max(out.get(sym, 0), sz)
        return out

    def rescale(self, axis: str, old: int, new: int) -> Self:
        pairs = self.fields()
        upd = {k: m.rescale(axis, old, new) for k, m in pairs}
        return self if all(upd[k] is m for k, m in pairs) else self.model_copy(update=upd)

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        match self:
            case Hbm() | Dm() | Spm() | Vrf():
                return self.scalar.byte_size(self.element.allocated(sizes))
            case Trf():
                return self.scalar.byte_size(
                    self.lane.allocated(sizes) * self.element.allocated(sizes)
                )
            case Dpe():
                elems = (
                    self.time.allocated(sizes)
                    * self.lane.allocated(sizes)
                    * self.packet.allocated(sizes)
                )
                return self.scalar.byte_size(elems)
            case _:
                return 0

    def per_chip_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        match self:
            case Hbm():
                spatial = 1
            case Dm():
                spatial = self.cluster.logical(sizes) * self.slice.logical(sizes)
            case Trf() | Vrf() | Dpe():
                spatial = self.cluster.allocated(sizes) * self.slice.allocated(sizes)
            case Spm():
                spatial = self.cluster.allocated(sizes) * self.pe.allocated(sizes)
            case _:
                spatial = 1
        return spatial * self.slice_size(sizes)

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.chip.allocated(sizes) * self.per_chip_size(sizes)

    def format_rust(self) -> str:
        """Formats this tensor layout in Rust `XxxTensor<...>` type syntax."""
        args = ", ".join((self.scalar.value, *(render_mapping(m) for _, m in self.fields())))
        return f"{type(self).__name__}Tensor<{args}>"


class Hbm(DeviceTensor):
    """Exact mirror of `HbmTensor<D, Chip, Element>`."""

    kind: Literal["Hbm"] = "Hbm"
    element: Mapping


class Dm(DeviceTensor):
    """Exact mirror of `DmTensor<D, Chip, Cluster, Slice, Element>`."""

    kind: Literal["Dm"] = "Dm"
    cluster: Mapping
    slice: Mapping
    element: Mapping


class Spm(DeviceTensor):
    """Exact mirror of `SpmTensor<D, Chip, Cluster, Pe, Element>`."""

    kind: Literal["Spm"] = "Spm"
    cluster: Mapping
    pe: Mapping
    element: Mapping


class Trf(DeviceTensor):
    """Exact mirror of `TrfTensor<D, Chip, Cluster, Slice, Lane, Element>`."""

    kind: Literal["Trf"] = "Trf"
    cluster: Mapping
    slice: Mapping
    lane: Mapping
    element: Mapping


class Vrf(DeviceTensor):
    """Exact mirror of `VrfTensor<D, Chip, Cluster, Slice, Element>`."""

    kind: Literal["Vrf"] = "Vrf"
    cluster: Mapping
    slice: Mapping
    element: Mapping


class Dpe(DeviceTensor):
    """Exact mirror of `DpeTensor<D, Chip, Cluster, Slice, Time, Lane, Packet>`."""

    kind: Literal["Dpe"] = "Dpe"
    cluster: Mapping
    slice: Mapping
    time: Mapping
    lane: Mapping
    packet: Mapping


UnscaledTensor = Annotated[
    Hbm | Dm | Spm | Trf | Vrf | Dpe,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]

for model in (Hbm, Dm, Spm, Trf, Vrf, Dpe):
    model.model_rebuild()
