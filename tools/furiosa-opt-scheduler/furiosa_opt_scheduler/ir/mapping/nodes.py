"""Mapping AST node models delegating extent and rescale operations to `algebra`."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from enum import StrEnum
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import BeforeValidator, Field, RootModel

from ..schema import StrictModel
from . import algebra

__all__ = [
    "At", "Broadcast", "Mapping", "MappingDoc", "MappingLeaf", "MappingNode", "Modulo",
    "Padding", "PaddingKind", "Pair", "Resize", "Shift", "Stride", "Symbol", "UnaryMapping",
    "size",
]  # fmt: skip


class PaddingKind(StrEnum):
    BOTTOM, ZERO, TOP = "Bottom", "Zero", "Top"


@runtime_checkable
class RawDict(Protocol):
    def __len__(self) -> int: ...
    def __contains__(self, key: object) -> bool: ...
    def items(self) -> Iterable[tuple[object, object]]: ...


class MappingNode(StrictModel):
    """Shared base providing extent algebra, axis lookup, rescaling, and tag normalization."""

    def active_size(self) -> int:
        return max(self.allocated(), 1)

    def axes(self) -> frozenset[str]:
        return frozenset()

    def axis_sizes(self) -> dict[str, int]:
        """Collects `{symbol: size}` for every sized `Symbol` node in this mapping."""
        return algebra.axis_sizes(self)

    def allocated(self, sizes: PyMapping[str, int] | None = None) -> int:
        """Evaluates padded physical allocation extent."""
        return algebra.allocated(self, sizes)

    def logical(self, sizes: PyMapping[str, int] | None = None) -> int:
        """Evaluates unpadded logical element count, recombining `(X / n, X % n)`."""
        return algebra.logical(self, sizes)

    def trips(self, sizes: PyMapping[str, int] | None = None) -> int:
        """Evaluates ceil-divided loop trip multiplicity."""
        return algebra.trips(self, sizes)

    def rescale(self, axis: str, old: int, new: int) -> Mapping:
        """Rewrites references to `axis` to extent `new`, preserving other axes."""
        return algebra.rescale(self, axis, old, new)

    @staticmethod
    def unwrap(value: object) -> object:
        """Normalizes externally-tagged `{Tag: body}` mappings into `{kind: Tag, **body}`."""
        if isinstance(value, MappingNode):
            return value
        if not isinstance(value, RawDict) or "kind" in value or len(value) != 1:
            return value
        tag, body = next(iter(value.items()))
        if not isinstance(tag, str) or not isinstance(body, RawDict):
            return value
        out = {str(k): v for k, v in body.items()}
        if tag == "Padding":
            pk = out.pop("padding_kind", None) or out.pop("kind", None) or PaddingKind.TOP
            out["padding_kind"] = PaddingKind(pk) if isinstance(pk, str) else pk
        return {"kind": tag, **out}


class Symbol(MappingNode):
    kind: Literal["Symbol"] = "Symbol"
    symbol: str
    size: int = Field(default=0, ge=0)

    def axes(self) -> frozenset[str]:
        return frozenset({self.symbol})


class UnaryMapping(MappingNode):
    inner: Mapping

    def axes(self) -> frozenset[str]:
        return self.inner.axes()


class Stride(UnaryMapping):
    kind: Literal["Stride"] = "Stride"
    stride: int = Field(ge=1)


class Modulo(UnaryMapping):
    kind: Literal["Modulo"] = "Modulo"
    modulo: int = Field(ge=1)


class Resize(UnaryMapping):
    kind: Literal["Resize"] = "Resize"
    resize: int = Field(ge=1)


class Padding(UnaryMapping):
    kind: Literal["Padding"] = "Padding"
    padding: int = Field(ge=1)
    padding_kind: PaddingKind = PaddingKind.TOP

    def active_size(self) -> int:
        return self.inner.active_size()


class Pair(MappingNode):
    kind: Literal["Pair"] = "Pair"
    left: Mapping
    right: Mapping

    def active_size(self) -> int:
        return self.left.active_size() * self.right.active_size()

    def axes(self) -> frozenset[str]:
        return self.left.axes() | self.right.axes()


class Broadcast(MappingNode):
    kind: Literal["Broadcast"] = "Broadcast"
    size: int = Field(ge=1)


class At(MappingNode):
    kind: Literal["At"] = "At"
    index: int


class Shift(MappingNode):
    kind: Literal["Shift"] = "Shift"
    axis: Mapping
    offset: int

    def axes(self) -> frozenset[str]:
        return self.axis.axes()


MappingLeaf = Symbol | Stride | Modulo | Resize | Padding | Pair | Broadcast | At | Shift
Mapping = Annotated[MappingLeaf, Field(discriminator="kind"), BeforeValidator(MappingNode.unwrap)]


class MappingDoc(RootModel[Mapping]):
    """Pydantic boundary decoding internally- or externally-tagged `Mapping` payloads."""


def size(mapping: Mapping, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates total mapped element extent (delegates to `mapping.allocated`)."""
    return mapping.allocated(sizes)


for model in (UnaryMapping, Stride, Modulo, Resize, Padding, Pair, Shift, MappingDoc):
    model.model_rebuild()
