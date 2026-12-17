"""Canonical SSA value types, typed op parameters, loop indices, and operands."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal, NewType

from pydantic import BeforeValidator, Field

from ..mapping.nodes import Mapping, Symbol
from ..schema import StrictModel
from .method import ExecMethod
from .tensors import DeviceTensor, Dm, Dpe, Hbm, Spm, Trf, UnscaledTensor, Vrf, unwrap_tagged

__all__ = [
    "OP_TAG_PREFIX", "Arg", "AxisParam", "DeviceTensor", "Dm", "Dpe", "End", "Hbm", "Idx",
    "IntParam", "Loop", "LoopIndex", "MappingParam", "MethodField", "NonNegOpId", "NonNegValId",
    "OpId", "OpName", "Opaque", "Param", "Scaled", "Spm", "Start", "TensorParam", "Trf",
    "UnscaledTensor", "Val", "ValId", "ValueType", "Violation", "Vrf", "extract_op_tag",
    "op_tag", "parse_op_id", "render_value_type", "unwrap_tagged",
]  # fmt: skip

ValId = NewType("ValId", int)
OpId = NewType("OpId", int)
NonNegValId = Annotated[ValId, Field(ge=0)]
NonNegOpId = Annotated[OpId, Field(ge=0)]
OP_TAG_PREFIX = "op:"


class OpName(StrEnum):
    """Canonical scheduler-recognized `Op.op` names."""

    TRANSFER = "Transfer"
    CONTRACT = "Contract"


def op_tag(op_id: OpId | int) -> str:
    """Formats a canonical `"op:{id}"` provenance scope tag."""
    return f"{OP_TAG_PREFIX}{int(op_id)}"


def parse_op_id(origin: str) -> OpId | None:
    """Extracts `OpId` from a canonical `"op:{id}"` scope tag, or `None` if absent."""
    if origin.startswith(OP_TAG_PREFIX):
        suffix = origin[len(OP_TAG_PREFIX) :]
        if suffix.isdigit():
            return OpId(int(suffix))
    return None


def extract_op_tag(tokens: Iterable[str]) -> str | None:
    """Returns the first valid `"op:{id}"` scope tag from `tokens`, or `None`."""
    return next((tok for tok in tokens if parse_op_id(tok) is not None), None)


@dataclass(frozen=True, slots=True)
class Violation:
    """Failed schedule validation or rewrite precondition."""

    rule: str
    reason: str


class Scaled(StrictModel):
    """Quantized value pairing structured `data` and `scale` device layouts."""

    kind: Literal["Scaled"] = "Scaled"
    data: UnscaledTensor
    scale: UnscaledTensor

    def axes(self) -> frozenset[str]:
        return self.data.axes() | self.scale.axes()

    def axis_sizes(self) -> dict[str, int]:
        out = self.data.axis_sizes()
        for sym, sz in self.scale.axis_sizes().items():
            out[sym] = max(out.get(sym, 0), sz)
        return out

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.data.slice_size(sizes) + self.scale.slice_size(sizes)

    def per_chip_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.data.per_chip_size(sizes) + self.scale.per_chip_size(sizes)

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.data.total_size(sizes) + self.scale.total_size(sizes)

    def rescale(self, axis: str, old: int, new: int) -> Scaled:
        data_new = self.data.rescale(axis, old, new)
        scale_new = self.scale.rescale(axis, old, new)
        if data_new is self.data and scale_new is self.scale:
            return self
        return Scaled(data=data_new, scale=scale_new)

    def format_rust(self) -> str:
        return f"Scaled<{self.data.format_rust()}, {self.scale.format_rust()}, Fp8Block>"


class Opaque(StrictModel):
    """Opaque host/model handle (for example a weight tree) passed unchanged through ops."""

    kind: Literal["Opaque"] = "Opaque"
    rust_type: str = Field(min_length=1)

    def axes(self) -> frozenset[str]:
        return frozenset()

    def axis_sizes(self) -> dict[str, int]:
        return {}

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        del sizes
        return 0

    def per_chip_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        del sizes
        return 0

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        del sizes
        return 0

    def rescale(self, axis: str, old: int, new: int) -> Opaque:
        del axis, old, new
        return self

    def format_rust(self) -> str:
        return self.rust_type


ValueType = Annotated[
    Hbm | Dm | Spm | Trf | Vrf | Dpe | Scaled | Opaque,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]


class AxisParam(StrictModel):
    """Typed axis-symbol parameter on an `Op`."""

    kind: Literal["Axis"] = "Axis"
    axis: Symbol


class MappingParam(StrictModel):
    """Typed `Mapping` parameter on an `Op`."""

    kind: Literal["Mapping"] = "Mapping"
    mapping: Mapping


class TensorParam(StrictModel):
    """Typed destination or auxiliary `ValueType` parameter on an `Op`."""

    kind: Literal["Tensor"] = "Tensor"
    tensor: ValueType


class IntParam(StrictModel):
    """Typed integer compile-time parameter on an `Op`."""

    kind: Literal["Int"] = "Int"
    value: int


Param = Annotated[
    AxisParam | MappingParam | TensorParam | IntParam,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]


class Start(StrictModel):
    """Range start index `axis.start + off`."""

    kind: Literal["Start"] = "Start"
    axis: str = Field(min_length=1)
    off: int = 0


class Loop(StrictModel):
    """Enclosing fold loop index `var + off`."""

    kind: Literal["Loop"] = "Loop"
    var: str = Field(min_length=1)
    off: int = 0


class End(StrictModel):
    """Range end index `axis.end + off`."""

    kind: Literal["End"] = "End"
    axis: str = Field(min_length=1)
    off: int = 0


LoopIndex = Annotated[
    Start | Loop | End,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]


class Val(StrictModel):
    """SSA value operand reference."""

    kind: Literal["Val"] = "Val"
    val: NonNegValId


class Idx(StrictModel):
    """Loop or boundary index operand."""

    kind: Literal["Idx"] = "Idx"
    index: LoopIndex


Arg = Annotated[Val | Idx, Field(discriminator="kind"), BeforeValidator(unwrap_tagged)]
MethodField = Annotated[ExecMethod, BeforeValidator(unwrap_tagged)]

for model in (Scaled, Opaque, AxisParam, MappingParam, TensorParam, IntParam, Idx):
    model.model_rebuild()


def render_value_type(
    val: ValueType, rescaled: PyMapping[tuple[str, int], str] | None = None
) -> str:
    """Renders a nameless `ValueType` (`Hbm | Dm | ... | Scaled | Opaque`) into Rust type syntax."""
    text = val.format_rust()
    if not rescaled or isinstance(val, Opaque):
        return text
    ren = {s: a for s, sz in val.axis_sizes().items() if (a := rescaled.get((s, sz))) is not None}
    if not ren:
        return text
    out, i, n = list[str](), 0, len(text)
    while i < n:
        if text[i].isalpha() or text[i] == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            out.append(ren.get(text[i:j], text[i:j]))
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)
