"""Canonical SSA value types, typed op parameters, loop indices, and operands."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal, NewType

from pydantic import (
    BeforeValidator,
    Field,
    GetJsonSchemaHandler,
    ValidationInfo,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from ..mapping.nodes import Mapping, Symbol
from ..scalar import Scalar
from ..schema import StrictModel
from .method import ExecMethod
from .tensors import DeviceTensor, Dm, Dpe, Hbm, Spm, Trf, UnscaledTensor, Vrf, unwrap_tagged

__all__ = [
    "OP_TAG_PREFIX", "Arg", "AxisParam", "CeilDivProjection", "Count", "CountProjection",
    "DeviceTensor", "Dm", "Dpe", "ElementProjection", "End", "FormatParam", "Hbm", "Idx",
    "IntParam", "Loop", "LoopIndex", "MappingParam", "MethodField", "NonNegOpId", "NonNegValId",
    "OpId", "OpName", "Opaque", "Param", "ScalarParam", "ScaleFormat", "Scaled", "Spm", "Start",
    "TensorParam", "Trf", "UnscaledTensor", "Val", "ValId", "ValueType", "Violation", "Vrf",
    "WireScalar", "count_range", "extract_op_tag", "op_tag", "parse_op_id", "render_value_type",
    "unwrap_tagged",
]  # fmt: skip

WireScalar = Literal[
    Scalar.BF16,
    Scalar.F32,
    Scalar.F8E4M3,
    Scalar.F8E5M2,
    Scalar.F4E2M1,
    Scalar.I32,
    Scalar.I8,
    Scalar.U8,
]

ValId = NewType("ValId", int)
OpId = NewType("OpId", int)
NonNegValId = Annotated[ValId, Field(ge=0)]
NonNegOpId = Annotated[OpId, Field(ge=0)]
OP_TAG_PREFIX = "op:"
USIZE_MAX = (1 << 64) - 1
ISIZE_MIN = -(1 << 63)
ISIZE_MAX = (1 << 63) - 1


class OpName(StrEnum):
    """Canonical scheduler-recognized `Op.op` names."""

    TRANSFER, CONTRACT, ADD, ZERO = "Transfer", "Contract", "Add", "Zero"
    NORMALIZE, ROTARY, SWIGLU = "Normalize", "Rotary", "SwiGlu"


def op_tag(op_id: OpId | int) -> str:
    """Formats a canonical `"op:{id}"` provenance scope tag."""
    return f"{OP_TAG_PREFIX}{int(op_id)}"


def parse_op_id(origin: str) -> OpId | None:
    """Extracts `OpId` from a canonical `"op:{id}"` scope tag, or `None` if absent."""
    if origin.startswith(OP_TAG_PREFIX) and (suffix := origin[len(OP_TAG_PREFIX) :]).isdigit():
        return OpId(int(suffix))
    return None


def extract_op_tag(tokens: Iterable[str]) -> str | None:
    """Returns the first valid `"op:{id}"` scope tag from `tokens`, or `None`."""
    return next((tok for tok in tokens if parse_op_id(tok) is not None), None)


@dataclass(frozen=True, slots=True)
class Violation:
    rule: str
    reason: str


class ScaleFormat(StrEnum):
    FP8_BLOCK, FP8_CHANNEL, FP8_STATIC, NV_FP4 = "Fp8Block", "Fp8Channel", "Fp8Static", "NvFp4"


class Scaled(StrictModel):
    """Quantized value pairing `data`, `scale`, explicit `format`, and optional group metadata."""

    kind: Literal["Scaled"] = "Scaled"
    data: UnscaledTensor
    scale: UnscaledTensor
    format: ScaleFormat
    group_axis: str | None = Field(default=None, exclude=True)
    group_size: Annotated[int, Field(ge=1)] | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def reject_wire_internal(cls, data: object, info: ValidationInfo) -> object:
        out: object = data
        if (
            info.mode == "json"
            and isinstance(data, PyMapping)
            and ("group_axis" in data or "group_size" in data)
        ):
            return {"__forbidden_wire_field__": True}
        return out

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        schema = handler(core_schema)
        resolved = handler.resolve_ref_schema(schema)
        props = resolved.get("properties")
        if isinstance(props, dict):
            for key in ("group_axis", "group_size"):
                if key in props:
                    del props[key]
        return schema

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
        data_new, scale_new = self.data.rescale(axis, old, new), self.scale.rescale(axis, old, new)
        if data_new is self.data and scale_new is self.scale:
            return self
        return Scaled(
            data=data_new, scale=scale_new, format=self.format,
            group_axis=self.group_axis, group_size=self.group_size,
        )  # fmt: skip

    def format_rust(self) -> str:
        return f"Scaled<{self.data.format_rust()}, {self.scale.format_rust()}, {self.format.value}>"


class Opaque(StrictModel):
    """Opaque host/model handle (for example a weight tree) passed unchanged through ops."""

    kind: Literal["Opaque"] = "Opaque"
    rust_type: str = Field(min_length=1)

    def axes(self) -> frozenset[str]:
        return frozenset()

    def axis_sizes(self) -> dict[str, int]:
        return {}

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return 0 * (sizes is None)

    def per_chip_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return 0 * (sizes is None)

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return 0 * (sizes is None)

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
    kind: Literal["Axis"] = "Axis"
    axis: Symbol


class MappingParam(StrictModel):
    kind: Literal["Mapping"] = "Mapping"
    mapping: Mapping


class TensorParam(StrictModel):
    kind: Literal["Tensor"] = "Tensor"
    tensor: ValueType


class IntParam(StrictModel):
    kind: Literal["Int"] = "Int"
    value: Annotated[int, Field(ge=0, le=USIZE_MAX)]


class ScalarParam(StrictModel):
    kind: Literal["Scalar"] = "Scalar"
    scalar: WireScalar


class FormatParam(StrictModel):
    kind: Literal["Format"] = "Format"
    format: ScaleFormat


class TupleParam(StrictModel):
    kind: Literal["Tuple"] = "Tuple"
    items: tuple[ValueType, ...] = Field(min_length=1)


Param = Annotated[
    AxisParam | MappingParam | TensorParam | IntParam | ScalarParam | FormatParam | TupleParam,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]


class Start(StrictModel):
    kind: Literal["Start"] = "Start"
    axis: str = Field(min_length=1)
    off: Annotated[int, Field(ge=ISIZE_MIN, le=ISIZE_MAX)] = 0


class Loop(StrictModel):
    kind: Literal["Loop"] = "Loop"
    var: str = Field(min_length=1)
    stride: Annotated[int, Field(ge=1, le=USIZE_MAX)] = 1
    off: Annotated[int, Field(ge=ISIZE_MIN, le=ISIZE_MAX)] = 0


class End(StrictModel):
    kind: Literal["End"] = "End"
    axis: str = Field(min_length=1)
    off: Annotated[int, Field(ge=ISIZE_MIN, le=ISIZE_MAX)] = 0


class ElementProjection(StrictModel):
    """Direct scalar element projection at `index` (`unit = 1`)."""

    kind: Literal["Element"] = "Element"
    index: Annotated[int, Field(ge=0, le=USIZE_MAX)]


class CeilDivProjection(StrictModel):
    """Ceiling division projection `ceil(v[index] / unit)` with positive `unit`."""

    kind: Literal["CeilDiv"] = "CeilDiv"
    index: Annotated[int, Field(ge=0, le=USIZE_MAX)]
    unit: Annotated[int, Field(ge=1, le=USIZE_MAX)]


CountProjection = Annotated[
    ElementProjection | CeilDivProjection,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]


class Count(StrictModel):
    """Bounded SSA scalar count reference `(value, projection, upper)` for dynamic folds."""

    kind: Literal["Count"] = "Count"
    value: NonNegValId
    projection: CountProjection
    upper: Annotated[int, Field(ge=0, le=USIZE_MAX)]
    off: Annotated[int, Field(ge=ISIZE_MIN, le=ISIZE_MAX)]


LoopIndex = Annotated[
    Start | Loop | End | Count, Field(discriminator="kind"), BeforeValidator(unwrap_tagged),
]  # fmt: skip


def count_range(axis: str, count: Count, *, start_off: int = 0) -> tuple[Start, Count]:
    """Constructs a bounded `(Start, Count)` fold range from a typed count handle."""
    return (Start(axis=axis, off=start_off), count)


class Val(StrictModel):
    kind: Literal["Val"] = "Val"
    val: NonNegValId


class Idx(StrictModel):
    kind: Literal["Idx"] = "Idx"
    index: LoopIndex


class ScalarArg(StrictModel):
    kind: Literal["Scalar"] = "Scalar"
    bits: Annotated[int, Field(ge=0, le=0xFFFF_FFFF)]


Arg = Annotated[Val | Idx | ScalarArg, Field(discriminator="kind"), BeforeValidator(unwrap_tagged)]
MethodField = Annotated[ExecMethod, BeforeValidator(unwrap_tagged)]

for model in (
    Scaled, Opaque, AxisParam, MappingParam, TensorParam, IntParam,
    ScalarParam, FormatParam, TupleParam, ElementProjection, CeilDivProjection,
    Count, Idx, ScalarArg,
):  # fmt: skip
    model.model_rebuild()


def render_value_type(
    val: ValueType, rescaled: PyMapping[tuple[str, int], str] | None = None
) -> str:
    """Renders a nameless `ValueType` (`Hbm | Dm | ... | Scaled | Opaque`) into Rust type syntax."""
    if isinstance(val, Scaled):
        d_s = render_value_type(val.data, rescaled)
        s_s = render_value_type(val.scale, rescaled)
        return f"Scaled<{d_s}, {s_s}, {val.format.value}>"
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
