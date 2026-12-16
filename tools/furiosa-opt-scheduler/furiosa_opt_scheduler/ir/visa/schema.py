"""Declarative Pydantic wire schemas and boundary enums for compiler `--dump-visa` JSON."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated

from pydantic import Field

from ..mapping import Mapping, Scalar
from ..schema import InputModel
from .broadcast import RawBroadcastSpec as BcastSpec
from .broadcast import RawVeArgs, RawVeSignature
from .span import RawStatementMeta
from .ve import (
    RawAlias,
    RawLaunchConfig,
    RawPhi,
    RawRedistSource,
    RawResultRef,
    RawReturn,
    RawScalarExpr,
    RawScalarFromTensor,
    RawWriteView,
)

__all__ = [
    "IN_SLICE_AXES", "SLICE_AXES", "RawAlias", "RawBranch", "RawContractionArgs", "RawDecl",
    "RawFetchArgs", "RawFor", "RawLaunchConfig", "RawOpArgs", "RawOutputSpec", "RawPhi",
    "RawResultRef", "RawReturn", "RawScalarFromTensor", "RawStatement", "RawStatementKind",
    "RawTensorOp", "RawTransposeArgs", "RawVeArgs", "RawVeSignature", "RawVisaDocument",
    "RawVisaFunction", "RawVisaShape", "RawWriteView", "VisaAxisLevel", "VisaBroadcast",
    "VisaOpKind", "VisaRegion",
]  # fmt: skip


class VisaOpKind(StrEnum):
    DMA, DMA_GATHER, DMA_SCATTER = "Dma", "DmaGather", "DmaScatter"
    STO_TRF, STO_VRF, TU = "StoTrf", "StoVrf", "Tu"
    PCIE_DMA, ALL_REDUCE = "PcieDma", "AllReduce"
    COLLECTIVE, LOW_LEVEL_RESHAPE = "Collective", "LowLevelReshape"
    TENSOR_DMA_SRAM_REDISTRIBUTE = "TensorDmaSramRedistribute"


class VisaRegion(StrEnum):
    DRAM, SRAM, DM, TRF, VRF, SPM = "Dram", "Sram", "Dm", "Trf", "Vrf", "Spm"


class VisaBroadcast(StrEnum):
    DIRECT, DIRECT_CAST = "Direct", "DirectCast"


class VisaAxisLevel(StrEnum):
    IN_SLICE, ELEMENT, PACKET, TIME, LANE = "InSlice", "Element", "Packet", "Time", "Lane"
    TRF_MAC_ROWS, CHIP, CLUSTER = "TrfMacRows", "Chip", "Cluster"
    PARTITIONING, SLICE = "Partitioning", "Slice"


IN_SLICE_AXES = frozenset({
    VisaAxisLevel.IN_SLICE, VisaAxisLevel.ELEMENT, VisaAxisLevel.PACKET,
    VisaAxisLevel.TIME, VisaAxisLevel.LANE, VisaAxisLevel.TRF_MAC_ROWS,
})  # fmt: skip
SLICE_AXES = frozenset({VisaAxisLevel.CLUSTER, VisaAxisLevel.PARTITIONING, VisaAxisLevel.SLICE})
VisaOpField = Annotated[VisaOpKind | str, Field(union_mode="left_to_right")]
VisaRegionField = Annotated[VisaRegion | str, Field(union_mode="left_to_right")]
VisaAxisField = Annotated[VisaAxisLevel | str, Field(union_mode="left_to_right")]
VisaBroadcastField = Annotated[VisaBroadcast | str | BcastSpec, Field(union_mode="left_to_right")]


class RawVisaShape(InputModel):
    region: VisaRegionField = ""
    mappings: dict[VisaAxisField, Mapping] = Field(default_factory=dict)

    def elements(self) -> tuple[int, int]:
        if not self.mappings:
            return (0, 0)
        axes = [(a, max(m.active_size(), 1)) for a, m in self.mappings.items() if a != "Chip"]
        if not axes:
            return (1, 1)
        return (math.prod(s for _, s in axes), math.prod(s for a, s in axes if a in IN_SLICE_AXES))

    def byte_size(self, elem_type: Scalar | str | None) -> tuple[int, int]:
        scalar = elem_type if isinstance(elem_type, Scalar) else Scalar.parse(elem_type or "i8")
        total, in_slice = self.elements()
        return (scalar.byte_size(total), scalar.byte_size(in_slice))

    def slice_counts(self) -> tuple[int, int]:
        sl = tuple(m for ax, m in self.mappings.items() if ax in SLICE_AXES)
        return (math.prod(m.active_size() for m in sl), math.prod(m.allocated() for m in sl))


class RawContractionArgs(InputModel):
    input_shape: RawVisaShape | None = None
    computation_shape: RawVisaShape | None = None
    trf_shape: RawVisaShape | None = None
    output_shape: RawVisaShape | None = None
    input_element_type: str = "Int8"


class RawTransposeArgs(InputModel):
    input_shape: RawVisaShape | None = None
    te_input_shape: RawVisaShape | None = None
    element_type: str = ""


class RawFetchArgs(InputModel):
    sram_input_shape: RawVisaShape | None = None
    sram_input_element_type: str = ""
    broadcast_kind: VisaBroadcastField = VisaBroadcast.DIRECT
    is_main_context: bool | None = None


class RawOpArgs(InputModel):
    input_buffer_type: VisaRegionField = ""
    output_buffer_type: VisaRegionField = ""
    input_shape: RawVisaShape | None = None
    input_element_type: str = ""
    output_shape: RawVisaShape | None = None
    output_element_type: str = ""
    sram_input_shape: RawVisaShape | None = None
    sram_input_element_type: str = ""
    trf_shape: RawVisaShape | None = None
    trf_element_type: str = ""
    values_shape: RawVisaShape | None = None
    updates_shape: RawVisaShape | None = None
    indices_shape: RawVisaShape | None = None
    element_type: str = ""
    broadcast_kind: VisaBroadcastField = VisaBroadcast.DIRECT
    is_main_context: bool | None = None
    fetch: RawFetchArgs | None = None
    contraction_args: RawContractionArgs | None = None
    ve_args: RawVeArgs | None = None
    transpose_args: RawTransposeArgs | None = None
    sources: tuple[RawRedistSource, ...] = ()


class RawOutputSpec(InputModel):
    fresh: int | RawResultRef | None = Field(default=None, alias="Fresh")
    write_view: RawWriteView | None = Field(default=None, alias="WriteView")

    def output_var(self) -> int | None:
        if isinstance(self.fresh, int):
            return self.fresh
        if self.fresh is not None:
            return self.fresh.result
        return self.write_view.result if self.write_view else None

    def write_view_target(self) -> int | None:
        return self.write_view.target if self.write_view is not None else None


RawInputElem = int | InputModel | None
RawInputValue = int | tuple[RawInputElem, ...] | InputModel | None


class RawTensorOp(InputModel):
    args: RawOpArgs = Field(default_factory=RawOpArgs)
    input: int | None = None
    updates: int | None = None
    indices: int | None = None
    table: int | None = None
    valid_length: int | None = None
    inputs: dict[str, RawInputValue] | tuple[RawInputElem, ...] | None = None
    output: int | RawOutputSpec | None = None
    result: int | RawOutputSpec | None = None

    def output_var(self) -> int | None:
        out = self.output if self.output is not None else self.result
        return out if isinstance(out, int) else (out.output_var() if out is not None else None)

    def write_view_target(self) -> int | None:
        out = self.output if self.output is not None else self.result
        return out.write_view_target() if isinstance(out, RawOutputSpec) else None

    def input_vars(self) -> tuple[int, ...]:
        extra = tuple(self.inputs.values()) if isinstance(self.inputs, dict) else self.inputs or ()
        vals = (
            self.input, self.updates, self.indices, self.table,
            self.valid_length, *extra, self.write_view_target(),
        )  # fmt: skip
        return tuple(
            x for v in vals for x in (v if isinstance(v, tuple) else (v,)) if isinstance(x, int)
        )


class RawDecl(InputModel):
    var: int | None = None
    shape: RawVisaShape | None = None
    element_type: str | None = None


class RawFor(InputModel):
    phi_functions: tuple[RawPhi, ...] = ()
    inner: tuple[RawStatement, ...] = ()
    begin: RawScalarExpr | int | None = None
    end: RawScalarExpr | int | None = None
    extent: RawScalarExpr | int | None = None
    trip_count: int | None = None

    def static_trips(self) -> int:
        if self.trip_count is not None:
            return max(1, self.trip_count)
        if self.extent is not None:
            ext = self.extent if isinstance(self.extent, int) else self.extent.const_int()
            return max(1, ext) if ext is not None else 1
        b = self.begin if isinstance(self.begin, int) else (self.begin and self.begin.const_int())
        e = self.end if isinstance(self.end, int) else (self.end and self.end.const_int())
        return (e - b) if (b is not None and e is not None and e > b) else 1


class RawBranch(InputModel):
    then_branch: tuple[RawStatement, ...] = ()
    else_branch: tuple[RawStatement, ...] = ()
    phi_functions: tuple[RawPhi, ...] = ()


class RawStatementKind(InputModel):
    alias: RawAlias | None = Field(default=None, alias="Alias")
    alias_mut: RawAlias | None = Field(default=None, alias="AliasMut")
    decl: RawDecl | None = Field(default=None, alias="Decl")
    tensor_op: dict[VisaOpField, RawTensorOp] | None = Field(default=None, alias="TensorOp")
    scalar_from_tensor: RawScalarFromTensor | None = Field(default=None, alias="ScalarFromTensor")
    ret: RawReturn | None = Field(default=None, alias="Return")
    for_loop: RawFor | None = Field(default=None, alias="For")
    branch: RawBranch | None = Field(default=None, alias="Branch")


class RawStatement(InputModel):
    metadata: RawStatementMeta | None = None
    kind: RawStatementKind


class RawVisaFunction(InputModel):
    body: tuple[RawStatement, ...]


class RawVisaDocument(InputModel):
    functions: dict[str, RawVisaFunction] = Field(min_length=1)
    launches: tuple[tuple[str, RawLaunchConfig], ...] = ()
    origin_peak_ppns: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    pinned_outer_ppns: int = Field(default=0, ge=0)


for model in (RawVeSignature, RawVeArgs):
    model.model_rebuild(_types_namespace={"RawVisaShape": RawVisaShape})
for model in (RawFor, RawBranch, RawStatementKind, RawStatement):
    model.model_rebuild()
