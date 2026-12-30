"""Declarative Pydantic wire schemas and boundary enums for compiler `--dump-visa` JSON."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AliasChoices, BeforeValidator, Field, PositiveInt

from ..mapping import Mapping, MappingNode, Scalar
from ..mapping.nodes import RawDict
from ..schema import InputModel
from .access import Access
from .broadcast import (
    RawBroadcastSpec as BcastSpec,
)
from .broadcast import (
    RawContractionArgs,
    RawSpecialFetchOption,
    RawTransposeArgs,
    RawVeArgs,
    RawVeSignature,
)
from .control import RawGatherPrefix
from .meta import RawStatementMeta
from .scalars import (
    RawBufferSource,
    RawExtent,
    RawOtherStmt,
    RawParam,
    RawPhi,
    RawReturn,
    RawScalarExpr,
    RawScalarFromTensor,
    RawScalarLoad,
    RawScalarPhi,
)
from .ve import RawAlias, RawForBound, RawIntConst, RawLaunchConfig, RawOutputSpec, RawRedistSource

__all__ = [
    "IN_SLICE_AXES", "SLICE_AXES", "STMT_TAGS", "RawAlias", "RawBranch", "RawBufferSource",
    "RawContractionArgs", "RawDecl", "RawExtent", "RawFetchArgs", "RawFor", "RawForBound",
    "RawIntConst", "RawLaunchConfig", "RawOpArgs", "RawOtherStmt", "RawOutputSpec", "RawPhi",
    "RawRedistSource", "RawReturn", "RawScalarExpr", "RawScalarFromTensor", "RawScalarLoad",
    "RawScalarPhi", "RawStatement", "RawStatementKind", "RawTensorOp", "RawTensorOpStmt",
    "RawTransposeArgs", "RawVeArgs", "RawVeSignature", "RawVisaDocument", "RawVisaFunction",
    "RawVisaShape", "VisaAxisLevel", "VisaBroadcast", "VisaOpKind", "VisaRegion", "unwrap_stmt",
]  # fmt: skip


class VisaOpKind(StrEnum):
    DMA, DMA_GATHER, DMA_SCATTER, STO_TRF = "Dma", "DmaGather", "DmaScatter", "StoTrf"
    STO_VRF, TU, PCIE_DMA, ALL_REDUCE = "StoVrf", "Tu", "PcieDma", "AllReduce"
    COLLECTIVE, LOW_LEVEL_RESHAPE = "Collective", "LowLevelReshape"
    LOW_LEVEL_SLICE, MEMSET = "LowLevelSlice", "Memset"
    BUFFER_SELECT, BUFFER_WRITE = "BufferSelect", "BufferWrite"
    TENSOR_DMA_SRAM_REDISTRIBUTE = "TensorDmaSramRedistribute"
    TENSOR_DMA_DRAM_CHIP_SHUFFLE = "TensorDmaDramChipShuffle"


class VisaRegion(StrEnum):
    DRAM, SRAM, DM, TRF, VRF, SPM = "Dram", "Sram", "Dm", "Trf", "Vrf", "Spm"


class VisaBroadcast(StrEnum):
    DIRECT, DIRECT_CAST = "Direct", "DirectCast"


class VisaAxisLevel(StrEnum):
    IN_SLICE, ELEMENT, PACKET, TIME, LANE = "InSlice", "Element", "Packet", "Time", "Lane"
    TRF_MAC_ROWS, CHIP, CLUSTER = "TrfMacRows", "Chip", "Cluster"
    PARTITIONING, SLICE = "Partitioning", "Slice"
    ACCESS = "Access"


IN_SLICE_AXES = frozenset({
    VisaAxisLevel.IN_SLICE, VisaAxisLevel.ELEMENT, VisaAxisLevel.PACKET,
    VisaAxisLevel.TIME, VisaAxisLevel.LANE, VisaAxisLevel.TRF_MAC_ROWS, VisaAxisLevel.ACCESS,
})  # fmt: skip
SLICE_AXES = frozenset({VisaAxisLevel.CLUSTER, VisaAxisLevel.PARTITIONING, VisaAxisLevel.SLICE})
VisaOpField = Annotated[VisaOpKind | str, Field(union_mode="left_to_right")]
VisaRegionField = Annotated[VisaRegion | str, Field(union_mode="left_to_right")]
VisaAxisField = Annotated[VisaAxisLevel | str, Field(union_mode="left_to_right")]
VisaBroadcastField = Annotated[VisaBroadcast | str | BcastSpec, Field(union_mode="left_to_right")]


class RawVisaShape(InputModel):
    region: VisaRegionField = ""
    mappings: dict[VisaAxisField, Mapping] = Field(default_factory=dict)

    def elements(self, *, padded: bool = False) -> tuple[int, int]:
        ax = [
            (a, max(m.allocated() if padded else m.active_size(), 1))
            for a, m in self.mappings.items()
            if a != VisaAxisLevel.CHIP
        ]
        tot = math.prod(s for _, s in ax) if ax else 0
        return (tot, math.prod(s for a, s in ax if a in IN_SLICE_AXES) if ax else 0)

    def byte_size(self, elem_type: Scalar | str | None, *, padded: bool = False) -> tuple[int, int]:
        sc = elem_type if isinstance(elem_type, Scalar) else Scalar.parse_or(elem_type, Scalar.I8)
        tot, sl = self.elements(padded=padded)
        return (sc.byte_size(tot), sc.byte_size(sl))

    def padded_byte_size(self, elem_type: Scalar | str | None) -> tuple[int, int]:
        return self.byte_size(elem_type, padded=True)

    def slice_counts(self) -> tuple[int, int]:
        sl = tuple(m for ax, m in self.mappings.items() if ax in SLICE_AXES)
        return (math.prod(m.active_size() for m in sl), math.prod(m.allocated() for m in sl))


class RawFetchArgs(InputModel):
    fs_output_shape: RawVisaShape | None = None
    interleave_label: str | None = None
    sram_input_shape: RawVisaShape | None = None
    sram_input_element_type: str = ""
    output_element_type: str = ""
    broadcast_kind: VisaBroadcastField = VisaBroadcast.DIRECT
    is_main_context: bool | None = None
    special_fetch_option: RawSpecialFetchOption | None = None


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
    vrf_shape: RawVisaShape | None = None
    vrf_element_type: str = ""
    values_shape: RawVisaShape | None = None
    updates_shape: RawVisaShape | None = None
    indices_shape: RawVisaShape | None = None
    table_shape: RawVisaShape | None = None
    indexed_axis: Mapping | None = None
    table_extent: str | None = None
    row_stride: PositiveInt | None = None
    index_stride: PositiveInt | None = None
    index_min: int = 0
    index_max: int | None = None
    shape: RawVisaShape | None = None
    element_type: str = ""
    dma_engine_type: str | None = None
    broadcast_kind: VisaBroadcastField = VisaBroadcast.DIRECT
    is_main_context: bool | None = None
    fetch: RawFetchArgs | None = None
    fetch_args: RawFetchArgs | None = None
    contraction_args: RawContractionArgs | None = None
    ve_args: RawVeArgs | None = None
    transpose_args: RawTransposeArgs | None = None
    sources: tuple[RawRedistSource, ...] = ()


RawInputElem = int | InputModel | None
RawInputValue = int | tuple[RawInputElem, ...] | RawExtent | None


class RawTensorOp(InputModel):
    output_shape: RawVisaShape | None = None
    args: RawOpArgs = Field(default_factory=RawOpArgs)
    dma_engine_type: str | None = None
    source_chips: tuple[int, ...] = ()
    input: int | None = None
    updates: int | None = None
    update: int | None = None
    indices: int | None = None
    table: int | None = None
    valid_length: int | None = None
    prefix: RawGatherPrefix | None = None
    extent: RawExtent | None = None
    candidates: RawBufferSource | None = None
    inputs: dict[str, RawInputValue] | tuple[RawInputElem, ...] | None = None
    output: int | RawOutputSpec | None = None
    result: int | RawOutputSpec | None = None

    def output_id(self) -> int | None:
        out = self.output if self.output is not None else self.result
        return out if isinstance(out, int) else (out.output_id() if out is not None else None)

    def write_view_target(self) -> int | None:
        out = self.output if self.output is not None else self.result
        return out.write_view_target() if isinstance(out, RawOutputSpec) else None

    def read_vars(self, kind: VisaOpKind | str | None = None) -> tuple[int, ...]:
        """Lists the tensors read; scalar operands and the written target are not reads."""
        slots = self.inputs.items() if isinstance(self.inputs, dict) else (("", self.inputs),)
        listed = (
            v for name, slot in slots if name != "reduce_depth"
            for v in (slot if isinstance(slot, tuple) else (slot,))
        )  # fmt: skip
        lengths = self.prefix.lengths if self.prefix is not None else None
        table = None if kind is VisaOpKind.DMA_SCATTER else self.table
        found = (self.input, self.updates, self.indices, table, lengths, self.extent, *listed)
        ids = (v.cluster if isinstance(v, RawExtent) else v for v in found)
        return tuple(v for v in ids if isinstance(v, int))

    def input_vars(self) -> tuple[int, ...]:
        ex = tuple(self.inputs.values()) if isinstance(self.inputs, dict) else self.inputs or ()
        vs = (
            self.input, self.updates, self.update, self.indices, self.table,
            self.valid_length, *ex, self.write_view_target(),
        )  # fmt: skip
        return tuple(
            x for v in vs for x in (v if isinstance(v, tuple) else (v,)) if isinstance(x, int)
        )


SYNCS = frozenset({"CoreSync", "ClusterSync", "BranchEntrySync", "BranchExitSync"})
STMT_TAGS = frozenset({
    "Alias", "AliasMut", "Decl", "TensorOp", "ScalarLoad", "ScalarFromTensor",
    "ScalarExpr", "Return", "For", "Branch",
})  # fmt: skip


class RawDecl(InputModel):
    kind: Literal["Decl"] = "Decl"
    var: int | None = None
    shape: RawVisaShape | None = None
    element_type: str | None = None


class RawTensorOpStmt(InputModel):
    kind: Literal["TensorOp"] = "TensorOp"
    ops: dict[VisaOpField, RawTensorOp] = Field(default_factory=dict)


class RawFor(InputModel):
    kind: Literal["For"] = "For"
    variable: int | None = None
    begin: RawForBound | int | None = None
    end: RawForBound | int | None = None
    extent: RawForBound | int | None = None
    count: int | None = None
    iterations: int | None = None
    phi_functions: tuple[RawPhi, ...] = Field(
        default=(), validation_alias=AliasChoices("phi_functions", "loop_carried")
    )
    scalar_phis: tuple[RawScalarPhi, ...] = ()
    inner: tuple[RawStatement, ...] = ()


class RawBranch(InputModel):
    kind: Literal["Branch"] = "Branch"
    condition: RawForBound | int | None = None
    then_branch: tuple[RawStatement, ...] = ()
    else_branch: tuple[RawStatement, ...] = ()
    phi_functions: tuple[RawPhi, ...] = ()
    scalar_phis: tuple[RawScalarPhi, ...] = ()


def unwrap_stmt(value: object) -> object:
    """Normalizes externally-tagged VISA statements for discriminated-union dispatch."""
    unwrapped = MappingNode.unwrap(value)
    if not isinstance(unwrapped, RawDict):
        return {"kind": "Other", "tag": unwrapped} if isinstance(unwrapped, str) else unwrapped
    pairs = tuple((str(k), v) for k, v in unwrapped.items())
    tag = next((v for k, v in pairs if k == "kind"), None)
    if tag == "TensorOp" and len(pairs) == 2:
        for key, _ in pairs:
            if key in SYNCS:
                return {"kind": "Other", "tag": key}
    if tag == "TensorOp":
        if any(k == "ops" for k, _ in pairs):
            return unwrapped
        return {"kind": "TensorOp", "ops": {k: v for k, v in pairs if k != "kind"}}
    if isinstance(tag, str) and tag in STMT_TAGS:
        return unwrapped
    raw_tag = tag if isinstance(tag, str) else (pairs[0][0] if len(pairs) == 1 else "")
    return {"kind": "Other", "tag": raw_tag}


RawStatementKind = Annotated[
    RawAlias | RawDecl | RawTensorOpStmt | RawScalarLoad | RawScalarFromTensor
    | RawScalarExpr | RawReturn | RawFor | RawBranch | RawOtherStmt,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_stmt),
]  # fmt: skip


class RawStatement(Access):
    metadata: RawStatementMeta | None = None
    kind: RawStatementKind


class RawVisaFunction(InputModel):
    params: tuple[RawParam, ...] = ()
    body: tuple[RawStatement, ...]


class RawVisaDocument(InputModel):
    functions: dict[str, RawVisaFunction] = Field(min_length=1)
    launches: tuple[tuple[str, RawLaunchConfig], ...] = ()
    origin_peak_ppns: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    pinned_outer_ppns: int = Field(default=0, ge=0)


for model in (RawContractionArgs, RawTransposeArgs, RawVeSignature, RawVeArgs, RawTensorOpStmt,
    RawFor, RawBranch, RawStatement, RawVisaFunction, RawVisaDocument):  # fmt: skip
    model.model_rebuild(_types_namespace={"RawVisaShape": RawVisaShape})
