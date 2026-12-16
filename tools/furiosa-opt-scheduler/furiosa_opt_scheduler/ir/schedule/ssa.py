"""Canonical v1 Typed SSA `ScheduleIr` schema and JSON Schema Draft 2020-12 SoT."""

from __future__ import annotations

import json
from collections.abc import Iterator
from collections.abc import Mapping as PyMapping
from typing import Annotated, Literal, NewType, Protocol, runtime_checkable

from pydantic import BeforeValidator, Field, model_validator

from ..mapping.nodes import MappingNode, RawDict
from ..schema import StrictModel
from .layout import DmTensor, DpeTensor, HbmTensor, SpmTensor, TrfTensor, VrfTensor
from .method import ExecMethod

__all__ = [
    "BranchStep", "CarryEdge", "End", "FoldStep", "IndexRef", "Loop", "LoopIndex", "MergeEdge",
    "OpStep", "ScaledTensor", "SsaSchedule", "SsaStep", "SsaTensor", "Start", "StepId",
    "StepOperand", "TensorRef", "ValId", "export_schema",
]  # fmt: skip

ValId = NewType("ValId", int)
StepId = NewType("StepId", int)
NonNegValId = Annotated[ValId, Field(ge=0)]
NonNegStepId = Annotated[StepId, Field(ge=0)]


@runtime_checkable
class RawSeq(Protocol):
    def __iter__(self) -> Iterator[object]: ...


def unwrap_tagged(value: object) -> object:
    """Normalizes externally-tagged `{Tag: body}` objects and freezes JSON lists to tuples."""
    unwrapped = MappingNode.unwrap(value)
    if not isinstance(unwrapped, RawDict):
        return unwrapped

    def freeze(node: object) -> object:
        if isinstance(node, RawDict):
            return {str(k): freeze(v) for k, v in node.items()}
        if isinstance(node, RawSeq) and not isinstance(node, str | bytes):
            return tuple(freeze(x) for x in node)
        return node

    return freeze(unwrapped)


UnscaledTensor = Annotated[
    HbmTensor | DmTensor | SpmTensor | TrfTensor | VrfTensor | DpeTensor,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]


class ScaledTensor(StrictModel):
    """Quantized tensor pairing structured `data` and `scale` device layouts."""

    kind: Literal["Scaled"] = "Scaled"
    name: str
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

    def rescale(self, axis: str, old: int, new: int) -> ScaledTensor:
        data_new, scale_new = self.data.rescale(axis, old, new), self.scale.rescale(axis, old, new)
        if data_new is self.data and scale_new is self.scale:
            return self
        return ScaledTensor(name=self.name, data=data_new, scale=scale_new)


SsaTensor = Annotated[
    HbmTensor | DmTensor | SpmTensor | TrfTensor | VrfTensor | DpeTensor | ScaledTensor,
    Field(discriminator="kind"), BeforeValidator(unwrap_tagged),
]  # fmt: skip


class Start(StrictModel):
    kind: Literal["Start"] = "Start"
    axis: str = Field(min_length=1)
    off: int = 0


class Loop(StrictModel):
    kind: Literal["Loop"] = "Loop"
    var: str = Field(min_length=1)
    off: int = 0


class End(StrictModel):
    kind: Literal["End"] = "End"
    axis: str = Field(min_length=1)
    off: int = 0


LoopIndex = Annotated[
    Start | Loop | End, Field(discriminator="kind"), BeforeValidator(unwrap_tagged),
]  # fmt: skip


class TensorRef(StrictModel):
    kind: Literal["Tensor"] = "Tensor"
    val: NonNegValId


class IndexRef(StrictModel):
    kind: Literal["Index"] = "Index"
    index: LoopIndex


StepOperand = Annotated[
    TensorRef | IndexRef, Field(discriminator="kind"), BeforeValidator(unwrap_tagged),
]  # fmt: skip
SsaMethod = Annotated[ExecMethod, BeforeValidator(unwrap_tagged)]


class CarryEdge(StrictModel):
    """Loop-carried SSA edge threading `init -> param -> result -> out`."""

    init: NonNegValId
    param: NonNegValId
    result: NonNegValId
    out: NonNegValId


class MergeEdge(StrictModel):
    """Branch phi edge merging `then_val` and `else_val` into `out`."""

    then_val: NonNegValId
    else_val: NonNegValId
    out: NonNegValId


class OpStep(StrictModel):
    """Atomic leaf operation keyed by monotonic `StepId` with open `op: str`."""

    kind: Literal["Op"] = "Op"
    id: NonNegStepId
    op: str = Field(min_length=1)
    const_args: tuple[tuple[str, str], ...] = ()
    method: SsaMethod
    args: tuple[StepOperand, ...] = ()
    outs: tuple[NonNegValId, ...] = ()


class FoldStep(StrictModel):
    """Structured loop over `axis` from `start` to `end` with typed SSA `carries`."""

    kind: Literal["Fold"] = "Fold"
    axis: str = Field(min_length=1)
    tile: Annotated[int, Field(ge=1)] | None = None
    start: LoopIndex
    end: LoopIndex
    var: str = Field(min_length=1)
    carries: tuple[CarryEdge, ...] = ()
    body: tuple[SsaStep, ...] = ()


class BranchStep(StrictModel):
    """Runtime threshold branch with typed `inputs` and SSA `merges`."""

    kind: Literal["Branch"] = "Branch"
    axis: str = Field(min_length=1)
    threshold: int = Field(ge=0)
    inputs: tuple[NonNegValId, ...] = ()
    merges: tuple[MergeEdge, ...] = ()
    then_body: tuple[SsaStep, ...] = ()
    else_body: tuple[SsaStep, ...] = ()


SsaStep = Annotated[
    OpStep | FoldStep | BranchStep, Field(discriminator="kind"), BeforeValidator(unwrap_tagged),
]  # fmt: skip


class SsaSchedule(StrictModel):
    """Canonical v1 Typed SSA `ScheduleIr` document (SoT: `schema/schedule-ir.schema.json`)."""

    schema_version: Literal[1] = 1
    family: str = Field(min_length=1)
    chips: int = Field(ge=1)
    inputs: tuple[NonNegValId, ...] = ()
    outputs: tuple[NonNegValId, ...] = ()
    tensors: dict[ValId, SsaTensor]
    body: tuple[SsaStep, ...]

    @model_validator(mode="after")
    def validate_ssa(self) -> SsaSchedule:
        """Validates non-negative tensor ids, closed value references, and unique `StepId`s."""
        if any(vid < 0 for vid in self.tensors):
            raise ValueError("tensor ValId keys must be non-negative")
        seen_steps: set[StepId] = set()

        def check_vals(vids: tuple[ValId, ...]) -> None:
            for vid in vids:
                if vid not in self.tensors:
                    raise ValueError(f"undefined ValId {vid} not present in tensors")

        def check_steps(steps: tuple[SsaStep, ...]) -> None:
            for step in steps:
                match step:
                    case OpStep():
                        if step.id in seen_steps:
                            raise ValueError(f"duplicate StepId {step.id}")
                        seen_steps.add(step.id)
                        arg_vals = tuple(a.val for a in step.args if isinstance(a, TensorRef))
                        check_vals((*arg_vals, *step.outs))
                    case FoldStep():
                        for e in step.carries:
                            check_vals((e.init, e.param, e.result, e.out))
                        check_steps(step.body)
                    case BranchStep():
                        check_vals(step.inputs)
                        for e in step.merges:
                            check_vals((e.then_val, e.else_val, e.out))
                        check_steps(step.then_body)
                        check_steps(step.else_body)

        check_vals((*self.inputs, *self.outputs))
        check_steps(self.body)
        return self


def export_schema() -> str:
    """Exports the canonical Draft 2020-12 JSON Schema for `SsaSchedule`."""
    return json.dumps(SsaSchedule.model_json_schema(), indent=2, sort_keys=True) + "\n"


for model in (ScaledTensor, IndexRef, OpStep, FoldStep, BranchStep, SsaSchedule):
    model.model_rebuild()
