from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Generic, Self, TypeAlias, TypeVar

from pydantic import AfterValidator, Field, PositiveInt, model_validator

from . import mapping as mp
from .schema import StrictModel
from .work import MemorySpace

__all__ = [
    "Plan",
    "Undecided",
    "Decided",
    "Tensor",
    "Op",
    "Layout",
    "Kind",
    "Method",
    "Capture",
    "PlanError",
    "Slot",
    "require_decision",
]


class PlanError(ValueError):
    pass


class Kind(StrEnum):
    CONTRACT = "Contract"
    REDUCE = "Reduce"
    POINTWISE = "Pointwise"
    TRANSFER = "Transfer"
    INDEX = "Index"


class Method(StrEnum):
    MAIN = "Main"
    SUB = "Sub"
    TDMA = "Tdma"
    PDMA = "Pdma"
    SWITCH_MAIN = "Switch<Main>"
    SWITCH_SUB = "Switch<Sub>"
    IDENTITY = "Identity"


class Layout(StrictModel):
    chip: mp.Mapping
    cluster: mp.Mapping
    slice: mp.Mapping
    lane: mp.Mapping
    element: mp.Mapping

    @property
    def levels(self) -> tuple[mp.Mapping, ...]:
        return self.chip, self.cluster, self.slice, self.lane, self.element


def require_decision(value: None) -> None:
    raise PlanError(f"expected a concrete decision, received {value}")


Decided: TypeAlias = Annotated[None, AfterValidator(require_decision)]
Undecided: TypeAlias = None
State = TypeVar("State")
T = TypeVar("T")
Slot = T | State
Name = Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]


class Tensor(StrictModel, Generic[State]):
    id: Name
    dtype: mp.Scalar
    axes: dict[Name, PositiveInt] = Field(min_length=1)
    memory: Slot[MemorySpace, State]
    space: Slot[Layout, State]

    @property
    def elements(self) -> int:
        return math.prod(self.axes.values())

    @property
    def volume(self) -> int:
        return self.dtype.byte_size(self.elements)


class Op(StrictModel, Generic[State]):
    id: Name
    kind: Kind
    inputs: tuple[Name, ...] = Field(min_length=1)
    outputs: tuple[Name, ...] = Field(min_length=1)
    reduce_axes: tuple[Name, ...]
    dtype: mp.Scalar
    method: Slot[Method, State]
    sequence: Slot[mp.Mapping, State]
    stage: Name | None = None
    ports: dict[Name, Layout] = Field(default_factory=dict)
    routes: dict[Name, Method] = Field(default_factory=dict)


class Capture(StrictModel):
    visa: str
    params: dict[str, int]
    bindings: dict[Name, tuple[Name, ...]]
    shifts: dict[Name, tuple[int, ...]] = Field(default_factory=dict)


class Plan(StrictModel, Generic[State]):
    chips: PositiveInt
    tensors: tuple[Tensor[State], ...] = Field(min_length=1)
    ops: tuple[Op[State], ...] = Field(min_length=1)
    capture: Capture | None = None

    @model_validator(mode="after")
    def graph(self) -> Self:
        tensors = {t.id: t for t in self.tensors}
        ops = {o.id for o in self.ops}
        if (
            len(tensors) != len(self.tensors)
            or len(ops) != len(self.ops)
            or ops.intersection(tensors)
        ):
            raise PlanError("duplicate plan identifier")
        pending = {name for op in self.ops for name in op.outputs}
        if len(pending) != sum(len(op.outputs) for op in self.ops):
            raise PlanError("multiple writers")
        used = set[str]()
        for op in self.ops:
            used.update((*op.inputs, *op.outputs))
            if not used <= tensors.keys() or pending.intersection(op.inputs):
                raise PlanError(f"{op.id}: unknown or forward reference")
            if not (op.ports.keys() | op.routes.keys()) <= set(op.inputs):
                raise PlanError(f"{op.id}: unknown port")
            pending.difference_update(op.outputs)
            if any(tensors[name].dtype != op.dtype for name in op.outputs):
                raise PlanError(f"{op.id}: output type mismatch")
            axes = {a for name in op.inputs for a in tensors[name].axes}
            if not set(op.reduce_axes) <= axes or len(set(op.reduce_axes)) != len(op.reduce_axes):
                raise PlanError(f"{op.id}: unknown or repeated reduction axis")
            if bool(op.reduce_axes) != (op.kind in (Kind.CONTRACT, Kind.REDUCE)):
                raise PlanError(f"{op.id}: incompatible reduction")
        if used != tensors.keys():
            raise PlanError("unused tensor")
        return self
