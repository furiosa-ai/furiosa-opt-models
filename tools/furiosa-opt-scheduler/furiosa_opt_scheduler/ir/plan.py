from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Generic, Literal, Self, TypeAlias, TypeVar

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from ..structures.cycle import Clock, PlanError
from . import mapping as mp
from .algebra import Mask, Monoid, Pricing, Stage
from .schema import StrictModel
from .work import MemorySpace

__all__ = [
    "Plan",
    "Undecided",
    "Decided",
    "Tensor",
    "Op",
    "Layout",
    "Partition",
    "Loop",
    "Kind",
    "Method",
    "PlanError",
    "Slot",
    "require_decision",
]


class Kind(StrEnum):
    CONTRACT = "Contract"
    REDUCE = "Reduce"
    POINTWISE = "Pointwise"
    TRANSFER = "Transfer"
    GATHER = "Gather"
    SCATTER = "ScatterAdd"
    ROUTE = "Route"
    TRANSPOSE = "Transpose"
    VIEW = "View"


class Method(StrEnum):
    MAIN = "Main"
    SUB = "Sub"
    TDMA = "Tdma"
    PDMA = "Pdma"
    SWITCH_MAIN = "Switch<Main>"
    SWITCH_SUB = "Switch<Sub>"
    IDENTITY = "Identity"


class Collective(StrEnum):
    ALL_TO_ALL, ALL_GATHER = "AllToAll", "AllGather"
    ALL_REDUCE = "AllReduce"
    REDUCE_SCATTER = "ReduceScatter"
    CLUSTER_SWAP = "ClusterSwap"


class Layout(StrictModel):
    chip: mp.Mapping
    cluster: mp.Mapping
    slice: mp.Mapping
    lane: mp.Mapping
    element: mp.Mapping

    @property
    def levels(self) -> tuple[mp.Mapping, ...]:
        return self.chip, self.cluster, self.slice, self.lane, self.element

    def local_size(self, sizes: dict[str, int], axes: set[str]) -> int:
        size = 1
        for level in (self.lane, self.element):
            factors = mp.to_factors(level, sizes)
            assert factors is not None
            size *= math.prod(f.extent for f in factors if f.axis in axes)
        return size


def require_decision(value: None) -> None:
    raise PlanError(f"expected a concrete decision, received {value}")


Decided: TypeAlias = Annotated[None, AfterValidator(require_decision)]
Undecided: TypeAlias = None
State = TypeVar("State")
T = TypeVar("T")
Slot = T | State
Name = Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
Factors = dict[Name, PositiveInt]


class Partition(StrictModel):
    chip: Factors = Field(default_factory=dict)
    cluster: Factors = Field(default_factory=dict)
    slice: Factors = Field(default_factory=dict)
    lane: Factors = Field(default_factory=dict)
    order: tuple[Name, ...] = ()


class Loop(StrictModel, Generic[State]):
    id: Name
    clock: Clock | None = None
    repeat: PositiveInt = 1
    shard: Name | None = None
    cluster: Name | None = None
    axis: Name
    sizes: dict[Name, tuple[PositiveInt, ...]]
    tile: dict[Name, Slot[PositiveInt, State]]
    pack: tuple[Name, ...] = ()
    step: Factors = Field(default_factory=dict)
    boundary: Slot[Literal["Drain", "Pipeline"], State] = "Drain"

    @model_validator(mode="after")
    def choices(self) -> Self:
        if self.axis not in self.sizes or self.tile.keys() != self.sizes.keys():
            raise PlanError(f"{self.id}: missing tile axis")
        if not set(self.pack) <= self.sizes.keys() - {self.axis} or len(set(self.pack)) != len(
            self.pack
        ):
            raise PlanError(f"{self.id}: invalid packed outer axes")
        for axis, sizes in self.sizes.items():
            if not sizes or len(set(sizes)) != len(sizes) or self.tile[axis] not in (None, *sizes):
                raise PlanError(f"{self.id}: invalid tile domain for {axis}")
        return self


class Tensor(StrictModel, Generic[State]):
    id: Name
    dtype: mp.Scalar
    axes: dict[Name, PositiveInt] = Field(min_length=1)
    memory: Slot[Annotated[MemorySpace, BeforeValidator(MemorySpace.coerce)], State]
    space: Slot[Layout, State]
    partitions: tuple[Partition, ...] = ()

    @property
    def elements(self) -> int:
        return math.prod(self.axes.values())

    @property
    def volume(self) -> int:
        return self.dtype.byte_size(self.elements)


class Op(Pricing, Generic[State]):
    id: Name
    packets: Literal["Sequential", "OwnerInnermost", 1, 2, 3, 4, 7, 8] | None = None
    fused: tuple[Name, ...] = ()
    kind: Kind
    monoid: Monoid | None = None
    collective: Collective | None = None
    local: Name | None = None
    buffers: PositiveInt = 1
    inputs: tuple[Name, ...] = Field(min_length=1)
    outputs: tuple[Name, ...] = Field(min_length=1)
    reduce_axes: tuple[Name, ...]
    dtype: mp.Scalar
    method: Slot[Method, State]
    methods: tuple[Method, ...] = ()
    sequence: Slot[mp.Mapping, State]
    shifts: tuple[int, ...] = Field(default=(0,), min_length=1)
    stage: Name | None = None
    stages: Mask | None = None
    ports: dict[Name, Layout] = Field(default_factory=dict)
    routes: dict[Name, Method] = Field(default_factory=dict)
    loop: Name | None = None
    phase: Literal["before", "window", "body", "after"] = "body"
    carry: dict[Name, Name] = Field(default_factory=dict)
    port_partitions: dict[Name, Partition] = Field(default_factory=dict)
    strip: Factors = Field(default_factory=dict)
    windows: dict[Name, Name] = Field(default_factory=dict)
    offsets: dict[Name, NonNegativeInt] = Field(default_factory=dict)

    def priorities(self: Op[Undecided], index: int) -> tuple[mp.Mapping, ...]:
        if self.sequence is None:
            order = mp.At(index=index)
            return tuple(mp.Shift(axis=order, offset=k) if k else order for k in self.shifts)
        seq = self.sequence
        if isinstance(seq, mp.At) or isinstance(seq, mp.Shift) and isinstance(seq.axis, mp.At):
            return (seq,)
        raise PlanError(f"{self.id}: expected At(order) with optional Shift")


class Plan(StrictModel, Generic[State]):
    chips: PositiveInt
    tensors: tuple[Tensor[State], ...] = Field(min_length=1)
    ops: tuple[Op[State], ...] = Field(min_length=1)
    capture: None = None
    loops: tuple[Loop[State], ...] = ()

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
            move = op.windows or op.kind in (Kind.TRANSFER, Kind.GATHER, Kind.VIEW)
            if move and (op.sfu or op.linear != 1):
                raise PlanError(f"{op.id}: pure moves cannot declare compute work")
            if op.stages and bool(op.stages & Stage.SFU) != bool(op.sfu):
                raise PlanError(f"{op.id}: inconsistent special function mask")
            used.update((*op.inputs, *op.outputs))
            if not used <= tensors.keys() or pending.intersection(op.inputs):
                raise PlanError(f"{op.id}: unknown or forward reference")
            if not (op.ports.keys() | op.routes.keys()) <= set(op.inputs):
                raise PlanError(f"{op.id}: unknown port")
            if op.kind == Kind.VIEW:
                parent, child = tensors[op.inputs[0]], tensors[op.outputs[0]]
                if (
                    (len(op.inputs), len(op.outputs)) != (1, 1)
                    or op.carry
                    or op.ports
                    or op.routes
                    or op.port_partitions
                    or op.strip
                    or parent.dtype != child.dtype
                    or not (child.axes.keys() | op.offsets.keys()) <= parent.axes.keys()
                    or any(
                        op.offsets.get(a, 0) + child.axes.get(a, 1) > n
                        for a, n in parent.axes.items()
                    )
                ):
                    raise PlanError(f"{op.id}: invalid sub-tensor view")
            elif op.offsets:
                raise PlanError(f"{op.id}: offsets require a view")
            for storage, view in op.windows.items():
                if (
                    op.kind not in (Kind.GATHER, Kind.SCATTER, Kind.ROUTE)
                    or storage not in (*op.inputs, *op.outputs)
                    or view not in (op.outputs if storage in op.inputs else op.inputs)
                    or tensors[storage].memory != MemorySpace.HBM
                    or tensors[view].memory not in (None, MemorySpace.DM)
                    or tensors[storage].dtype != tensors[view].dtype
                ):
                    raise PlanError(f"{op.id}: incompatible indexed window")
            pending.difference_update(op.outputs)
            if any(tensors[name].dtype != op.dtype for name in op.outputs):
                raise PlanError(f"{op.id}: output type mismatch")
            axes = {a for name in op.inputs for a in tensors[name].axes}
            if not set(op.reduce_axes) <= axes or len(set(op.reduce_axes)) != len(op.reduce_axes):
                raise PlanError(f"{op.id}: unknown or repeated reduction axis")
            if bool(op.reduce_axes) != (op.kind in (Kind.CONTRACT, Kind.REDUCE, Kind.SCATTER)):
                raise PlanError(f"{op.id}: incompatible reduction")
        if used != tensors.keys():
            raise PlanError("unused tensor")
        if self.loops:
            ids = [loop.id for loop in self.loops]
            if len(set(ids)) != len(ids) or ids != list(dict.fromkeys(op.loop for op in self.ops)):
                raise PlanError("expected ordered logical loops")
            groups = [ids.index(op.loop) for op in self.ops if op.loop is not None]
            if groups != sorted(groups):
                raise PlanError("interleaved loops")
            for loop in self.loops:
                body = [op for op in self.ops if op.loop == loop.id]
                phases = [("before", "window", "body", "after").index(op.phase) for op in body]
                if phases != sorted(phases) or 2 not in phases:
                    raise PlanError(f"{loop.id}: invalid loop phases")
                for op in body:
                    if not op.port_partitions.keys() <= set(op.inputs):
                        raise PlanError(f"{op.id}: invalid input port")
                    for initial, update in op.carry.items():
                        if (
                            initial not in op.inputs
                            or update not in tensors
                            or not any(update in w.outputs and w.phase == "body" for w in body)
                        ):
                            raise PlanError(f"{op.id}: invalid loop recurrence")
                        a, b = tensors[initial], tensors[update]
                        if op.phase != "body" or a.axes != b.axes or a.dtype != b.dtype:
                            raise PlanError(f"{op.id}: incompatible loop recurrence")
        elif any(o.loop or o.carry or o.phase != "body" for o in self.ops):
            raise PlanError("missing loop domain")
        return self
