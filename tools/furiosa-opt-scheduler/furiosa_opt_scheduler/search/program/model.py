"""Declarative scheduling program ADTs (`Program`, `Envelope`, `Target`, and typed records)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import NamedTuple, NewType

from ...cost import Floor, Shape
from ...ir.schedule import Access, IteratorKind, OpRole, ScheduleIr
from ...ir.work import ComputeUnit
from ...machine import Compiler, Duration, Machine, MemoryContention
from ...optimization import ObjectiveMetric
from ..space.transfer import TransferPlan
from .assignment import Choice, ChoiceId, ShapeCost
from .law import Law

__all__ = [
    "Axis", "AxisRange", "AxisSplit", "AxisSwap", "BoundaryTransfer", "BuildOptions", "Envelope",
    "Objective", "ObjectiveMetric", "Operation", "OperationId", "Parameters", "Program",
    "ShapeId", "Target", "Tensor", "TensorId", "TensorUse", "Variables", "resolve_target",
]  # fmt: skip

OperationId = NewType("OperationId", int)
TensorId = NewType("TensorId", int)
ShapeId = NewType("ShapeId", int)


class AxisRange(NamedTuple):
    """Named runtime axis paired with its continuous integer range."""

    axis: str
    span: range


class TensorUse(NamedTuple):
    """Input tensor reference paired with its memory access pattern."""

    tensor: TensorId
    access: Access


class AxisSwap(NamedTuple):
    """Adjacent outer/inner loop axis pair swapped during interchange."""

    outer: str
    inner: str


@dataclass(frozen=True, slots=True)
class AxisSplit:
    """Spatial-to-temporal axis split (`axis`, `tile`, `count`)."""

    axis: str
    tile: int
    count: str


@dataclass(frozen=True, slots=True)
class Envelope:
    """Continuous runtime axis ranges covered by one compiled bucket-free binary."""

    axes: tuple[AxisRange, ...]

    def __init__(self, axes: Sequence[AxisRange | tuple[str, range]] = ()) -> None:
        normalized = tuple(
            item if isinstance(item, AxisRange) else AxisRange(item[0], item[1]) for item in axes
        )
        object.__setattr__(self, "axes", normalized)

    def corners(self) -> tuple[Shape, ...]:
        """Returns the Cartesian corner `Shape`s spanning this envelope."""
        axis_vals = [
            [(entry.axis, entry.span.start)]
            if len(entry.span) <= 1
            else [(entry.axis, entry.span.start), (entry.axis, entry.span.stop - 1)]
            for entry in self.axes
        ]
        return (
            tuple(Shape(axes=combo) for combo in product(*axis_vals)) if axis_vals else (Shape(()),)
        )


@dataclass(frozen=True, slots=True)
class Target:
    """Hardware physics paired with compiler snapshot debt."""

    machine: Machine
    compiler: Compiler = field(default_factory=Compiler)


def resolve_target(target: Machine | Target) -> Target:
    """Normalizes a `Machine` or `Target` into a `Target`."""
    return target if isinstance(target, Target) else Target(target, Compiler())


@dataclass(frozen=True, slots=True)
class BuildOptions:
    """Optional floor schedule reference, corner targets, and objective metric for `build`."""

    floor_schedule: ScheduleIr | None = None
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()
    metric: ObjectiveMetric = ObjectiveMetric.STEADY_STATE_PERIOD
    layers: int = 1
    tile_envelope: Envelope | None = None


@dataclass(frozen=True, slots=True)
class BoundaryTransfer:
    """Priced SSA-edge transfer required when producer and consumer choices differ."""

    producer: OperationId
    consumer: OperationId
    producer_choice: ChoiceId
    consumer_choice: ChoiceId
    plan: TransferPlan
    costs: tuple[ShapeCost, ...]


@dataclass(frozen=True, slots=True)
class Program:
    """Complete scheduling program assembled by `build`, solved, and independently verified."""

    parameters: Parameters
    variables: Variables
    laws: tuple[Law, ...]
    objective: Objective

    @property
    def constraints(self) -> tuple[Law, ...]:
        """Canonical constraint set over `parameters` and `variables`."""
        return self.laws


@dataclass(frozen=True, slots=True)
class Parameters:
    """Fixed dense-indexed problem data over operations, resources, choices, and shapes."""

    operations: tuple[Operation, ...]
    tensors: tuple[Tensor, ...]
    axes: tuple[Axis, ...]
    resources: tuple[str, ...]
    choices: tuple[tuple[Choice, ...], ...]
    shapes: tuple[tuple[Shape, Floor], ...]
    machine: Machine
    compiler: Compiler = field(default_factory=Compiler)
    edge_transfers: tuple[BoundaryTransfer, ...] = ()


@dataclass(frozen=True, slots=True)
class Operation:
    """One scheduled leaf operation with its iteration axes, tensor uses, and legal units."""

    id: OperationId
    named: str
    op: str
    axes: tuple[tuple[str, IteratorKind], ...]
    inputs: tuple[TensorUse, ...]
    output: TensorId
    legal_units: tuple[ComputeUnit, ...]
    role: OpRole = OpRole.COMPUTE
    inner_shift: bool = False
    tiled_id: int | None = None


@dataclass(frozen=True, slots=True)
class Tensor:
    """One SSA tensor with producer, consumers, bitwidth, and recurrence flag."""

    id: TensorId
    name: str
    producer: OperationId
    consumers: tuple[OperationId, ...]
    axes: tuple[str, ...]
    elem_bits: int
    recurrent: bool


@dataclass(frozen=True, slots=True)
class Axis:
    """Named runtime axis and its maximum capacity across the envelope."""

    name: str
    capacity: int


@dataclass(frozen=True, slots=True)
class Variables:
    """Decision domains for tiles, shifts, and memory contention modes."""

    tile_domains: tuple[tuple[str, tuple[int, ...]], ...]
    shift_max: int = 2
    contention_modes: tuple[MemoryContention, ...] = (
        MemoryContention.UNCONTENDED,
        MemoryContention.CONTENDED,
    )


@dataclass(frozen=True, slots=True)
class Objective:
    """Minimax regret target over steady-state period or finite-execution latency."""

    shape_floors: tuple[tuple[Shape, Floor], ...]
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()
    metric: ObjectiveMetric = ObjectiveMetric.STEADY_STATE_PERIOD
    layers: int = 1
    scale: int = 1000

    def target_duration(self, shape_idx: int) -> Duration:
        """Returns corner `T*(s)` when provided for `shape_idx`, else physical `floor(s)`."""
        shape, fl = self.shape_floors[shape_idx]
        if self.corner_targets:
            by_shape = dict(self.corner_targets)
            if shape in by_shape:
                return by_shape[shape]
        return fl.duration
