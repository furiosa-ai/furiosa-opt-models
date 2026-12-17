"""Clean 4-part `Program(variables, parameters, constraints, objective)` ADTs."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field
from typing import NewType

from ....cost.events import Shape
from ....ir import work
from ....ir.schedule.ir import OpId, ValId
from ....ir.schedule.method import ExecMethod
from ....machine import Compiler, Duration, Interval
from ....optimization.clean_csp.schema import (
    Bounded,
    Constraint,
    MethodSol,
    ModelInvalid,
    ObjectiveMetric,
    Optimal,
    Outcome,
    ProvenInfeasible,
    SequenceSol,
    ShapeTiming,
    ShiftScope,
    Solution,
    TensorSol,
    Unknown,
)
from ..space.tensor import LayoutChoice, TransferPlan
from .law import ResourceId

__all__ = [
    "Bounded", "BuildConfig", "EdgeDomain", "EdgeId", "EdgeKey", "MethodSol", "MethodVars",
    "ModelInvalid", "Objective", "ObjectiveMetric", "OpKey", "Optimal", "Outcome", "Parameters",
    "Program", "ProvenInfeasible", "SequenceSol", "SequenceVars", "ShapeCost", "ShapeTiming",
    "Solution", "TensorSol", "TensorVars", "Unknown", "Variables",
]  # fmt: skip

EdgeId = NewType("EdgeId", int)
OpKey = tuple[int, int, int, bool]
EdgeKey = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """Optional compiler debt, objective metric, layer count, and target floors."""

    compiler: Compiler = field(default_factory=Compiler)
    metric: ObjectiveMetric = ObjectiveMetric.STEADY_STATE_PERIOD
    layers: int = 1
    targets: tuple[Duration, ...] = ()
    scale: int = 1000


@dataclass(frozen=True, slots=True)
class SequenceVars:
    """Axis 1 decision domains: per-fold tiles and per-op hoist/shift metadata."""

    folds: PyMapping[int, tuple[int, ...]]
    hoistable: frozenset[OpId]
    shift_max: PyMapping[OpId, int]
    fold_of: PyMapping[OpId, int | None]
    inner_shift: frozenset[OpId] = frozenset()
    deferred: frozenset[OpId] = frozenset()


@dataclass(frozen=True, slots=True)
class EdgeDomain:
    """Boundary transfer plans keyed strictly by mismatching `(u_layout_idx, w_layout_idx)`."""

    id: EdgeId
    producer: OpId
    consumer: OpId
    val: ValId
    plans: PyMapping[tuple[int, int], tuple[TransferPlan, ...]]
    distance: int = 0
    scope: ShiftScope = ShiftScope.BOTH


@dataclass(frozen=True, slots=True)
class TensorVars:
    """Axis 2 decision domains: per-op `LayoutChoice`s and compact mismatch `EdgeDomain`s."""

    layouts: PyMapping[OpId, tuple[LayoutChoice, ...]]
    edges: tuple[EdgeDomain, ...]


@dataclass(frozen=True, slots=True)
class MethodVars:
    """Axis 3 decision domains: per-op legal `ExecMethod`s."""

    methods: PyMapping[OpId, tuple[ExecMethod, ...]]


@dataclass(frozen=True, slots=True)
class Variables:
    """Factored 3-axis decision variables `(sequence, tensor, method)`."""

    op_ids: tuple[OpId, ...]
    sequence: SequenceVars
    tensor: TensorVars
    method: MethodVars


@dataclass(frozen=True, slots=True)
class ShapeCost:
    """Compact 4-field physical cost for one `(op | edge, key, shape)` point."""

    duration: Interval
    output: work.Memory
    scratch: work.Memory
    engines: frozenset[ResourceId]

    @property
    def duration_ticks(self) -> int:
        return math.ceil(self.duration.upper.nanoseconds)

    @property
    def resource_demands(self) -> tuple[tuple[int, int], ...]:
        rows: list[tuple[int, int]] = [(int(r), 1) for r in sorted(self.engines)]
        dm = self.output.dm + self.scratch.dm
        sl = self.output.slice_dm + self.scratch.slice_dm
        trf = self.output.trf + self.scratch.trf
        vrf = self.output.vrf + self.scratch.vrf
        if dm > 0:
            rows.append((int(ResourceId.DM), dm))
        if sl > 0:
            rows.append((int(ResourceId.SLICE_DM), sl))
        if trf > 0:
            rows.append((int(ResourceId.TRF), trf))
        if vrf > 0:
            rows.append((int(ResourceId.VRF), vrf))
        return tuple(rows)


@dataclass(frozen=True, slots=True)
class Parameters:
    """Fixed per-shape pricing tables and horizons indexed directly by `OpId`/`EdgeId`."""

    shapes: tuple[Shape, ...]
    op_costs: PyMapping[OpId, PyMapping[OpKey, tuple[ShapeCost, ...]]]
    edge_costs: PyMapping[EdgeId, PyMapping[EdgeKey, tuple[ShapeCost, ...]]]
    horizons: tuple[int, ...]
    resource_limits: PyMapping[int, int]


@dataclass(frozen=True, slots=True)
class Objective:
    """Minimax regret objective over corner `targets` and execution `layers`."""

    metric: ObjectiveMetric
    targets: tuple[Duration, ...]
    layers: int = 1
    scale: int = 1000

    @property
    def target_ticks(self) -> tuple[int, ...]:
        return tuple(max(1, d.to_ticks()) for d in self.targets)


@dataclass(frozen=True, slots=True)
class Program:
    """Clean 4-part scheduling program consumed directly by `solve_program`."""

    variables: Variables
    parameters: Parameters
    constraints: tuple[Constraint, ...]
    objective: Objective
