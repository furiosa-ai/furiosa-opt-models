"""Domain-agnostic scheduling constraints, `Solution`, and `Outcome` ADTs."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "Bounded", "Capacity", "Constraint", "Coupling", "CouplingKind", "Demand", "Guard",
    "MethodSol", "ModelInvalid", "ObjectiveMetric", "Optimal", "Outcome", "Precedence",
    "ProvenInfeasible", "SequenceSol", "ShapeTiming", "ShiftScope", "Solution", "Span",
    "TensorSol", "Unknown",
]  # fmt: skip


class ShiftScope(StrEnum):
    """Which endpoints' modulo shifts participate in a precedence inequality."""

    BOTH, PRODUCER, CONSUMER, NONE = "both", "producer", "consumer", "none"


class ObjectiveMetric(StrEnum):
    """Scheduling objective optimized directly inside CP-SAT."""

    STEADY_STATE_PERIOD = "steady_state_period"
    FINITE_EXECUTION_LATENCY = "finite_execution_latency"


class CouplingKind(StrEnum):
    """Structural coupling kind between two operations' factored decisions."""

    HOIST_EQ = "hoist_eq"


@dataclass(frozen=True, slots=True)
class Span:
    """Occupation interval `[begin, max(ends)]` (`begin=None` => `0`, `ends=()` => `period`)."""

    begin: int | None
    ends: tuple[int, ...]
    begins: tuple[int, ...] = ()
    wrap: bool = False
    distance: int = 0

    @property
    def is_static(self) -> bool:
        return self.begin is None and not self.begins and not self.ends

    def wrap_consumers(self, owner: int | None) -> tuple[int, ...]:
        lead = self.begin is not None and self.ends and self.ends[0] == self.begin
        if lead and len(self.ends) > 1:
            return self.ends[1:]
        return tuple(k for k in self.ends if k != owner)


@dataclass(frozen=True, slots=True)
class Guard:
    """Factored activation predicate over `(tile, layout, method, hoist)` (`None` = any)."""

    tile: int | None = None
    layout: int | None = None
    method: int | None = None
    hoist: bool | None = None

    @property
    def unconditional(self) -> bool:
        return (
            self.tile is None and self.layout is None and self.method is None and self.hoist is None
        )


@dataclass(frozen=True, slots=True)
class Demand:
    """Resource occupation over `span` of size `amount`, gated by `guard` on `owner`."""

    owner: int | None
    span: Span
    amount: int
    guard: Guard = Guard()


@dataclass(frozen=True, slots=True)
class Precedence:
    """Modulo precedence `end[producer, s] - start[consumer, s] <= (shift_diff + dist) * P`."""

    producer: int
    consumer: int
    edge: int | None = None
    distance: int = 0
    scope: ShiftScope = ShiftScope.BOTH


@dataclass(frozen=True, slots=True)
class Capacity:
    """Simultaneous resource capacity limit across `[0, period]` for one `(resource, shape)`."""

    resource: int
    shape: int
    limit: int
    demands: tuple[Demand, ...] = ()
    enforce_zero_duration: bool = False


@dataclass(frozen=True, slots=True)
class Coupling:
    """Factored cross-operation coupling constraint (e.g., paired carry hoisting)."""

    left: int
    right: int
    kind: CouplingKind = CouplingKind.HOIST_EQ


Constraint = Precedence | Capacity | Coupling


@dataclass(frozen=True, slots=True)
class ShapeTiming:
    """Solved integer period and per-operation `[start, end]` ticks for one corner shape."""

    shape: int
    period: int
    starts: PyMapping[int, int]
    ends: PyMapping[int, int]


@dataclass(frozen=True, slots=True)
class SequenceSol:
    """Solved sequence decisions: per-fold tile, per-op hoist/shift, and per-shape timings."""

    tiles: PyMapping[int, int]
    hoists: PyMapping[int, bool]
    shifts: PyMapping[int, int]
    timings: tuple[ShapeTiming, ...]


@dataclass(frozen=True, slots=True)
class TensorSol:
    """Solved tensor decisions: per-op layout index and active edge transfer plan indices."""

    layouts: PyMapping[int, int]
    edges: PyMapping[int, int]


@dataclass(frozen=True, slots=True)
class MethodSol:
    """Solved execution method index per operation."""

    methods: PyMapping[int, int]


@dataclass(frozen=True, slots=True)
class Solution:
    """Direct 3-axis solution `(sequence, tensor, method)` with zero flat choice indices."""

    sequence: SequenceSol
    tensor: TensorSol
    method: MethodSol


@dataclass(frozen=True, slots=True)
class Optimal:
    solution: Solution
    dual: float
    primal: float


@dataclass(frozen=True, slots=True)
class Bounded:
    solution: Solution
    dual: float
    primal: float


@dataclass(frozen=True, slots=True)
class ProvenInfeasible:
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unknown:
    dual: float


@dataclass(frozen=True, slots=True)
class ModelInvalid:
    reason: str


Outcome = Optimal | Bounded | ProvenInfeasible | Unknown | ModelInvalid
