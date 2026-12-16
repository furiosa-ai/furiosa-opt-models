"""Domain-agnostic CP-SAT discrete modulo-scheduling ADTs and top-level solver."""

from __future__ import annotations

from dataclasses import dataclass

from ortools.sat.python import cp_model

from .edges import CspEdgeDemand, CspEdgeTransfer
from .modulo import ObjectiveMetric as ObjectiveMetric
from .modulo import configure_solver
from .objective import SolveBounds, add_objective, compact_asap, extract_shapes
from .rules import ShiftScope as ShiftScope
from .rules import add_rules, build_vars
from .warmstart import add_warmstart_hint

__all__ = [
    "CspAllowed", "CspCapacity", "CspDemand", "CspDuration", "CspEdgeDemand", "CspEdgeTransfer",
    "CspFeasible", "CspLinearEquality", "CspModelInvalid", "CspOptimal", "CspOutcome",
    "CspPrecedence", "CspProvenInfeasible", "CspShapeResult", "CspSpec", "CspUnknown",
    "ObjectiveMetric", "ShiftScope", "solve_csp",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class CspDuration:
    """Discrete duration lookup `end[op, shape] - start[op, shape] == table[choice[op]]`."""

    name: str
    operation: int
    shape: int
    table: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class CspPrecedence:
    """Modulo precedence `end[p, s] - start[c, s] <= (shift[p] - shift[c] + distance) * period`."""

    name: str
    producer: int
    consumer: int
    shape: int
    distance: int = 0
    shift_scope: ShiftScope = ShiftScope.BOTH


@dataclass(frozen=True, slots=True)
class CspDemand:
    """Resource load over `[begin, max(ends)]` (`begin=None` => `0`, `ends=()` => `period`)."""

    begin: int | None
    ends: tuple[int, ...]
    amount: int
    choice: int | None = None
    wrap: bool = False
    operation: int | None = None
    distance: int = 0
    begins: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.choice is not None and self.owner is None:
            raise ValueError("choice-conditioned demand requires an owner")

    @property
    def owner(self) -> int | None:
        return self.operation if self.operation is not None else self.begin

    @property
    def is_static(self) -> bool:
        return self.begin is None and not self.begins and not self.ends

    @property
    def wrap_consumers(self) -> tuple[int, ...]:
        owner = self.owner
        lead = self.begin is not None and self.ends and self.ends[0] == self.begin
        if lead and len(self.ends) > 1:
            return self.ends[1:]
        return tuple(k for k in self.ends if k != owner)


@dataclass(frozen=True, slots=True)
class CspCapacity:
    """Simultaneous resource capacity limit across `[0, period]` for one shape."""

    name: str
    shape: int
    limit: int
    demands: tuple[CspDemand, ...]
    enforce_zero_duration: bool = False


@dataclass(frozen=True, slots=True)
class CspLinearEquality:
    """Linear choice-weight equality between two operations in a binary `CspAllowed` rule."""

    left_weights: tuple[int, ...]
    right_weights: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CspAllowed:
    """Permitted choice tuples across `operations`, optionally encoded via linear equalities."""

    name: str
    operations: tuple[int, ...]
    tuples: tuple[tuple[int, ...], ...] = ()
    equalities: tuple[CspLinearEquality, ...] = ()


@dataclass(frozen=True, slots=True)
class CspSpec:
    """Complete discrete modulo-scheduling CP-SAT specification."""

    num_ops: int
    num_shapes: int
    choice_shift_max: tuple[tuple[int, ...], ...]
    shape_floors: tuple[int, ...]
    durations: tuple[CspDuration, ...] = ()
    precedences: tuple[CspPrecedence, ...] = ()
    capacities: tuple[CspCapacity, ...] = ()
    allowed: tuple[CspAllowed, ...] = ()
    edge_transfers: tuple[CspEdgeTransfer, ...] = ()
    budget_seconds: float = 5.0
    scale: int = 1000
    hint_choices: tuple[int, ...] = ()
    deferred_ops: frozenset[int] = frozenset()
    inner_shift_ops: frozenset[int] = frozenset()
    metric: ObjectiveMetric = ObjectiveMetric.STEADY_STATE_PERIOD
    layers: int = 1

    @property
    def shift_max(self) -> int:
        return max((sm for row in self.choice_shift_max for sm in row), default=0)

    @property
    def cut_ops(self) -> tuple[int, ...]:
        return tuple(
            i for i in range(self.num_ops)
            if i not in self.deferred_ops and i not in self.inner_shift_ops
            and max(self.choice_shift_max[i], default=0) > 0
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class CspShapeResult:
    """Solved integer period and per-operation `[start, end]` timings for one shape."""

    shape: int
    period: int
    starts: tuple[int, ...]
    ends: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CspOptimal:
    """Proved-optimal CP-SAT solution with discrete choices, shifts, timings, and regret bounds."""

    choices: tuple[int, ...]
    shifts: tuple[int, ...]
    shapes: tuple[CspShapeResult, ...]
    dual_lower: float
    primal_upper: float
    scale: int = 1000


@dataclass(frozen=True, slots=True)
class CspFeasible:
    """Feasible but unproved CP-SAT solution with dual lower and primal upper regret bounds."""

    choices: tuple[int, ...]
    shifts: tuple[int, ...]
    shapes: tuple[CspShapeResult, ...]
    dual_lower: float
    primal_upper: float
    scale: int = 1000


@dataclass(frozen=True, slots=True)
class CspProvenInfeasible:
    """Proven-unsatisfiable CP-SAT outcome carrying participating constraint names."""

    constraints: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CspUnknown:
    """Budget-exhausted CP-SAT outcome preserving the solver's dual lower bound."""

    lower_bound: float


@dataclass(frozen=True, slots=True)
class CspModelInvalid:
    """Malformed CP-SAT specification rejected before search."""

    reason: str


CspOutcome = CspOptimal | CspFeasible | CspProvenInfeasible | CspUnknown | CspModelInvalid


def solve_csp(spec: CspSpec) -> CspOutcome:
    """Solves `spec` with explicit 5-way status mapping, warm start, and ASAP compaction."""
    if spec.scale <= 0 or spec.layers <= 0 or spec.num_ops < 0 or spec.num_shapes < 0:
        return CspModelInvalid("spec parameters must be valid positive bounds")
    if spec.num_ops == 0:
        for cap in spec.capacities:
            static_load = sum(d.amount for d in cap.demands if d.amount > 0 and d.choice is None)
            if static_load > cap.limit:
                return CspProvenInfeasible(constraints=(cap.name,))
        empty_shapes = tuple(CspShapeResult(s, 0, (), ()) for s in range(spec.num_shapes))
        return CspOptimal((), (), empty_shapes, 1.0, 1.0, spec.scale)

    model = cp_model.CpModel()
    mv = build_vars(model, spec)
    add_rules(model, spec, mv)

    floors = [max(1, spec.shape_floors[s]) for s in range(spec.num_shapes)]
    target = add_objective(model, spec, mv, floors)
    warm: cp_model.CpSolver | None = None
    if (spec.num_ops > 6 or spec.shift_max > 0) and len(spec.hint_choices) == spec.num_ops:
        warm = add_warmstart_hint(model, spec, mv, target.regret, floors)

    compact_s = min(0.4, spec.budget_seconds * 0.15) if spec.budget_seconds >= 0.5 else 0.0
    solver = configure_solver(spec.num_ops, max(0.05, spec.budget_seconds - compact_s))
    status = solver.solve(model)
    if status == cp_model.MODEL_INVALID:
        return CspModelInvalid(reason=model.validate() or "invalid CP-SAT model")
    if status == cp_model.INFEASIBLE:
        cons = (
            *(c.name for c in spec.capacities), *(p.name for p in spec.precedences),
            *(a.name for a in spec.allowed),
        )  # fmt: skip
        return CspProvenInfeasible(constraints=cons or ("infeasible",))
    if status == cp_model.UNKNOWN:
        lb = target.lower_regret(float(solver.best_objective_bound), spec.scale)
        if warm is not None:
            primal = float(warm.value(target.regret)) / spec.scale
            choices, shifts, shapes = extract_shapes(spec, mv, warm, CspShapeResult)
            return CspFeasible(choices, shifts, shapes, min(lb, primal), primal, spec.scale)
        return CspUnknown(lower_bound=lb)

    primal = float(solver.value(target.regret)) / spec.scale
    dual = min(target.lower_regret(float(solver.best_objective_bound), spec.scale), primal)
    bounds = SolveBounds(dual_lower=dual, primal_upper=primal, optimal=status == cp_model.OPTIMAL)
    compacted = compact_asap(model, spec, mv, target.regret, solver)
    choices, shifts, shapes = extract_shapes(spec, mv, compacted, CspShapeResult)
    cls = CspOptimal if bounds.optimal else CspFeasible
    return cls(choices, shifts, shapes, bounds.dual_lower, bounds.primal_upper, spec.scale)
