"""Pure functional adapter translating `Program` to `optimization.CspSpec` and back."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ... import optimization as opt
from ...machine import Duration
from .. import program as pg
from ..program.assignment import modulo_bounds
from .hints import choose_hints

__all__ = [
    "ModelInvalid", "ProvenInfeasible", "RegionOutcome",
    "RegionSolution", "Unknown", "solve_region",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class RegionSolution:
    """Solved primal assignment and solver bounds for one single-regime `Program`."""

    assignment: pg.Assignment
    dual_lower: float
    primal_upper: float
    optimal: bool


@dataclass(frozen=True, slots=True)
class ProvenInfeasible:
    """Proven-unsatisfiable program outcome carrying participating constraint names."""

    constraints: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unknown:
    """Time-budget-exhausted outcome preserving the solver's dual lower bound."""

    lower_bound: float


@dataclass(frozen=True, slots=True)
class ModelInvalid:
    """Malformed scheduling program rejected before search."""

    reason: str


RegionOutcome = RegionSolution | ProvenInfeasible | Unknown | ModelInvalid


def solve_region(program: pg.Program, budget: Duration) -> RegionOutcome:
    """Solves a single-regime `Program` via `optimization.solve_csp`."""
    params = program.parameters
    if not params.operations:
        for entry in program.laws:
            if isinstance(entry, pg.law.Capacity):
                load = sum(d.amount for d in entry.demands if d.amount > 0 and d.choice is None)
                if load > entry.limit:
                    return ProvenInfeasible(constraints=(entry.name,))
        empty = pg.Assignment(
            tuple((a.name, 1) for a in params.axes), tuple(a.name for a in params.axes), (), (),
            tuple(pg.ShapeTiming(s, Duration.ZERO, (), ()) for s in range(len(params.shapes))),
        )  # fmt: skip
        return RegionSolution(empty, 1.0, 1.0, True)

    def to_csp_allowed(entry: pg.law.Allowed) -> opt.CspAllowed:
        choices = params.choices
        if len(entry.operations) == 2 and entry.kind == pg.AllowedKind.TILE_LOCK:
            o0, o1 = entry.operations
            eq = opt.CspLinearEquality(
                tuple(c.tile for c in choices[o0]), tuple(c.tile for c in choices[o1])
            )
            return opt.CspAllowed(entry.name, entry.operations, equalities=(eq,))
        if len(entry.operations) == 2 and entry.kind == pg.AllowedKind.GROUP_LOCK:
            o0, o1 = entry.operations
            eq = opt.CspLinearEquality(
                tuple(c.group_rows for c in choices[o0]), tuple(c.group_rows for c in choices[o1])
            )
            return opt.CspAllowed(entry.name, entry.operations, equalities=(eq,))
        if len(entry.operations) == 2 and entry.kind == pg.AllowedKind.CARRY_HOIST:
            o0, o1 = entry.operations
            eq_h = opt.CspLinearEquality(
                tuple(int(ch.hoisted) for ch in choices[o0]),
                tuple(int(ch.hoisted) for ch in choices[o1]),
            )
            eq_t = opt.CspLinearEquality(
                tuple(ch.tile for ch in choices[o0]), tuple(ch.tile for ch in choices[o1])
            )
            return opt.CspAllowed(entry.name, entry.operations, equalities=(eq_h, eq_t))
        return opt.CspAllowed(entry.name, entry.operations, tuples=entry.tuples)

    n_ops, n_shapes = len(params.operations), len(params.shapes)
    choice_shift_max = tuple(tuple(ch.shift_max for ch in chs) for chs in params.choices)
    shape_floors = tuple(
        max(1, program.objective.target_duration(s).to_ticks()) for s in range(n_shapes)
    )
    durations: list[opt.CspDuration] = []
    precedences: list[opt.CspPrecedence] = []
    capacities: list[opt.CspCapacity] = []
    allowed: list[opt.CspAllowed] = []
    for entry in program.laws:
        match entry:
            case pg.law.Duration():
                table = tuple((cid, math.ceil(iv.upper.nanoseconds)) for cid, iv in entry.table)
                durations.append(opt.CspDuration(entry.name, entry.operation, entry.shape, table))
            case pg.law.Precedence():
                precedences.append(
                    opt.CspPrecedence(
                        entry.name, entry.producer, entry.consumer,
                        entry.shape, entry.distance, entry.shift_scope,
                    )
                )  # fmt: skip
            case pg.law.Capacity():
                dems = tuple(
                    opt.CspDemand(
                        begin=d.begin, ends=d.ends, amount=d.amount, choice=d.choice,
                        wrap=d.wrap, operation=d.operation, distance=d.distance, begins=d.begins,
                    )
                    for d in entry.demands
                )  # fmt: skip
                capacities.append(
                    opt.CspCapacity(
                        entry.name, entry.shape, entry.limit, dems,
                        pg.ResourceId(entry.resource).is_memory,
                    )
                )  # fmt: skip
            case pg.law.Allowed():
                allowed.append(to_csp_allowed(entry))

    spec = opt.CspSpec(
        num_ops=n_ops,
        num_shapes=n_shapes,
        choice_shift_max=choice_shift_max,
        shape_floors=shape_floors,
        durations=tuple(durations),
        precedences=tuple(precedences),
        capacities=tuple(capacities),
        allowed=tuple(allowed),
        budget_seconds=max(0.05, budget.microseconds * 1e-6),
        scale=program.objective.scale,
        hint_choices=choose_hints(program),
        deferred_ops=frozenset(i for i, op in enumerate(params.operations) if not op.inputs),
        inner_shift_ops=frozenset(i for i, op in enumerate(params.operations) if op.inner_shift),
        metric=program.objective.metric,
        layers=program.objective.layers,
    )
    outcome = opt.solve_csp(spec)
    match outcome:
        case opt.CspOptimal() | opt.CspFeasible():
            op_choices = tuple(
                pg.OperationChoice(i, pg.ChoiceId(outcome.choices[i]), outcome.shifts[i])
                for i in range(n_ops)
            )
            outer_shifts = tuple(
                0 if params.operations[i].inner_shift else outcome.shifts[i] for i in range(n_ops)
            )
            timings: list[pg.ShapeTiming] = []
            for sh in outcome.shapes:
                pro, epi = modulo_bounds(sh.period, sh.starts, sh.ends, outer_shifts)
                timings.append(
                    pg.ShapeTiming(
                        sh.shape, Duration.from_ticks(sh.period),
                        tuple(Duration.from_ticks(v) for v in sh.starts),
                        tuple(Duration.from_ticks(v) for v in sh.ends),
                        Duration.from_ticks(pro), Duration.from_ticks(epi),
                    )
                )  # fmt: skip
            tid_tile: dict[int, int] = {}
            for c in op_choices:
                if (tid := params.operations[c.operation].tiled_id) is not None:
                    t_val = params.choices[c.operation][int(c.choice)].tile
                    tid_tile[tid] = max(tid_tile.get(tid, 1), t_val)
            axes_t = tuple(
                (ax, tid_tile.get(tid, dom[0] if dom else 1))
                for tid, (ax, dom) in enumerate(program.variables.tile_domains)
            ) or tuple((axis.name, 1) for axis in params.axes)
            t_choices = tuple(
                pg.TensorChoice(int(params.operations[c.operation].output), m.output)
                for c in op_choices
                if (m := params.choices[c.operation][int(c.choice)].mapping) is not None
            )
            assignment = pg.Assignment(
                axes_t, tuple(a.name for a in params.axes), op_choices, t_choices, tuple(timings),
            )  # fmt: skip
            return RegionSolution(
                assignment, outcome.dual_lower, outcome.primal_upper,
                isinstance(outcome, opt.CspOptimal),
            )  # fmt: skip
        case opt.CspProvenInfeasible():
            return ProvenInfeasible(constraints=outcome.constraints)
        case opt.CspUnknown():
            return Unknown(lower_bound=outcome.lower_bound)
        case opt.CspModelInvalid():
            return ModelInvalid(reason=outcome.reason)
