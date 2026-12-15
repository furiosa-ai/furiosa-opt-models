"""Pure functional adapter translating `Program` to `optimization.CspSpec` and back."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ... import optimization as opt
from ...machine import Duration
from .. import program as pg
from ..program.assignment import modulo_bounds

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
        empty = pg.Assignment(
            tiles=tuple((a.name, 1) for a in params.axes),
            loop_order=tuple(a.name for a in params.axes),
            operations=(),
            tensors=(),
            shapes=tuple(
                pg.ShapeTiming(s, Duration.ZERO, (), ()) for s in range(len(params.shapes))
            ),
        )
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

    def hint_choices() -> tuple[int, ...]:
        axis_cap = {axis.name: axis.capacity for axis in params.axes}
        dom_ext = {
            frozenset(dom): axis_cap.get(
                ax, next(iter(axis_cap.values()), 1) if len(axis_cap) == 1 else 1
            )
            for ax, dom in program.variables.tile_domains
        }
        carry_ops = {
            op
            for entry in program.laws
            if isinstance(entry, pg.law.Allowed) and entry.kind == pg.AllowedKind.CARRY_HOIST
            for op in entry.operations
        }
        dm_lim = min(
            (
                entry.limit
                for entry in program.laws
                if isinstance(entry, pg.law.Capacity) and entry.resource == pg.ResourceId.DM
            ),
            default=params.machine.chip.dm,
        )
        picks: list[int] = []
        for i, chs in enumerate(params.choices):
            tiles = sorted({ch.tile for ch in chs})
            max_ext = dom_ext.get(frozenset(tiles), max(axis_cap.values(), default=1))
            target_tile = next((t for t in tiles if t >= max_ext), tiles[0])
            if target_tile != tiles[0] and any(
                min(
                    (
                        c.costs[0].out_dm + c.costs[0].scratch_dm
                        for c in row
                        if c.tile == target_tile
                    ),
                    default=0,
                )
                > dm_lim // 2
                for row in params.choices
                if any(c.tile == target_tile for c in row)
            ):
                target_tile = tiles[0]
            cand = [ch for ch in chs if ch.tile == target_tile] or list(chs)
            want_h = i in carry_ops and max_ext <= target_tile and any(ch.hoisted for ch in cand)
            h_cand = [ch for ch in cand if ch.hoisted == want_h] or cand
            chosen = (
                next((ch for ch in h_cand if ch.shift_max > 0), h_cand[0])
                if params.operations[i].inner_shift
                else h_cand[0]
            )
            picks.append(int(chosen.id))
        return tuple(picks)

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
                        entry.name,
                        entry.producer,
                        entry.consumer,
                        entry.shape,
                        entry.distance,
                        entry.shift_scope,
                    )
                )
            case pg.law.Capacity():
                dems = tuple(
                    opt.CspDemand(
                        begin=d.begin, ends=d.ends, amount=d.amount, choice=d.choice,
                        wrap=d.wrap, operation=d.operation, distance=d.distance,
                    )
                    for d in entry.demands
                )  # fmt: skip
                capacities.append(opt.CspCapacity(entry.name, entry.shape, entry.limit, dems))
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
        hint_choices=hint_choices(),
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
            for shape_res in outcome.shapes:
                prologue, epilogue = modulo_bounds(
                    shape_res.period, shape_res.starts, shape_res.ends, outer_shifts
                )
                timings.append(
                    pg.ShapeTiming(
                        shape=shape_res.shape,
                        period=Duration.from_ticks(shape_res.period),
                        starts=tuple(Duration.from_ticks(v) for v in shape_res.starts),
                        ends=tuple(Duration.from_ticks(v) for v in shape_res.ends),
                        prologue=Duration.from_ticks(prologue),
                        epilogue=Duration.from_ticks(epilogue),
                    )
                )
            chosen_tile = max(
                (params.choices[c.operation][int(c.choice)].tile for c in op_choices), default=1
            )
            axes_t = tuple(
                (ax, chosen_tile if len(dom) > 1 else (dom[0] if dom else 1))
                for ax, dom in program.variables.tile_domains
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
