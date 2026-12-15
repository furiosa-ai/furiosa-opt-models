"""CP-SAT objective builders (steady-state and finite latency), warm starts, and compaction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .modulo import ModelVars, ObjectiveMetric, add_eq_if, configure_solver

if TYPE_CHECKING:
    from . import CspCapacity, CspShapeResult, CspSpec

__all__ = [
    "ObjectiveTarget",
    "ScaledCap",
    "SolveBounds",
    "add_objective",
    "compact_asap",
    "extract_shapes",
    "peak_over",
]


@dataclass(frozen=True, slots=True)
class ScaledCap:
    """One `limit > 1` capacity constraint pre-scaled for fixed operation choices."""

    limit: int
    static_load: int
    local_demands: dict[int, int]
    span_demands: tuple[tuple[int | None, tuple[int, ...], int], ...]
    by_begin: dict[int, tuple[tuple[tuple[int, ...], int], ...]]

    @classmethod
    def from_rule(cls, rule: CspCapacity, picks: Sequence[int]) -> ScaledCap:
        """Pre-scales one `limit > 1` capacity constraint using `capacity.py` GCD rounding."""
        g = math.gcd(rule.limit, *(d.amount for d in rule.demands if d.amount > 0)) or 1
        g = (rule.limit + 65535) // 65536 if rule.limit // g > 65536 else g
        static_load, local_map = 0, dict[int, int]()
        span_map: dict[tuple[int | None, tuple[int, ...]], int] = {}
        for d in rule.demands:
            if d.amount <= 0 or (
                d.choice is not None and d.owner is not None and d.choice != picks[d.owner]
            ):
                continue
            amt = (d.amount + g - 1) // g
            if d.is_static:
                static_load += amt
            elif d.begin is not None and d.ends == (d.begin,):
                local_map[d.begin] = local_map.get(d.begin, 0) + amt
            else:
                span_map[(d.begin, d.ends)] = span_map.get((d.begin, d.ends), 0) + amt
        spans = tuple((b, es, a) for (b, es), a in span_map.items())
        grouped: dict[int, list[tuple[tuple[int, ...], int]]] = {}
        for beg, es, amt in spans:
            if beg is not None:
                grouped.setdefault(beg, []).append((es, amt))
        return cls(
            rule.limit // g,
            static_load,
            local_map,
            spans,
            {k: tuple(v) for k, v in grouped.items()},
        )


def peak_over(intervals: Sequence[tuple[int, int, int]]) -> int:
    """Returns exact peak simultaneous load over `(start, end, amount)` half-open spans."""
    events = [ev for s, e, a in intervals if e > s and a > 0 for ev in ((s, a), (e, -a))]
    events.sort(key=lambda pair: (pair[0], pair[1]))
    cur, best = 0, 0
    for _, delta in events:
        cur += delta
        best = max(best, cur)
    return best


@dataclass(frozen=True, slots=True)
class SolveBounds:
    """Solver-reported dual lower bound, primal upper bound, and optimality flag."""

    dual_lower: float
    primal_upper: float
    optimal: bool


@dataclass(frozen=True, slots=True)
class ObjectiveTarget:
    """Primary minimax regret variable and secondary tie-break divisor."""

    regret: cp_model.IntVar
    tie_scale: int = 1

    def lower_regret(self, raw_bound: float, scale: int) -> float:
        if not math.isfinite(raw_bound):
            return 0.0
        if self.tie_scale <= 1:
            return max(0.0, raw_bound / scale)
        return max(0.0, (math.ceil(raw_bound - 1e-6) // self.tie_scale) / scale)


def add_objective(
    model: cp_model.CpModel,
    spec: CspSpec,
    mv: ModelVars,
    floors: Sequence[int],
) -> ObjectiveTarget:
    """Adds minimax regret `z` with a sub-tick tie-breaker against unnecessary compute cuts."""
    cut_ops = spec.cut_ops
    tie_scale = sum(max(spec.choice_shift_max[i], default=0) for i in cut_ops) + 1
    outer_smax = max(
        (
            max(spec.choice_shift_max[i], default=0)
            for i in range(spec.num_ops)
            if i not in spec.inner_shift_ops
        ),
        default=0,
    )
    layers = max(1, spec.layers)
    if spec.metric is ObjectiveMetric.STEADY_STATE_PERIOD or outer_smax == 0:
        z_max = max(
            spec.scale,
            *(mv.horizons[s] * spec.scale // floors[s] + 1 for s in range(spec.num_shapes)),
        )
        z = model.new_int_var(0, z_max, "Z")
        for s in range(spec.num_shapes):
            model.add(mv.periods[s] * spec.scale <= z * floors[s])
    else:
        outer_shifts = [mv.shifts[i] for i in range(spec.num_ops) if i not in spec.inner_shift_ops]
        any_shift = model.new_bool_var("any_shift")
        model.add(sum(outer_shifts) >= any_shift)
        model.add(sum(outer_shifts) <= len(outer_shifts) * outer_smax * any_shift)

        shift_lits: dict[tuple[int, int], cp_model.IntVar] = {}
        for i in range(spec.num_ops):
            op_smax = 0 if i in spec.inner_shift_ops else max(spec.choice_shift_max[i], default=0)
            if op_smax > 0:
                row = [model.new_bool_var(f"shl_{i}_{k}") for k in range(op_smax + 1)]
                model.add_exactly_one(row)
                model.add(mv.shifts[i] == sum(k * lit for k, lit in enumerate(row)))
                for k, lit in enumerate(row):
                    shift_lits[(i, k)] = lit

        z_max = max(
            spec.scale,
            *(
                (outer_smax + layers) * mv.horizons[s] * spec.scale // (layers * floors[s]) + 1
                for s in range(spec.num_shapes)
            ),
        )
        z = model.new_int_var(0, z_max, "Z")
        for s in range(spec.num_shapes):
            hor = mv.horizons[s]
            per_s = mv.periods[s]
            pro = model.new_int_var(0, outer_smax * hor, f"pro_{s}")
            epi = model.new_int_var(0, hor, f"epi_{s}")
            model.add(pro <= outer_smax * hor * any_shift)
            model.add(epi <= per_s)
            model.add(epi >= per_s - hor * any_shift)
            for i in range(spec.num_ops):
                op_smax = (
                    0 if i in spec.inner_shift_ops else max(spec.choice_shift_max[i], default=0)
                )
                if op_smax == 0:
                    model.add(epi >= mv.ends[(i, s)])
                else:
                    sp = model.new_int_var(0, op_smax * hor, f"sp_{i}_{s}")
                    for k in range(op_smax + 1):
                        add_eq_if(model, sp, k * per_s, shift_lits[(i, k)], op_smax * hor)
                    model.add(pro >= sp - mv.starts[(i, s)])
                    model.add(epi >= mv.ends[(i, s)] - sp)
            total_s = pro + (layers - 1) * per_s + epi
            model.add(total_s * spec.scale <= z * (layers * floors[s]))
    if tie_scale > 1:
        model.minimize(z * tie_scale + sum(mv.shifts[i] for i in cut_ops))
    else:
        model.minimize(z)
    return ObjectiveTarget(z, tie_scale)


def compact_asap(
    model: cp_model.CpModel,
    spec: CspSpec,
    mv: ModelVars,
    z: cp_model.IntVar,
    first: cp_model.CpSolver,
) -> cp_model.CpSolver:
    """Pins optimal regret and per-shape periods, then minimizes shifts, durations, and starts."""
    p_vals = [int(first.value(mv.periods[s])) for s in range(spec.num_shapes)]
    model.add(z <= int(first.value(z)))
    if spec.metric is ObjectiveMetric.STEADY_STATE_PERIOD:
        for s, val in enumerate(p_vals):
            model.add(mv.periods[s] <= val)
    cut_ops = spec.cut_ops
    if cut_ops:
        cap = sum(int(first.value(mv.shifts[i])) for i in cut_ops)
        model.add(sum(mv.shifts[i] for i in cut_ops) <= cap)
    for i in range(spec.num_ops):
        model.add_hint(mv.choices[i], int(first.value(mv.choices[i])))
        model.add_hint(mv.shifts[i], int(first.value(mv.shifts[i])))
        for s in range(spec.num_shapes):
            model.add_hint(mv.starts[(i, s)], int(first.value(mv.starts[(i, s)])))
    shift_w = sum(p_vals) * (6 * spec.num_ops + 1) + 1
    tie: cp_model.LinearExprT = (
        sum(mv.shifts[i] for i in cut_ops) * shift_w
        + sum(mv.shifts) * shift_w
        + sum(mv.periods)
        + sum(mv.durs[(i, s)] * 4 for i in range(spec.num_ops) for s in range(spec.num_shapes))
        + sum(
            mv.starts[(i, s)] + mv.ends[(i, s)]
            for i in range(spec.num_ops)
            for s in range(spec.num_shapes)
        )
    )
    model.minimize(tie)
    sec = configure_solver(spec.num_ops, min(0.4, max(0.08, spec.budget_seconds * 0.15)))
    return sec if sec.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE) else first


def extract_shapes(
    spec: CspSpec,
    mv: ModelVars,
    solver: cp_model.CpSolver,
    shape_cls: type[CspShapeResult],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[CspShapeResult, ...]]:
    """Reads solved `(choices, shifts, shapes)` tuples from a solved CP-SAT instance."""
    choices = tuple(int(solver.value(mv.choices[i])) for i in range(spec.num_ops))
    shifts = tuple(int(solver.value(mv.shifts[i])) for i in range(spec.num_ops))
    shapes = tuple(
        shape_cls(
            shape=s,
            period=int(solver.value(mv.periods[s])),
            starts=tuple(int(solver.value(mv.starts[(i, s)])) for i in range(spec.num_ops)),
            ends=tuple(int(solver.value(mv.ends[(i, s)])) for i in range(spec.num_ops)),
        )
        for s in range(spec.num_shapes)
    )
    return choices, shifts, shapes
