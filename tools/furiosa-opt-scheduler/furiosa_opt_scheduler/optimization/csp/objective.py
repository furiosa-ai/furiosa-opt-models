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
    "ObjectiveTarget", "ScaledCap", "SolveBounds",
    "add_objective", "compact_asap", "extract_shapes", "peak_over",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class ScaledCap:
    """One `limit > 1` capacity constraint pre-scaled for fixed operation choices."""

    limit: int
    static_load: int
    local_demands: dict[int, int]
    span_demands: tuple[tuple[int | None, tuple[int, ...], tuple[int, ...], int], ...]
    by_begin: dict[int, tuple[tuple[tuple[int, ...], int], ...]]

    @staticmethod
    def from_rule(rule: CspCapacity, picks: Sequence[int]) -> ScaledCap:
        """Pre-scales one `limit > 1` capacity constraint using exact `math.gcd` scaling."""
        g = math.gcd(rule.limit, *(d.amount for d in rule.demands if d.amount > 0)) or 1
        static_load, local_map = 0, dict[int, int]()
        span_map: dict[tuple[int | None, tuple[int, ...], tuple[int, ...]], int] = {}
        for d in rule.demands:
            if d.amount <= 0 or (
                d.choice is not None and d.owner is not None and d.choice != picks[d.owner]
            ):
                continue
            amt = d.amount // g
            if d.is_static:
                static_load += amt
            elif not d.begins and d.begin is not None and d.ends == (d.begin,):
                local_map[d.begin] = local_map.get(d.begin, 0) + amt
            else:
                key = (d.begin, d.begins, d.ends)
                span_map[key] = span_map.get(key, 0) + amt
        spans = tuple((b, bs, es, a) for (b, bs, es), a in span_map.items())
        grouped: dict[int, list[tuple[tuple[int, ...], int]]] = {}
        for beg, bs, es, amt in spans:
            if beg is not None and not bs:
                grouped.setdefault(beg, []).append((es, amt))
        return ScaledCap(
            rule.limit // g, static_load, local_map, spans,
            {k: tuple(v) for k, v in grouped.items()},
        )  # fmt: skip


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
    model: cp_model.CpModel, spec: CspSpec, mv: ModelVars, floors: Sequence[int],
) -> ObjectiveTarget:  # fmt: skip
    """Adds primary minimax regret `z` (steady-state period or finite-execution latency)."""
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
            hor, per_s = mv.horizons[s], mv.periods[s]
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
            model.add((pro + (layers - 1) * per_s + epi) * spec.scale <= z * (layers * floors[s]))
    if spec.cut_ops:
        any_cut, cut_sum = model.new_bool_var("any_cut"), sum(mv.shifts[i] for i in spec.cut_ops)
        max_c = sum(max(spec.choice_shift_max[i], default=0) for i in spec.cut_ops)
        model.add(cut_sum >= any_cut)
        model.add(cut_sum <= max_c * any_cut)
        model.minimize(z * 2 + any_cut)
        return ObjectiveTarget(z, 2)
    model.minimize(z)
    return ObjectiveTarget(z, 1)


def compact_asap(
    model: cp_model.CpModel, spec: CspSpec, mv: ModelVars,
    z: cp_model.IntVar, first: cp_model.CpSolver,
) -> cp_model.CpSolver:  # fmt: skip
    """Runs lexicographic `sum(shifts)`, `sum(start | shift==0)`, and `sum(start)` at `z <= z*`."""

    def seed_hints(solver: cp_model.CpSolver) -> None:
        model.clear_hints()
        for i in range(spec.num_ops):
            model.add_hint(mv.choices[i], int(solver.value(mv.choices[i])))
            model.add_hint(mv.shifts[i], int(solver.value(mv.shifts[i])))
            for s in range(spec.num_shapes):
                model.add_hint(mv.starts[(i, s)], int(solver.value(mv.starts[(i, s)])))

    cur = first
    model.add(z <= int(cur.value(z)))
    step_budget = min(1.0, max(0.1, spec.budget_seconds * 0.1))
    if spec.shift_max > 0:
        seed_hints(cur)
        wts = [1 if i in spec.deferred_ops else spec.num_ops + 1 for i in range(spec.num_ops)]
        sh_obj = sum(wts[i] * mv.shifts[i] for i in range(spec.num_ops))
        model.minimize(sh_obj)
        s2 = configure_solver(spec.num_ops, step_budget)
        if s2.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cur = s2
        for s in range(spec.num_shapes):
            model.add(mv.periods[s] <= int(cur.value(mv.periods[s])))
        opt_shifts = sum(int(cur.value(sh)) for sh in mv.shifts)
        model.add(sh_obj <= sum(wts[i] * int(cur.value(mv.shifts[i])) for i in range(spec.num_ops)))
        if opt_shifts > 0:
            seed_hints(cur)
            zero_terms: list[cp_model.IntVar] = []
            for i in range(spec.num_ops):
                op_smax = max(spec.choice_shift_max[i], default=0)
                if op_smax == 0:
                    zero_terms.extend(mv.starts[(i, s)] for s in range(spec.num_shapes))
                    continue
                sh_val, pos = int(cur.value(mv.shifts[i])), model.new_bool_var(f"sh_pos_{i}")
                model.add(mv.shifts[i] >= pos)
                model.add(mv.shifts[i] <= op_smax * pos)
                model.add_hint(pos, int(sh_val > 0))
                for s in range(spec.num_shapes):
                    zs = model.new_int_var(0, mv.horizons[s], f"zs_{i}_{s}")
                    model.add(zs >= mv.starts[(i, s)] - mv.horizons[s] * pos)
                    model.add_hint(zs, 0 if sh_val > 0 else int(cur.value(mv.starts[(i, s)])))
                    zero_terms.append(zs)
            model.minimize(sum(zero_terms))
            s2b = configure_solver(spec.num_ops, step_budget)
            if s2b.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                cur = s2b
                model.add(sum(zero_terms) <= sum(int(cur.value(t)) for t in zero_terms))
    else:
        for s in range(spec.num_shapes):
            model.add(mv.periods[s] <= int(cur.value(mv.periods[s])))
    seed_hints(cur)
    model.minimize(sum(mv.starts.values()))
    s3 = configure_solver(spec.num_ops, step_budget)
    return s3 if s3.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE) else cur


def extract_shapes(
    spec: CspSpec, mv: ModelVars, solver: cp_model.CpSolver, shape_cls: type[CspShapeResult],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[CspShapeResult, ...]]:  # fmt: skip
    """Reads solved `(choices, shifts, shapes)` tuples from a solved CP-SAT instance."""
    choices = tuple(int(solver.value(mv.choices[i])) for i in range(spec.num_ops))
    shifts = tuple(int(solver.value(mv.shifts[i])) for i in range(spec.num_ops))
    shapes = tuple(
        shape_cls(
            s, int(solver.value(mv.periods[s])),
            tuple(int(solver.value(mv.starts[(i, s)])) for i in range(spec.num_ops)),
            tuple(int(solver.value(mv.ends[(i, s)])) for i in range(spec.num_ops)),
        )
        for s in range(spec.num_shapes)
    )  # fmt: skip
    return choices, shifts, shapes
