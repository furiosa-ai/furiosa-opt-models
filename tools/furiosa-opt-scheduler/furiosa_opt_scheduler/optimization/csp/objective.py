"""CP-SAT 3-tier lexicographic objective and `Solution` extraction."""

from __future__ import annotations

import math
from typing import TypeVar

from ortools.sat.python import cp_model

from .modulo import ModelVars, configure_solver, enforce_if
from .protocol import ProgramLike
from .schema import (
    Bounded,
    MethodSol,
    ObjectiveMetric,
    Optimal,
    Outcome,
    SequenceSol,
    ShapeTiming,
    Solution,
    TensorSol,
)

__all__ = ["add_objective", "compact_and_extract"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)


def add_objective(
    model: cp_model.CpModel, program: ProgramLike[OpT, EdgeT], mv: ModelVars
) -> cp_model.IntVar:
    """Adds primary minimax regret variable `z` for steady-state or finite execution latency."""
    obj = program.objective
    targets, scale, layers = obj.target_ticks, max(1, obj.scale), max(1, obj.layers)
    outer_smax = max(
        (cap for op, cap in mv.shift_max.items() if op not in mv.inner_shift), default=0
    )
    if obj.metric is ObjectiveMetric.STEADY_STATE_PERIOD or outer_smax == 0 or layers <= 1:
        z_max = max(
            scale, *(mv.horizons[s] * scale // targets[s] + 1 for s in range(mv.num_shapes))
        )
        z = model.new_int_var(0, z_max, "Z")
        for s in range(mv.num_shapes):
            model.add(mv.periods[s] * scale <= z * targets[s])
        model.minimize(z)
        return z

    outer_ops = tuple(op for op in mv.op_ids if op not in mv.inner_shift and mv.shift_max[op] > 0)
    any_sh = model.new_bool_var("any_sh")
    sh_sum = sum(mv.shifts[op] for op in outer_ops)
    model.add(sh_sum >= any_sh)
    model.add(sh_sum <= sum(mv.shift_max[op] for op in outer_ops) * any_sh)
    sh_lits: dict[tuple[int, int], cp_model.IntVar] = {}
    for op in outer_ops:
        row = [model.new_bool_var(f"shl_{op}_{k}") for k in range(mv.shift_max[op] + 1)]
        model.add_exactly_one(row)
        model.add(mv.shifts[op] == sum(k * lit for k, lit in enumerate(row)))
        for k, lit in enumerate(row):
            sh_lits[(op, k)] = lit

    z_max = max(
        scale,
        *(
            (outer_smax + layers) * mv.horizons[s] * scale // (layers * targets[s]) + 1
            for s in range(mv.num_shapes)
        ),
    )
    z = model.new_int_var(0, z_max, "Z")
    for s in range(mv.num_shapes):
        hor, per_s = mv.horizons[s], mv.periods[s]
        pro = model.new_int_var(0, outer_smax * hor, f"pro_{s}")
        epi = model.new_int_var(0, hor, f"epi_{s}")
        model.add(pro <= outer_smax * hor * any_sh)
        model.add(epi <= per_s)
        model.add(epi >= per_s - hor * any_sh)
        for op in mv.op_ids:
            op_sm = 0 if op in mv.inner_shift else mv.shift_max[op]
            if op_sm == 0:
                model.add(epi >= mv.ends[(op, s)])
            else:
                sp = model.new_int_var(0, op_sm * hor, f"sp_{op}_{s}")
                for k in range(op_sm + 1):
                    enforce_if(model.add(sp == k * per_s), sh_lits[(op, k)])
                model.add(pro >= sp - mv.starts[(op, s)])
                model.add(epi >= mv.ends[(op, s)] - sp)
        model.add((pro + (layers - 1) * per_s + epi) * scale <= z * (layers * targets[s]))
    model.minimize(z)
    return z


def compact_and_extract(
    model: cp_model.CpModel,
    mv: ModelVars,
    z: cp_model.IntVar,
    first: cp_model.CpSolver,
    meta: tuple[int, bool, float],
) -> Outcome:
    """Runs lexicographic `(sum(shift), sum(start))` compaction at `z <= z*` and builds outcome."""
    scale, is_opt, budget = meta
    z_val = int(first.value(z))
    raw_lb = first.best_objective_bound
    dual = max(0.0, raw_lb / scale) if math.isfinite(raw_lb) else 0.0
    primal = z_val / scale
    cur = first
    step_b = min(2.0, max(0.1, budget * 0.15))

    def seed_cur(sol: cp_model.CpSolver) -> None:
        model.clear_hints()
        seen_h: set[int] = set()

        def h(v: cp_model.IntVar) -> None:
            if v.index not in seen_h:
                seen_h.add(v.index)
                model.add_hint(v, int(sol.value(v)))

        for tv in mv.tile_vars.values():
            h(tv)
        for op in mv.op_ids:
            h(mv.layout_vars[op])
            h(mv.method_vars[op])
            h(mv.hoist_vars[op])
            h(mv.shifts[op])
            for s in range(mv.num_shapes):
                h(mv.starts[(op, s)])

    model.add(z <= z_val)
    if max(mv.shift_max.values(), default=0) > 0:
        seed_cur(cur)
        sh_sum = sum(mv.shifts[op] for op in mv.op_ids if mv.shift_max[op] > 0)
        model.minimize(sh_sum)
        s2 = configure_solver(len(mv.op_ids), step_b)
        if s2.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cur = s2
            model.add(sh_sum <= int(cur.value(sh_sum)))
    for s in range(mv.num_shapes):
        model.add(mv.periods[s] <= int(cur.value(mv.periods[s])))
    seed_cur(cur)
    st_sum = sum(mv.starts[(op, s)] for s in range(mv.num_shapes) for op in mv.op_ids)
    model.minimize(st_sum)
    s3 = configure_solver(len(mv.op_ids), step_b)
    if s3.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        cur = s3

    timings = tuple(
        ShapeTiming(
            s,
            int(cur.value(mv.periods[s])),
            {op: int(cur.value(mv.starts[(op, s)])) for op in mv.op_ids},
            {op: int(cur.value(mv.ends[(op, s)])) for op in mv.op_ids},
        )
        for s in range(mv.num_shapes)
    )
    seq_sol = SequenceSol(
        {fid: int(cur.value(tv)) for fid, tv in mv.tile_vars.items()},
        {op: bool(cur.value(mv.hoist_vars[op])) for op in mv.op_ids},
        {op: int(cur.value(mv.shifts[op])) for op in mv.op_ids},
        timings,
    )
    edge_sol: dict[int, int] = {}
    for eid, plits in mv.edge_plan_lits.items():
        for _pair, pidx, lit in plits:
            if int(cur.value(lit)) == 1:
                edge_sol[eid] = pidx
                break
    ten_sol = TensorSol({op: int(cur.value(mv.layout_vars[op])) for op in mv.op_ids}, edge_sol)
    meth_sol = MethodSol({op: int(cur.value(mv.method_vars[op])) for op in mv.op_ids})
    sol = Solution(seq_sol, ten_sol, meth_sol)
    return Optimal(sol, dual, primal) if is_opt else Bounded(sol, dual, primal)
