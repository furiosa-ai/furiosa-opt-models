"""CP-SAT 3-tier lexicographic objective and executable-rank `Solution` extraction."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from typing import TypeVar

from ortools.sat.python import cp_model

from .modulo import ModelVars, configure_solver, enforce_if
from .protocol import GuardLike, ProgramLike
from .schema import BlockPath, Bounded, Optimal, Outcome, SolvedTiming, SolvedWitness

__all__ = ["add_engine_load_cuts", "add_objective", "compact_and_extract"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
SolT = TypeVar("SolT")


def add_engine_load_cuts(
    model: cp_model.CpModel,
    program: ProgramLike[OpT, EdgeT, SolT],
    mv: ModelVars,
    op_key_lits: PyMapping[int, Sequence[tuple[tuple[int, int, int, bool], cp_model.IntVar]]],
) -> None:
    """Adds exact `periods[s] >= sum(active_dur)` valid inequalities for exclusive engines."""
    params = program.parameters
    raw_by_int = {int(oid): oid for oid in program.variables.op_ids}

    def guard_matches(guard: GuardLike, key: tuple[int, int, int, bool]) -> bool:
        t_v, lu, mu, ho = key
        return (
            (guard.tile is None or guard.tile == t_v)
            and (guard.layout is None or guard.layout == lu)
            and (guard.method is None or guard.method == mu)
            and (guard.hoist is None or guard.hoist == ho)
        )

    for cap in program.constraints:
        if cap.constraint_kind != "capacity":
            continue
        if (
            cap.limit != 1
            or cap.enforce_zero_duration
            or not all(
                not d.span.is_static
                and not d.span.wrap
                and d.amount == 1
                and d.span.begin is not None
                and d.span.ends == (d.span.begin,)
                for d in cap.demands
            )
        ):
            continue
        rid, s = cap.resource, cap.shape
        by_owner: dict[int, list[GuardLike]] = {}
        for d in cap.demands:
            if d.owner is not None:
                by_owner.setdefault(d.owner, []).append(d.guard)
        terms: list[cp_model.LinearExprT] = []
        for oid, guards in by_owner.items():
            tbl = params.op_costs[raw_by_int[oid]]
            for key, klit in op_key_lits[oid]:
                if (dur := tbl[key][s].duration_ticks) > 0 and any(
                    guard_matches(g, key) for g in guards
                ):
                    terms.append(dur * klit)
        for ei, (act, dur_e, hi_d) in enumerate(mv.edge_loads.get((rid, s), ())):
            if isinstance(dur_e, int):
                if dur_e > 0:
                    terms.append(dur_e * act)
            elif hi_d > 0:
                el = model.new_int_var(0, hi_d, f"elc_{rid}_{s}_{ei}")
                enforce_if(model.add(el == dur_e), act)
                enforce_if(model.add(el == 0), act.negated())
                terms.append(el)
        if terms:
            model.add(mv.periods[s] >= sum(terms))


def add_objective(
    model: cp_model.CpModel, program: ProgramLike[OpT, EdgeT, SolT], mv: ModelVars
) -> cp_model.IntVar:
    """Adds primary minimax regret variable `z` for steady-state or finite execution latency."""
    obj = program.objective
    targets, scale, layers = obj.target_ticks, max(1, obj.scale), max(1, obj.layers)
    outer_smax = max(
        (cap for op, cap in mv.shift_max.items() if op not in mv.inner_shift), default=0
    )
    if obj.metric != "steady_state_period" and layers <= 1:
        for op in mv.op_ids:
            if op not in mv.inner_shift and mv.shift_max[op] > 0:
                model.add(mv.shifts[op] == 0)
    if obj.metric == "steady_state_period" or outer_smax == 0 or layers <= 1:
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
        op_sp: dict[int, cp_model.IntVar] = {}
        for op in mv.op_ids:
            op_sm = 0 if op in mv.inner_shift else mv.shift_max[op]
            if op_sm == 0:
                model.add(epi >= mv.ends[(op, s)])
            else:
                sp = model.new_int_var(0, op_sm * hor, f"sp_{op}_{s}")
                for k in range(op_sm + 1):
                    enforce_if(model.add(sp == k * per_s), sh_lits[(op, k)])
                op_sp[op] = sp
                model.add(pro >= sp - mv.starts[(op, s)])
                model.add(epi >= mv.ends[(op, s)] - sp)
        for _eid, (u_int, _cons, se_list) in mv.active_edge_timings.items():
            e_st, e_en = se_list[s]
            if u_int is not None and u_int in op_sp:
                sp_e = op_sp[u_int]
                model.add(pro >= sp_e - e_st)
                model.add(epi >= e_en - sp_e)
            else:
                model.add(epi >= e_en)
        model.add((pro + (layers - 1) * per_s + epi) * scale <= z * (layers * targets[s]))
    model.minimize(z)
    return z


def compact_and_extract(
    model: cp_model.CpModel,
    program: ProgramLike[OpT, EdgeT, SolT],
    mv: ModelVars,
    first: cp_model.CpSolver,
    meta: tuple[cp_model.IntVar, int, bool, float],
) -> Outcome[SolT]:
    """Runs lexicographic `(sum(shift), sum(start))` compaction at `z <= z*` and builds outcome."""
    z, scale, is_opt, deadline = meta
    z_val = int(first.value(z))
    raw_lb = first.best_objective_bound
    dual = max(0.0, raw_lb / scale) if math.isfinite(raw_lb) else 0.0
    primal = z_val / scale
    cur = first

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
            if op in mv.rank_vars:
                h(mv.rank_vars[op])
            for s in range(mv.num_shapes):
                h(mv.starts[(op, s)])
        for rv in mv.edge_rank_vars.values():
            h(rv)

    model.add(z <= z_val)
    has_sh = max(mv.shift_max.values(), default=0) > 0
    sh_opt = not has_sh
    st_opt = len(mv.op_ids) == 0
    if is_opt and has_sh and (rem := deadline - time.monotonic()) > 0.005:
        seed_cur(cur)
        sh_sum = sum(mv.shifts[op] for op in mv.op_ids if mv.shift_max[op] > 0)
        model.minimize(sh_sum)
        s2 = configure_solver(len(mv.op_ids), min(0.5, rem * 0.5))
        st2 = s2.solve(model)
        if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cur = s2
            model.add(sh_sum <= int(cur.value(sh_sum)))
        sh_opt = st2 == cp_model.OPTIMAL
    if is_opt and sh_opt and mv.op_ids and (rem := deadline - time.monotonic()) > 0.005:
        seed_cur(cur)
        st_sum = sum(mv.starts[(op, s)] for s in range(mv.num_shapes) for op in mv.op_ids)
        model.minimize(st_sum)
        s3 = configure_solver(len(mv.op_ids), min(0.5, rem * 0.5))
        st3 = s3.solve(model)
        if st3 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cur = s3
        st_opt = st3 == cp_model.OPTIMAL

    edge_sol: dict[int, int] = {}
    edge_keys: dict[int, tuple[int, int, int]] = {}
    for eid, plits in mv.edge_plan_lits.items():
        for (lu, lw), pidx, lit in plits:
            if int(cur.value(lit)) == 1:
                edge_sol[eid] = pidx
                edge_keys[eid] = (lu, lw, pidx)
                break
    timings = tuple(
        SolvedTiming(
            s,
            int(cur.value(mv.periods[s])),
            {op: int(cur.value(mv.starts[(op, s)])) for op in mv.op_ids},
            {op: int(cur.value(mv.ends[(op, s)])) for op in mv.op_ids},
            {
                eid: int(cur.value(mv.edge_starts[(eid, lu, lw, pidx, s)]))
                for eid, (lu, lw, pidx) in edge_keys.items()
                if (eid, lu, lw, pidx, s) in mv.edge_starts
            },
        )
        for s in range(mv.num_shapes)
    )
    ranks: dict[BlockPath, tuple[int, ...]] = {}
    edge_ranks: dict[int, int] = {}
    for seg_i, (path, seg_ops, _fid) in enumerate(mv.segments):
        seg_items: list[tuple[int, bool, int]] = [
            (int(cur.value(mv.rank_vars[o])), False, o) for o in seg_ops
        ]
        for eid in mv.seg_edges.get(seg_i, ()):
            if eid in edge_sol:
                seg_items.append((int(cur.value(mv.edge_rank_vars[eid])), True, eid))
        if not seg_items:
            continue
        seg_items.sort()
        ranks[path] = tuple(item_id for _, is_e, item_id in seg_items if not is_e)
        for pos, (_, is_e, item_id) in enumerate(seg_items):
            if is_e:
                edge_ranks[item_id] = pos
    edge_shifts = {
        eid: (
            0
            if (u := mv.edge_producer.get(eid)) is None
            else int(cur.value(mv.shifts[u]))
        )
        for eid in edge_sol
    }
    witness = SolvedWitness(
        tiles={fid: int(cur.value(tv)) for fid, tv in mv.tile_vars.items()},
        hoists={op: bool(cur.value(mv.hoist_vars[op])) for op in mv.op_ids},
        shifts={op: int(cur.value(mv.shifts[op])) for op in mv.op_ids},
        timings=timings,
        ranks=ranks,
        edge_ranks=edge_ranks,
        edge_shifts=edge_shifts,
        layouts={op: int(cur.value(mv.layout_vars[op])) for op in mv.op_ids},
        edges=edge_sol,
        methods={op: int(cur.value(mv.method_vars[op])) for op in mv.op_ids},
    )
    sol = program.build_solution(witness)
    if is_opt and sh_opt and st_opt:
        return Optimal(sol, dual, primal)
    return Bounded(sol, dual, primal)
