"""Direct CP-SAT solver over 4-part `ProgramLike` with factored vars and 3-tier objective."""

from __future__ import annotations

import math
from typing import TypeVar

from ortools.sat.python import cp_model, cp_model_helper

from .capacity import add_capacity, add_unmatched_edge_caps
from .edges import add_edge_transfers, add_precedences
from .modulo import ModelVars, bool_conjunction, configure_solver
from .objective import add_objective, compact_and_extract
from .protocol import ProgramLike
from .schema import (
    Capacity,
    Coupling,
    CouplingKind,
    MethodSol,
    ModelInvalid,
    Optimal,
    Outcome,
    Precedence,
    ProvenInfeasible,
    SequenceSol,
    ShapeTiming,
    Solution,
    TensorSol,
    Unknown,
)
from .warmstart import add_warmstart_hints

__all__ = ["solve_program"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)


def solve_program(program: ProgramLike[OpT, EdgeT], budget: float = 5.0) -> Outcome:
    """Solves `program` directly with CP-SAT (zero `CspSpec` duplication) and returns `Outcome`."""
    vars_p, params, obj = program.variables, program.parameters, program.objective
    n_shapes = len(params.shapes)
    if n_shapes == 0:
        return ModelInvalid("program has zero corner shapes")
    if len(params.horizons) != n_shapes or len(obj.target_ticks) != n_shapes:
        return ModelInvalid("horizons/targets length mismatch with shapes")
    op_ids = tuple(int(oid) for oid in vars_p.op_ids)
    if not op_ids:
        for c in program.constraints:
            if isinstance(c, Capacity):
                load = sum(d.amount for d in c.demands if d.amount > 0 and d.guard.unconditional)
                if load > c.limit:
                    return ProvenInfeasible((f"cap_r{c.resource}_s{c.shape}",))
        timings = tuple(ShapeTiming(s, 0, {}, {}) for s in range(n_shapes))
        sol = Solution(SequenceSol({}, {}, {}, timings), TensorSol({}, {}), MethodSol({}))
        return Optimal(sol, 0.0, 0.0)

    model = cp_model.CpModel()
    seq_v, ten_v, meth_v = vars_p.sequence, vars_p.tensor, vars_p.method
    fold_of = {int(oid): seq_v.fold_of.get(oid) for oid in vars_p.op_ids}
    shift_max = {int(oid): max(0, seq_v.shift_max.get(oid, 0)) for oid in vars_p.op_ids}
    inner_shift = frozenset(int(oid) for oid in seq_v.inner_shift)
    hoistable = frozenset(int(oid) for oid in seq_v.hoistable)

    tile_vars: dict[int, cp_model.IntVar] = {}
    tile_lits: dict[tuple[int, int], cp_model.IntVar] = {}
    for fid, dom in seq_v.folds.items():
        if not dom:
            return ModelInvalid(f"fold {fid} has empty tile domain")
        if len(dom) == 1:
            tile_vars[fid] = model.new_constant(dom[0])
            tile_lits[(fid, dom[0])] = model.new_constant(1)
        else:
            tv = model.new_int_var_from_domain(cp_model.Domain.from_values(list(dom)), f"t_{fid}")
            tile_vars[fid] = tv
            lits = [model.new_bool_var(f"tl_{fid}_{t}") for t in dom]
            model.add_exactly_one(lits)
            model.add(tv == sum(t * lit for t, lit in zip(dom, lits, strict=True)))
            for t, lit in zip(dom, lits, strict=True):
                tile_lits[(fid, t)] = lit

    layout_vars: dict[int, cp_model.IntVar] = {}
    layout_lits: dict[tuple[int, int], cp_model.IntVar] = {}
    method_vars: dict[int, cp_model.IntVar] = {}
    method_lits: dict[tuple[int, int], cp_model.IntVar] = {}
    hoist_vars: dict[int, cp_model.IntVar] = {}
    shifts: dict[int, cp_model.IntVar] = {}
    for oid_raw in vars_p.op_ids:
        oid = int(oid_raw)
        n_l = len(ten_v.layouts.get(oid_raw, ()))
        n_m = len(meth_v.methods.get(oid_raw, ()))
        if n_l == 0 or n_m == 0:
            return ModelInvalid(f"op:{oid} has empty layout or method domain")
        if n_l == 1:
            layout_vars[oid] = model.new_constant(0)
            layout_lits[(oid, 0)] = model.new_constant(1)
        else:
            lv = model.new_int_var(0, n_l - 1, f"l_{oid}")
            layout_vars[oid] = lv
            ll = [model.new_bool_var(f"ll_{oid}_{k}") for k in range(n_l)]
            model.add_exactly_one(ll)
            model.add(lv == sum(k * lit for k, lit in enumerate(ll)))
            for k, lit in enumerate(ll):
                layout_lits[(oid, k)] = lit
        if n_m == 1:
            method_vars[oid] = model.new_constant(0)
            method_lits[(oid, 0)] = model.new_constant(1)
        else:
            mv_o = model.new_int_var(0, n_m - 1, f"m_{oid}")
            method_vars[oid] = mv_o
            ml = [model.new_bool_var(f"ml_{oid}_{k}") for k in range(n_m)]
            model.add_exactly_one(ml)
            model.add(mv_o == sum(k * lit for k, lit in enumerate(ml)))
            for k, lit in enumerate(ml):
                method_lits[(oid, k)] = lit
        hoist_vars[oid] = (
            model.new_bool_var(f"h_{oid}") if oid in hoistable else model.new_constant(0)
        )
        sm = shift_max[oid]
        shifts[oid] = (
            model.new_constant(0)
            if sm == 0
            else model.new_bool_var(f"sh_{oid}")
            if sm == 1
            else model.new_int_var(0, sm, f"sh_{oid}")
        )

    starts: dict[tuple[int, int], cp_model.IntVar] = {}
    durs: dict[tuple[int, int], cp_model.IntVar] = {}
    ends: dict[tuple[int, int], cp_model.IntVar] = {}
    ivs: dict[tuple[int, int], cp_model.IntervalVar] = {}
    periods: list[cp_model.IntVar] = []
    horizons = tuple(max(1, h) for h in params.horizons)
    for s, hor in enumerate(horizons):
        per_s = model.new_int_var(0, hor, f"p_{s}")
        periods.append(per_s)
        for oid in op_ids:
            st = model.new_int_var(0, hor, f"st_{oid}_{s}")
            du = model.new_int_var(0, hor, f"du_{oid}_{s}")
            en = model.new_int_var(0, hor, f"en_{oid}_{s}")
            starts[(oid, s)], durs[(oid, s)], ends[(oid, s)] = st, du, en
            ivs[(oid, s)] = model.new_interval_var(st, du, en, f"iv_{oid}_{s}")
            model.add(en <= per_s)

    mv = ModelVars(
        op_ids, n_shapes, fold_of, shift_max, inner_shift, tile_vars, tile_lits, layout_vars,
        layout_lits, method_vars, method_lits, hoist_vars, shifts, starts, durs, ends, ivs,
        periods, horizons, resource_limits=dict(params.resource_limits),
    )  # fmt: skip

    for oid_raw in vars_p.op_ids:
        oid = int(oid_raw)
        cost_tbl = params.op_costs.get(oid_raw)
        if not cost_tbl:
            return ModelInvalid(f"op:{oid} missing op_costs")
        fid = fold_of[oid]
        t_dom = seq_v.folds[fid] if fid is not None else (0,)
        n_l, n_m = len(ten_v.layouts[oid_raw]), len(meth_v.methods[oid_raw])
        h_dom = (False, True) if oid in hoistable else (False,)
        key_lits: list[tuple[tuple[int, int, int, bool], cp_model.IntVar]] = []
        for idx_k, key in enumerate(cost_tbl):
            t_v, lu, mu, ho = key
            parts: list[cp_model_helper.Literal] = []
            if fid is not None and len(t_dom) > 1:
                parts.append(tile_lits[(fid, t_v)])
            if n_l > 1:
                parts.append(layout_lits[(oid, lu)])
            if n_m > 1:
                parts.append(method_lits[(oid, mu)])
            if oid in hoistable:
                parts.append(hoist_vars[oid] if ho else hoist_vars[oid].negated())
            klit = (
                model.new_constant(1)
                if not parts
                else bool_conjunction(model, parts, f"ok_{oid}_{idx_k}")
            )
            key_lits.append((key, klit))
        if len(key_lits) < len(t_dom) * n_l * n_m * len(h_dom):
            model.add(sum(klit for _, klit in key_lits) == 1)
        for s in range(n_shapes):
            vals = [cost_tbl[k][s].duration_ticks for k, _ in key_lits]
            if len(set(vals)) == 1:
                model.add(durs[(oid, s)] == vals[0])
            else:
                model.add(
                    durs[(oid, s)]
                    == sum(v * klit for (_, klit), v in zip(key_lits, vals, strict=True) if v)
                )

    precs: list[Precedence] = []
    caps: list[Capacity] = []
    for c in program.constraints:
        match c:
            case Precedence():
                precs.append(c)
            case Capacity():
                caps.append(c)
            case Coupling(left=lf, right=rt, kind=CouplingKind.HOIST_EQ):
                model.add(hoist_vars[lf] == hoist_vars[rt])

    add_precedences(model, tuple(precs), mv)
    add_edge_transfers(model, program, mv)
    for c_idx, cap in enumerate(caps):
        add_capacity(model, cap, c_idx, mv)
    add_unmatched_edge_caps(model, mv)

    z = add_objective(model, program, mv)
    add_warmstart_hints(model, program, mv, precs)
    solver = configure_solver(len(op_ids), budget)
    status = solver.solve(model)
    if status == cp_model.MODEL_INVALID:
        return ModelInvalid(model.validate())
    if status == cp_model.INFEASIBLE:
        return ProvenInfeasible(tuple(f"cap_r{c.resource}_s{c.shape}" for c in caps))
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raw_lb = solver.best_objective_bound
        return Unknown(max(0.0, raw_lb / max(1, obj.scale)) if math.isfinite(raw_lb) else 0.0)
    return compact_and_extract(
        model, mv, z, solver, (max(1, obj.scale), status == cp_model.OPTIMAL, budget)
    )
