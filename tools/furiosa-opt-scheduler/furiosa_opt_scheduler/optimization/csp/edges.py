"""Layout-conditioned CP-SAT edge transfer intervals (`OptionalIntervalVar` + `OnlyEnforceIf`)."""

from __future__ import annotations

from typing import TypeVar

from ortools.sat.python import cp_model

from .modulo import ModelVars, bool_and, enforce_if
from .protocol import EdgeDomainLike, ProgramLike
from .schema import Precedence, ShiftScope

__all__ = ["add_edge_transfers", "add_precedences"]


def add_precedences(model: cp_model.CpModel, precs: tuple[Precedence, ...], mv: ModelVars) -> None:
    """Adds modulo precedence inequalities over all shapes for `precs`."""
    smax = max(mv.shift_max.values(), default=0)
    zero_sh = frozenset(op for op, cap in mv.shift_max.items() if cap <= 0)
    for p_idx, pr in enumerate(precs):
        for s in range(mv.num_shapes):
            p_en = mv.ends[(pr.producer, s)]
            c_st, per_s = mv.starts[(pr.consumer, s)], mv.periods[s]
            match pr.scope:
                case ShiftScope.NONE:
                    model.add(p_en - c_st <= pr.distance * per_s)
                    continue
                case ShiftScope.PRODUCER:
                    p_z, c_z = pr.producer in zero_sh, True
                case ShiftScope.CONSUMER:
                    p_z, c_z = True, pr.consumer in zero_sh
                case ShiftScope.BOTH:
                    p_z, c_z = pr.producer in zero_sh, pr.consumer in zero_sh
                    if smax > 0 and not c_z and s == 0:
                        model.add(mv.shifts[pr.producer] >= mv.shifts[pr.consumer] - pr.distance)
            if smax == 0 or (p_z and c_z):
                model.add(p_en - c_st <= pr.distance * per_s)
            elif smax == 1 and pr.distance == 0:
                if p_z:
                    model.add(p_en <= c_st)
                elif c_z:
                    enforce_if(model.add(p_en <= c_st), mv.shifts[pr.producer].negated())
                else:
                    same = model.new_bool_var(f"ps_{p_idx}_{s}")
                    enforce_if(model.add(mv.shifts[pr.producer] == mv.shifts[pr.consumer]), same)
                    enforce_if(
                        model.add(mv.shifts[pr.producer] != mv.shifts[pr.consumer]), same.negated()
                    )
                    enforce_if(model.add(p_en <= c_st), same)
            else:
                ds = model.new_int_var(-smax, smax, f"pds_{p_idx}_{s}")
                model.add(
                    ds
                    == (
                        mv.shifts[pr.producer]
                        if c_z
                        else -mv.shifts[pr.consumer]
                        if p_z
                        else mv.shifts[pr.producer] - mv.shifts[pr.consumer]
                    )
                )
                for k in range(-smax, smax + 1):
                    fl = model.new_bool_var(f"pfl_{p_idx}_{s}_{k}")
                    enforce_if(model.add(ds == k), fl)
                    enforce_if(model.add(ds != k), fl.negated())
                    enforce_if(model.add(p_en - c_st <= (k + pr.distance) * per_s), fl)


OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)


def add_edge_transfers(
    model: cp_model.CpModel, program: ProgramLike[OpT, EdgeT], mv: ModelVars
) -> None:
    """Wires conditional edge transfers gated solely by `(layout[u] == lu) & (layout[w] == lw)`."""
    edges = program.variables.tensor.edges
    if not edges:
        return
    smax = max(mv.shift_max.values(), default=0)
    zero_sh = frozenset(op for op, cap in mv.shift_max.items() if cap <= 0)
    layouts = program.variables.tensor.layouts
    folds = program.variables.sequence.folds
    edge_costs = program.parameters.edge_costs

    def wire_plan(
        edge: EdgeDomainLike[OpT, EdgeT],
        pair: tuple[int, int],
        plan_idx: int,
        act: cp_model.IntVar,
        tag: str,
    ) -> None:
        u, w = int(edge.producer), int(edge.consumer)
        lu, lw = pair
        fid = mv.fold_of.get(u)
        if fid is None:
            fid = mv.fold_of.get(w)
        tiles = folds.get(fid, (0,)) if fid is not None else (0,)
        e_map = edge_costs.get(edge.id, {})
        for s in range(mv.num_shapes):
            t_durs = [
                (t, e_map[(t, lu, lw, plan_idx)][s].duration_ticks)
                for t in tiles
                if (t, lu, lw, plan_idx) in e_map
            ]
            if not t_durs:
                dur_expr: int | cp_model.IntVar = 0
            elif len({d for _, d in t_durs}) == 1:
                dur_expr = t_durs[0][1]
            else:
                lo_d, hi_d = min(d for _, d in t_durs), max(d for _, d in t_durs)
                dv = model.new_int_var(lo_d, hi_d, f"etd_{tag}_{s}")
                assert fid is not None
                model.add(dv == sum(d * mv.tile_lits[(fid, t)] for t, d in t_durs if d))
                dur_expr = dv
            hor, per_s = mv.horizons[s], mv.periods[s]
            st = model.new_int_var(0, hor, f"ets_{tag}_{s}")
            en = model.new_int_var(0, hor, f"ete_{tag}_{s}")
            mv.edge_starts[(int(edge.id), lu, lw, plan_idx, s)] = st
            iv = model.new_optional_interval_var(st, dur_expr, en, act, f"etiv_{tag}_{s}")
            enforce_if(model.add(mv.ends[(u, s)] <= st), act)
            enforce_if(model.add(en <= per_s), act)
            match edge.scope:
                case ShiftScope.NONE:
                    p_zero, c_zero = True, True
                case ShiftScope.PRODUCER:
                    p_zero, c_zero = u in zero_sh, True
                case ShiftScope.CONSUMER:
                    p_zero, c_zero = True, w in zero_sh
                case ShiftScope.BOTH:
                    p_zero, c_zero = u in zero_sh, w in zero_sh
            c_st = mv.starts[(w, s)]
            if smax == 0 or (p_zero and c_zero):
                enforce_if(model.add(en - c_st <= edge.distance * per_s), act)
            elif smax == 1 and edge.distance == 0:
                if p_zero:
                    enforce_if(model.add(en <= c_st), act)
                elif c_zero:
                    both = bool_and(model, act, mv.shifts[u].negated(), f"et0_{tag}_{s}")
                    enforce_if(model.add(en <= c_st), both)
                else:
                    same = model.new_bool_var(f"etsm_{tag}_{s}")
                    enforce_if(model.add(mv.shifts[u] == mv.shifts[w]), same)
                    enforce_if(model.add(mv.shifts[u] != mv.shifts[w]), same.negated())
                    both = bool_and(model, act, same, f"et0_{tag}_{s}")
                    enforce_if(model.add(en <= c_st), both)
            else:
                ds = model.new_int_var(-smax, smax, f"etds_{tag}_{s}")
                model.add(
                    ds
                    == (
                        mv.shifts[u]
                        if c_zero
                        else -mv.shifts[w]
                        if p_zero
                        else mv.shifts[u] - mv.shifts[w]
                    )
                )
                for k in range(-smax, smax + 1):
                    flag = model.new_bool_var(f"etf_{tag}_{s}_{k}")
                    enforce_if(model.add(ds == k), flag)
                    enforce_if(model.add(ds != k), flag.negated())
                    both = bool_and(model, act, flag, f"etb_{tag}_{s}_{k}")
                    enforce_if(model.add(en - c_st <= (k + edge.distance) * per_s), both)
            max_dem: dict[int, int] = {}
            for t in tiles:
                if (row := e_map.get((t, lu, lw, plan_idx))) is not None:
                    for rid, amt in row[s].resource_demands:
                        if amt > max_dem.get(rid, 0):
                            max_dem[rid] = amt
            for rid, amt in max_dem.items():
                lim = mv.resource_limits.get(rid)
                if lim is not None and amt > lim:
                    model.add(act == 0)
                else:
                    mv.edge_caps.setdefault((rid, s), []).append((iv, amt))

    for edge in edges:
        u, w = int(edge.producer), int(edge.consumer)
        n_u = len(layouts[edge.producer])
        n_w = len(layouts[edge.consumer])
        for (lu, lw), plans in edge.plans.items():
            u_lit = mv.layout_lits.get((u, lu))
            w_lit = mv.layout_lits.get((w, lw))
            if u_lit is None or w_lit is None:
                continue
            if n_u == 1 and n_w == 1:
                pair_act = model.new_constant(1)
            elif n_u == 1:
                pair_act = w_lit
            elif n_w == 1:
                pair_act = u_lit
            else:
                pair_act = bool_and(model, u_lit, w_lit, f"ea_{edge.id}_{lu}_{lw}")
            if not plans:
                model.add(pair_act == 0)
                continue
            if len(plans) == 1:
                mv.edge_plan_lits.setdefault(int(edge.id), []).append(((lu, lw), 0, pair_act))
                wire_plan(edge, (lu, lw), 0, pair_act, f"e{edge.id}_{lu}_{lw}_0")
            else:
                lits = [
                    model.new_bool_var(f"ep_{edge.id}_{lu}_{lw}_{k}") for k in range(len(plans))
                ]
                model.add(sum(lits) == pair_act)
                for k, lit in enumerate(lits):
                    mv.edge_plan_lits.setdefault(int(edge.id), []).append(((lu, lw), k, lit))
                    wire_plan(edge, (lu, lw), k, lit, f"e{edge.id}_{lu}_{lw}_{k}")
