"""Deterministic DM-feasible warmstart hints for direct CP-SAT over `ProgramLike`."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import TypeVar

from ortools.sat.python import cp_model

from .modulo import ModelVars
from .protocol import EdgeDomainLike, ProgramLike
from .schema import Precedence

__all__ = ["add_warmstart_hints"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)


def add_warmstart_hints(
    model: cp_model.CpModel,
    program: ProgramLike[OpT, EdgeT],
    mv: ModelVars,
    precs: Sequence[Precedence],
) -> None:
    """Seeds CP-SAT with a feasible serial hint using fastest legal tiles and layouts."""
    seq_v, params = program.variables.sequence, program.parameters
    edges = program.variables.tensor.edges
    raw_by_int = {int(oid): oid for oid in program.variables.op_ids}
    hinted: set[int] = set()

    def hint_once(var: cp_model.IntVar, val: int) -> None:
        if var.index not in hinted:
            hinted.add(var.index)
            model.add_hint(var, val)

    pick_tiles: dict[int, int] = {}
    n_shapes = max(1, len(params.shapes))
    for fid, dom in seq_v.folds.items():
        fold_ops = [op for op in mv.op_ids if mv.fold_of[op] == fid]
        best_t, best_cost = dom[0], 10**18
        for t in dom:
            rows = [params.op_costs[raw_by_int[op]].get((t, 0, 0, False)) for op in fold_ops]
            if not all(
                row is not None
                and all(
                    amt <= mv.resource_limits.get(rid, amt)
                    for sc in row
                    for rid, amt in sc.resource_demands
                )
                for row in rows
            ):
                continue
            cost = max(
                sum(row[s].duration_ticks for row in rows if row is not None)
                for s in range(n_shapes)
            )
            if cost < best_cost:
                best_t, best_cost = t, cost
        pick_tiles[fid] = best_t
        if len(dom) > 1:
            hint_once(mv.tile_vars[fid], best_t)

    def edge_best_plan(e: EdgeDomainLike[OpT, EdgeT], lu: int, lw: int, s: int) -> tuple[int, int]:
        pls = e.plans.get((lu, lw))
        if not pls:
            return (0, 0)
        e_map = params.edge_costs.get(e.id, {})
        ef = mv.fold_of[int(e.producer)]
        if ef is None:
            ef = mv.fold_of[int(e.consumer)]
        et = pick_tiles[ef] if ef is not None else 0
        ds = [
            (e_map[(et, lu, lw, k)][s].duration_ticks, k)
            for k in range(len(pls))
            if (et, lu, lw, k) in e_map
        ]
        if not ds:
            return (0, 0)
        d_min, p_best = min(ds)
        return (d_min, p_best)

    edge_by_u: dict[int, list[EdgeDomainLike[OpT, EdgeT]]] = {}
    edge_by_w: dict[int, list[EdgeDomainLike[OpT, EdgeT]]] = {}
    for e in edges:
        edge_by_u.setdefault(int(e.producer), []).append(e)
        edge_by_w.setdefault(int(e.consumer), []).append(e)

    pick_layouts: dict[int, int] = {op: 0 for op in mv.op_ids}
    for op in mv.op_ids:
        oid_raw = raw_by_int[op]
        n_l = len(program.variables.tensor.layouts[oid_raw])
        if n_l <= 1:
            continue
        fid = mv.fold_of[op]
        tv = pick_tiles[fid] if fid is not None else 0
        best_lu, best_sc = 0, 10**18
        for lu in range(n_l):
            row = params.op_costs[oid_raw].get((tv, lu, 0, False))
            if row is None or any(
                amt > mv.resource_limits.get(rid, amt)
                for sc in row
                for rid, amt in sc.resource_demands
            ):
                continue
            sc_val = row[-1].duration_ticks
            sc_val += sum(
                edge_best_plan(e, lu, pick_layouts[int(e.consumer)], -1)[0]
                for e in edge_by_u.get(op, ())
            )
            sc_val += sum(
                edge_best_plan(e, pick_layouts[int(e.producer)], lu, -1)[0]
                for e in edge_by_w.get(op, ())
            )
            if sc_val < best_sc:
                best_sc = sc_val
                best_lu = lu
        pick_layouts[op] = best_lu

    for op in mv.op_ids:
        hint_once(mv.layout_vars[op], pick_layouts[op])
        hint_once(mv.method_vars[op], 0)
        hint_once(mv.hoist_vars[op], 0)
        if mv.shift_max[op] > 0:
            hint_once(mv.shifts[op], 0)

    active_edge_plan: dict[int, tuple[tuple[int, int], int]] = {}
    for e in edges:
        lu, lw = pick_layouts[int(e.producer)], pick_layouts[int(e.consumer)]
        if (lu, lw) in e.plans:
            _, p_best = edge_best_plan(e, lu, lw, -1)
            active_edge_plan[int(e.id)] = ((lu, lw), p_best)
    for eid, plits in mv.edge_plan_lits.items():
        want = active_edge_plan.get(eid)
        for pair, pidx, lit in plits:
            hint_once(lit, 1 if want == (pair, pidx) else 0)

    pos = {op: idx for idx, op in enumerate(mv.op_ids)}
    prog_valid = all(
        pos[pr.producer] < pos[pr.consumer]
        for pr in precs
        if pr.distance == 0
        and pr.producer != pr.consumer
        and pr.producer in pos
        and pr.consumer in pos
    )
    order: list[int]
    if prog_valid:
        order = list(mv.op_ids)
    else:
        indeg = {op: 0 for op in mv.op_ids}
        adj: dict[int, list[int]] = {op: [] for op in mv.op_ids}
        for pr in precs:
            if (
                pr.distance == 0
                and pr.producer != pr.consumer
                and pr.producer in adj
                and pr.consumer in indeg
            ):
                adj[pr.producer].append(pr.consumer)
                indeg[pr.consumer] += 1
        q = deque(op for op in mv.op_ids if indeg[op] == 0)
        order = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) != len(mv.op_ids):
            order = list(mv.op_ids)

    for s in range(mv.num_shapes):
        t = 0
        for op in order:
            for e in edge_by_w.get(op, ()):
                eid = int(e.id)
                if (act_p := active_edge_plan.get(eid)) is not None:
                    (lu, lw), pidx = act_p
                    edur, _ = edge_best_plan(e, lu, lw, s)
                    if (es_var := mv.edge_starts.get((eid, lu, lw, pidx, s))) is not None:
                        hint_once(es_var, t)
                    t += edur
            fid = mv.fold_of[op]
            tv = pick_tiles[fid] if fid is not None else 0
            cost_row = params.op_costs[raw_by_int[op]].get((tv, pick_layouts[op], 0, False))
            dur = cost_row[s].duration_ticks if cost_row is not None else 0
            hint_once(mv.starts[(op, s)], t)
            t += dur
        hint_once(mv.periods[s], t)
