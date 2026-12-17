"""Deterministic DM-feasible warmstart hints for direct CP-SAT over `ProgramLike`."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import TypeVar

from ortools.sat.python import cp_model

from .capacity import memory_fits
from .modulo import ModelVars
from .protocol import EdgeDomainLike, ProgramLike
from .schema import Capacity, Precedence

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
    pos = {op: idx for idx, op in enumerate(mv.op_ids)}
    mem_caps = [
        c for c in program.constraints if isinstance(c, Capacity) and c.enforce_zero_duration
    ]
    hinted: set[int] = set()

    def hint_once(var: cp_model.IntVar, val: int) -> None:
        if var.index not in hinted:
            hinted.add(var.index)
            model.add_hint(var, val)

    pick_tiles: dict[int, int] = {fid: dom[0] for fid, dom in seq_v.folds.items()}
    n_shapes = max(1, len(params.shapes))
    for fid, dom in seq_v.folds.items():
        fold_ops = [op for op in mv.op_ids if mv.fold_of[op] == fid]
        best_t, best_cost = dom[0], 10**18
        for t in dom:
            rows = [params.op_costs[raw_by_int[op]].get((t, 0, 0, False)) for op in fold_ops]
            ok = all(
                r is not None
                and all(
                    amt <= mv.resource_limits.get(rid, amt)
                    for sc in r
                    for rid, amt in sc.resource_demands
                )
                for r in rows
            )
            if not ok or not memory_fits(mem_caps, {**pick_tiles, fid: t}, mv, pos):
                continue
            cost = max(
                sum(r[s].duration_ticks for r in rows if r is not None) for s in range(n_shapes)
            )
            if cost < best_cost:
                best_t, best_cost = t, cost
        pick_tiles[fid] = best_t
        if len(dom) > 1:
            hint_once(mv.tile_vars[fid], best_t)

    def edge_best_plan(e: EdgeDomainLike[OpT, EdgeT], lu: int, lw: int, s: int) -> tuple[int, int]:
        if (lu, lw) not in e.plans:
            return (0, 0)
        pls = e.plans[(lu, lw)]
        if not pls:
            return (10**18, 0)
        e_map = params.edge_costs.get(e.id, {})
        ef = mv.fold_of[int(e.producer)]
        ef = mv.fold_of[int(e.consumer)] if ef is None else ef
        et = pick_tiles[ef] if ef is not None else 0
        ds = [
            (e_map[(et, lu, lw, k)][s].duration_ticks, k)
            for k in range(len(pls))
            if (et, lu, lw, k) in e_map
        ]
        return min(ds) if ds else (0, 0)

    edge_by_u: dict[int, list[EdgeDomainLike[OpT, EdgeT]]] = {}
    edge_by_w: dict[int, list[EdgeDomainLike[OpT, EdgeT]]] = {}
    for e in edges:
        edge_by_u.setdefault(int(e.producer), []).append(e)
        edge_by_w.setdefault(int(e.consumer), []).append(e)

    def best_op_method(op: int, lu: int) -> tuple[int, int] | None:
        oid_raw, fid = raw_by_int[op], mv.fold_of[op]
        tv = pick_tiles[fid] if fid is not None else 0
        best_mu, best_d = -1, 10**18
        for mu in range(len(program.variables.method.methods[oid_raw])):
            row = params.op_costs[oid_raw].get((tv, lu, mu, False))
            if row is None or any(
                amt > mv.resource_limits.get(rid, amt)
                for sc in row
                for rid, amt in sc.resource_demands
            ):
                continue
            if row[-1].duration_ticks < best_d:
                best_mu, best_d = mu, row[-1].duration_ticks
        return (best_mu, best_d) if best_mu >= 0 else None

    pick_layouts: dict[int, int] = {op: 0 for op in mv.op_ids}
    pick_methods: dict[int, int] = {op: 0 for op in mv.op_ids}
    for op in mv.op_ids:
        best_lu, best_mu, best_sc = 0, 0, 10**18
        for lu in range(len(program.variables.tensor.layouts[raw_by_int[op]])):
            if (bm := best_op_method(op, lu)) is None:
                continue
            mu, sc_val = bm
            sc_val += sum(
                edge_best_plan(e, lu, pick_layouts[int(e.consumer)], -1)[0]
                for e in edge_by_u.get(op, ())
            ) + sum(
                edge_best_plan(e, pick_layouts[int(e.producer)], lu, -1)[0]
                for e in edge_by_w.get(op, ())
            )
            if sc_val < best_sc:
                best_lu, best_mu, best_sc = lu, mu, sc_val
        pick_layouts[op], pick_methods[op] = best_lu, best_mu

    def chain_cost(
        nodes: dict[int, int], touched: list[EdgeDomainLike[OpT, EdgeT]], lay: dict[int, int]
    ) -> int:
        op_sum = sum(
            (bm[1] if (bm := best_op_method(n, lay[n])) is not None else 10**18) for n in nodes
        )
        return op_sum + sum(
            edge_best_plan(
                e, lay.get(int(e.producer), pick_layouts[int(e.producer)]),
                lay.get(int(e.consumer), pick_layouts[int(e.consumer)]), -1,
            )[0]  # fmt: skip
            for e in touched
        )

    for op in mv.op_ids:
        n_l = len(program.variables.tensor.layouts[raw_by_int[op]])
        if n_l <= 1 or (cur_bm := best_op_method(op, pick_layouts[op])) is None:
            continue
        for lw in range(n_l):
            if lw == pick_layouts[op] or (wm := best_op_method(op, lw)) is None:
                continue
            if wm[1] >= cur_bm[1]:
                continue
            cand_l, cand_m, work_q, ok = {op: lw}, {op: wm[0]}, deque((op,)), True
            while work_q and ok:
                cur = work_q.popleft()
                for e in edge_by_w.get(cur, ()):
                    u = int(e.producer)
                    if (cand_l.get(u, pick_layouts[u]), cand_l[cur]) not in e.plans:
                        continue
                    if u in cand_l:
                        ok = False
                        break
                    u_n = len(program.variables.tensor.layouts[raw_by_int[u]])
                    hit = min(
                        (
                            (bm_u[1], lu_c, bm_u[0])
                            for lu_c in range(u_n)
                            if (lu_c, cand_l[cur]) not in e.plans
                            and (bm_u := best_op_method(u, lu_c)) is not None
                        ),
                        default=None,
                    )
                    if hit is None:
                        ok = False
                        break
                    cand_l[u], cand_m[u] = hit[1], hit[2]
                    work_q.append(u)
            if not ok:
                continue
            touched = list(
                {
                    int(e.id): e
                    for n in cand_l for e in (*edge_by_u.get(n, ()), *edge_by_w.get(n, ()))
                }.values()
            )  # fmt: skip
            if chain_cost(cand_l, touched, cand_l) < chain_cost(cand_l, touched, pick_layouts):
                pick_layouts.update(cand_l)
                pick_methods.update(cand_m)
                cur_bm = best_op_method(op, pick_layouts[op]) or cur_bm

    for op in mv.op_ids:
        hint_once(mv.layout_vars[op], pick_layouts[op])
        hint_once(mv.method_vars[op], pick_methods[op])
        hint_once(mv.hoist_vars[op], 0)
        if mv.shift_max[op] > 0:
            hint_once(mv.shifts[op], 0)

    active_edge_plan: dict[int, tuple[tuple[int, int], int]] = {}
    for e in edges:
        lu, lw = pick_layouts[int(e.producer)], pick_layouts[int(e.consumer)]
        if e.plans.get((lu, lw)):
            _, p_best = edge_best_plan(e, lu, lw, -1)
            active_edge_plan[int(e.id)] = ((lu, lw), p_best)
    for eid, plits in mv.edge_plan_lits.items():
        want = active_edge_plan.get(eid)
        for pair, pidx, lit in plits:
            hint_once(lit, 1 if want == (pair, pidx) else 0)

    z_precs = [
        pr
        for pr in precs
        if pr.distance == 0
        and pr.producer != pr.consumer
        and pr.producer in pos
        and pr.consumer in pos
    ]
    if all(pos[pr.producer] < pos[pr.consumer] for pr in z_precs):
        order = list(mv.op_ids)
    else:
        indeg, adj = {op: 0 for op in mv.op_ids}, {op: list[int]() for op in mv.op_ids}
        for pr in z_precs:
            adj[pr.producer].append(pr.consumer)
            indeg[pr.consumer] += 1
        q, order = deque(op for op in mv.op_ids if indeg[op] == 0), list[int]()
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        order = order if len(order) == len(mv.op_ids) else list(mv.op_ids)

    for s in range(mv.num_shapes):
        t = 0
        for op in order:
            for e in edge_by_w.get(op, ()):
                if (act_p := active_edge_plan.get(int(e.id))) is not None:
                    (lu, lw), pidx = act_p
                    edur, _ = edge_best_plan(e, lu, lw, s)
                    if (es_var := mv.edge_starts.get((int(e.id), lu, lw, pidx, s))) is not None:
                        hint_once(es_var, t)
                    t += edur
            fid = mv.fold_of[op]
            tv = pick_tiles[fid] if fid is not None else 0
            key = (tv, pick_layouts[op], pick_methods[op], False)
            cost_row = params.op_costs[raw_by_int[op]].get(key)
            hint_once(mv.starts[(op, s)], t)
            t += cost_row[s].duration_ticks if cost_row is not None else 0
        hint_once(mv.periods[s], t)
