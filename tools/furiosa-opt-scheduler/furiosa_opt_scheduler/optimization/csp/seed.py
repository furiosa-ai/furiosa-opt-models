"""Verified serial executable-rank seed hints for CP-SAT (zero heuristic list scheduling)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from ortools.sat.python import cp_model

from .modulo import ModelVars
from .protocol import PrecedenceLike, ProgramLike

__all__ = ["add_verified_rank_seed"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
SolT = TypeVar("SolT")


def add_verified_rank_seed(
    model: cp_model.CpModel,
    program: ProgramLike[OpT, EdgeT, SolT],
    mv: ModelVars,
    precs: Sequence[PrecedenceLike],
) -> bool:
    """Seeds one CP-SAT-verified serial topological rank assignment at `(layout=0, method=0)`."""
    vars_p, params = program.variables, program.parameters
    seq_v = vars_p.sequence
    raw_by_int = {int(o): o for o in vars_p.op_ids}
    adj: dict[int, list[int]] = {o: [] for o in mv.op_ids}
    indeg: dict[int, int] = {o: 0 for o in mv.op_ids}
    for pr in precs:
        if (
            pr.distance == 0
            and pr.producer != pr.consumer
            and pr.producer in adj
            and pr.consumer in adj
            and pr.consumer_layouts is None
        ):
            adj[pr.producer].append(pr.consumer)
            indeg[pr.consumer] += 1

    pos_map = {o: i for i, o in enumerate(mv.op_ids)}
    ready = sorted((o for o in mv.op_ids if indeg[o] == 0), key=lambda o: pos_map[o])
    topo: list[int] = []
    while ready:
        u = ready.pop(0)
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort(key=lambda o: pos_map[o])
    if len(topo) != len(mv.op_ids):
        return False

    active_e = [ed for ed in vars_p.tensor.edges if (0, 0) in ed.plans and ed.plans[(0, 0)]]
    edges_after: dict[int, list[EdgeT]] = {}
    input_edges: list[EdgeT] = []
    for ed in active_e:
        if ed.producer is None:
            input_edges.append(ed.id)
        else:
            edges_after.setdefault(int(ed.producer), []).append(ed.id)

    topo_idx = {o: i for i, o in enumerate(topo)}
    ranks: dict[int, int] = {}
    edge_ranks: dict[int, int] = {}
    for seg_i, (_path, seg_ops, _fid) in enumerate(mv.segments):
        cur_rk = 0
        seg_eids = set(mv.seg_edges.get(seg_i, ()))
        for eid in input_edges:
            if int(eid) in seg_eids:
                edge_ranks[int(eid)] = cur_rk
                cur_rk += 1
        for o in sorted(seg_ops, key=lambda x: topo_idx[x]):
            ranks[o] = cur_rk
            cur_rk += 1
            for eid in edges_after.get(o, ()):
                if int(eid) in seg_eids:
                    edge_ranks[int(eid)] = cur_rk
                    cur_rk += 1
        for eid in mv.seg_edges.get(seg_i, ()):
            if eid not in edge_ranks:
                edge_ranks[eid] = cur_rk
                cur_rk += 1

    tile_cands = [
        {fid: min(dom) for fid, dom in seq_v.folds.items()},
        {fid: dom[0] for fid, dom in seq_v.folds.items()},
    ]
    seen_t: list[dict[int, int]] = []
    for tc in tile_cands:
        if tc not in seen_t:
            seen_t.append(tc)

    for tiles in seen_t:
        model.clear_hints()
        seen_v: set[int] = set()

        def hint(v: cp_model.IntVar, val: int, seen: set[int] = seen_v) -> None:
            if v.index not in seen:
                seen.add(v.index)
                model.add_hint(v, val)

        ok = True
        for fid, t_val in tiles.items():
            if fid in mv.tile_vars:
                hint(mv.tile_vars[fid], t_val)
        for oid in mv.op_ids:
            fid = mv.fold_of[oid]
            tv = tiles[fid] if fid is not None else 0
            if (tv, 0, 0, False) not in params.op_costs[raw_by_int[oid]]:
                ok = False
                break
            hint(mv.layout_vars[oid], 0)
            hint(mv.method_vars[oid], 0)
            hint(mv.hoist_vars[oid], 0)
            hint(mv.shifts[oid], 0)
            if oid in mv.rank_vars:
                hint(mv.rank_vars[oid], ranks[oid])
        for eid, rv in mv.edge_rank_vars.items():
            if eid in edge_ranks:
                hint(rv, edge_ranks[eid])
        if not ok:
            continue

        for s in range(mv.num_shapes):
            cur = 0
            for eid in input_edges:
                etbl = params.edge_costs.get(eid, {})
                if (0, 0, 0, 0) in etbl and (int(eid), 0, 0, 0, s) in mv.edge_starts:
                    hint(mv.edge_starts[(int(eid), 0, 0, 0, s)], cur)
                    cur += etbl[(0, 0, 0, 0)][s].duration_ticks
            for oid in topo:
                fid = mv.fold_of[oid]
                tv = tiles[fid] if fid is not None else 0
                dur = params.op_costs[raw_by_int[oid]][(tv, 0, 0, False)][s].duration_ticks
                hint(mv.starts[(oid, s)], cur)
                cur += dur
                for eid in edges_after.get(oid, ()):
                    etbl = params.edge_costs.get(eid, {})
                    if (tv, 0, 0, 0) in etbl and (int(eid), 0, 0, 0, s) in mv.edge_starts:
                        hint(mv.edge_starts[(int(eid), 0, 0, 0, s)], cur)
                        cur += etbl[(tv, 0, 0, 0)][s].duration_ticks
            if cur > mv.horizons[s]:
                ok = False
                break
            hint(mv.periods[s], cur)
        if ok:
            return True
    model.clear_hints()
    return False
