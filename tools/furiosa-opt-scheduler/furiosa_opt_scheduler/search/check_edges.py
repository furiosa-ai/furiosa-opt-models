"""Independent edge-transfer timing, slack, rank, and resource-span checks for `check_solution`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..result import Err, Ok, Result
from ..structures.interval import DemandSpan, peak_load
from .certificate import Violations
from .program.law import ResourceId, ShiftScope
from .program.model import EdgeId, Program, ShapeTiming, Solution

__all__ = [
    "ActiveEdge",
    "check_excl_queue",
    "check_unmatched_edges",
    "edge_demand_spans",
    "resolve_edges",
]

RankItem = tuple[bool, int]


@dataclass(frozen=True, slots=True)
class ActiveEdge:
    """Resolved active edge transfer for one corner shape."""

    edge_id: int
    producer: int | None
    consumer: int
    start: int
    dur: int
    wrap_k: int
    demands: tuple[tuple[int, int], ...]
    consumers: tuple[tuple[int, int], ...] = ()
    war: bool = False


def resolve_edges(
    program: Program,
    solution: Solution,
    shifts: PyMapping[int, int],
) -> Result[tuple[tuple[ActiveEdge, ...], ...], Violations]:
    """Verifies every value-keyed edge plan, price row, execution window, shift, and slack."""
    vars_p, params = program.variables, program.parameters
    seq_v, ten_v = vars_p.sequence, vars_p.tensor
    n_shapes = len(params.shapes)
    per_shape: list[list[ActiveEdge]] = [[] for _ in range(n_shapes)]
    active_ids: set[int] = set()

    for ed in ten_v.edges:
        eid = int(ed.id)
        p: int | None = int(ed.producer) if ed.producer is not None else None
        q = int(ed.consumer)
        lu = 0 if p is None else solution.tensor.layouts[p]
        lw = solution.tensor.layouts[q]
        if (plans := ed.plans.get((lu, lw))) is None:
            continue
        if not plans:
            return Err(Violations.one("Edge", f"edge:{eid} infeasible pair {(lu, lw)}"))
        if eid not in solution.tensor.edges:
            return Err(Violations.one("Edge", f"edge:{eid} missing selected plan index"))
        pidx = solution.tensor.edges[eid]
        if pidx < 0 or pidx >= len(plans):
            return Err(Violations.one("Edge", f"edge:{eid} plan {pidx} out of range"))
        fid = None if ed.producer is None else seq_v.fold_of.get(ed.producer)
        if fid is None and ed.producer is not None:
            fid = seq_v.fold_of.get(ed.consumer)
        t_v = solution.sequence.tiles.get(fid, 0) if fid is not None else 0
        row = params.edge_costs.get(EdgeId(eid), {}).get((t_v, lu, lw, pidx))
        if row is None:
            return Err(
                Violations.one("Edge", f"edge:{eid} missing edge_costs {(t_v, lu, lw, pidx)}")
            )
        active_ids.add(eid)
        p_sh = 0 if p is None else shifts[p]
        exp_es = p_sh
        if eid not in solution.sequence.edge_shifts:
            return Err(Violations.one("Edge", f"edge:{eid} missing explicit edge_shift"))
        if solution.sequence.edge_shifts[eid] != exp_es:
            msg = f"edge:{eid} edge_shift {solution.sequence.edge_shifts[eid]} != {exp_es}"
            return Err(Violations.one("Edge", msg))
        all_cons = tuple(int(c) for c in (ed.consumers or (ed.consumer,)))
        cons_wraps = tuple(
            (
                c_id,
                (
                    0
                    if ed.scope is ShiftScope.NONE
                    else p_sh
                    if ed.scope is ShiftScope.PRODUCER
                    else -shifts[c_id]
                    if ed.scope is ShiftScope.CONSUMER
                    else p_sh - shifts[c_id]
                )
                + ed.distance,
            )
            for c_id in all_cons
        )
        wrap_k = next(wk for c_id, wk in cons_wraps if c_id == q)
        for s in range(n_shapes):
            tm = solution.sequence.timings[s]
            e_dur = row[s].duration_ticks
            st = tm.edge_starts.get(eid)
            if st is None:
                return Err(Violations.one("EdgeTiming", f"edge:{eid} s{s} missing start tick"))
            lb = 0 if p is None else tm.ends[p]
            if st < lb or st + e_dur > tm.period:
                return Err(
                    Violations.one(
                        "EdgeTiming",
                        f"edge:{eid} s{s} [{st},{st + e_dur}] outside [{lb},{tm.period}]",
                    )
                )
            for c_id, c_wk in cons_wraps:
                if st + e_dur - tm.starts[c_id] > c_wk * tm.period:
                    return Err(
                        Violations.one(
                            "EdgePrecedence",
                            f"edge:{eid}->op:{c_id} s{s} transfer exceeds slack",
                        )
                    )
            for rid, amt in row[s].resource_demands:
                if rid not in params.resource_limits:
                    return Err(Violations.one("EdgeCapacity", f"edge:{eid} unknown pool r{rid}"))
                lim = params.resource_limits[rid]
                if amt > lim:
                    return Err(
                        Violations.one("EdgeCapacity", f"edge:{eid} r{rid} {amt} > {lim}")
                    )
            per_shape[s].append(
                ActiveEdge(
                    eid, p, q, st, e_dur, wrap_k, row[s].resource_demands, cons_wraps, ed.war
                )
            )

    if set(solution.tensor.edges) != active_ids:
        return Err(Violations.one("Edge", "solution tensor.edges keys do not match active edges"))
    if set(solution.sequence.edge_shifts) != active_ids:
        return Err(Violations.one("Edge", "solution edge_shifts keys do not match active edges"))
    if set(solution.sequence.edge_ranks) != active_ids:
        return Err(Violations.one("Rank", "solution edge_ranks keys do not match active edges"))

    for s, tm in enumerate(solution.sequence.timings):
        extra = set(tm.edge_starts) - active_ids
        if extra:
            return Err(
                Violations.one("EdgeTiming", f"s{s} extra edge_starts {sorted(extra)}")
            )
    return Ok(tuple(tuple(items) for items in per_shape))


def edge_demand_spans(
    edges: tuple[ActiveEdge, ...],
    rid: int,
    tm: ShapeTiming,
    is_memory: bool,
) -> tuple[list[DemandSpan], bool]:
    """Builds exact-start engine execution spans or periodic memory live spans for `rid`."""
    spans: list[DemandSpan] = []
    any_wrap = False
    period = tm.period
    for ae in edges:
        amt = next((val for r, val in ae.demands if r == rid), 0)
        if amt <= 0:
            continue
        if is_memory:
            cons = ae.consumers or ((ae.consumer, ae.wrap_k),)
            b = max(tm.ends[c_id] + c_wk * period for c_id, c_wk in cons)
            if any(c_wk > 0 for _, c_wk in cons):
                any_wrap = True
            if b > ae.start:
                spans.append(DemandSpan(ae.start, b, amt))
        elif ae.dur > 0:
            spans.append(DemandSpan(ae.start, ae.start + ae.dur, amt))
    return spans, any_wrap


def check_excl_queue(
    entries: list[tuple[int, bool, int, RankItem, int, int]],
    rid: int,
    shape: int,
) -> Result[None, Violations]:
    """Verifies monotonic exclusive-engine service order linearly by `(segment, hoist, rank)`."""
    if len(entries) < 2:
        return Ok(None)
    entries.sort(key=lambda x: (x[0], x[1], x[2]))
    prev_grp: tuple[int, bool] | None = None
    prev_item: RankItem | None = None
    prev_end = -1
    for seg_i, ho, _pos, item, st, en in entries:
        grp = (seg_i, ho)
        if grp == prev_grp and prev_item is not None and prev_end > st:
            a_lbl = f"edge:{prev_item[1]}" if prev_item[0] else f"op:{prev_item[1]}"
            b_lbl = f"edge:{item[1]}" if item[0] else f"op:{item[1]}"
            msg = f"r{rid} s{shape} {a_lbl} ranked before {b_lbl} but ends {prev_end} > {st}"
            return Err(Violations.one("Rank", msg))
        prev_grp, prev_item, prev_end = grp, item, en
    return Ok(None)


def check_unmatched_edges(
    program: Program,
    solution: Solution,
    active: tuple[tuple[ActiveEdge, ...], ...],
    covered: frozenset[tuple[int, int]],
    rank_ctx: tuple[PyMapping[RankItem, int], PyMapping[RankItem, int], PyMapping[RankItem, bool]],
) -> Result[None, Violations]:
    """Sweeps edge-only pools for capacity AND shared 1D rank exclusive-engine order."""
    item_pos, item_seg, item_hoist = rank_ctx
    mem_rids = frozenset(int(r) for r in ResourceId if r.is_memory)
    for s, edges in enumerate(active):
        tm = solution.sequence.timings[s]
        seen_rids = {rid for ae in edges for rid, amt in ae.demands if amt > 0}
        for rid in sorted(seen_rids):
            if (rid, s) in covered:
                continue
            if rid not in program.parameters.resource_limits:
                return Err(Violations.one("EdgeCapacity", f"unknown pool r{rid} s{s}"))
            lim = program.parameters.resource_limits[rid]
            is_mem = rid in mem_rids
            if lim == 1 and not is_mem:
                q_rows: list[tuple[int, bool, int, RankItem, int, int]] = []
                for ae in edges:
                    amt = next((val for r, val in ae.demands if r == rid), 0)
                    if amt != 1:
                        continue
                    it: RankItem = (True, ae.edge_id)
                    if it in item_pos and it in item_seg:
                        q_rows.append(
                            (
                                item_seg[it],
                                item_hoist[it],
                                item_pos[it],
                                it,
                                ae.start,
                                ae.start + ae.dur,
                            )
                        )
                if isinstance(q_res := check_excl_queue(q_rows, rid, s), Err):
                    return q_res
            spans, any_wrap = edge_demand_spans(edges, rid, tm, is_mem)
            dyn = peak_load(spans, period=tm.period if (any_wrap and tm.period > 0) else None)
            if dyn > lim:
                return Err(Violations.one("EdgeCapacity", f"r{rid} s{s} peak {dyn} > {lim}"))
    return Ok(None)
