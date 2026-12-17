"""Memory-safe lazy topological order and exact ASAP list scheduler for CP-SAT warmstarts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from .protocol import EdgeDomainLike, ProgramLike
from .schema import Capacity, Precedence

__all__ = ["WarmPicks", "asap_shape_schedule", "lazy_topo_order"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
INF_T = 10**15


@dataclass(frozen=True, slots=True)
class WarmPicks(Generic[OpT, EdgeT]):
    """Selected order, tiles, layouts, methods, and edge plans for one warmstart hint."""

    order: Sequence[int]
    tiles: Mapping[int, int]
    layouts: Mapping[int, int]
    methods: Mapping[int, int]
    active_edges: Mapping[int, tuple[tuple[int, int], int]]
    edge_by_w: Mapping[int, Sequence[EdgeDomainLike[OpT, EdgeT]]]
    fold_of: Mapping[int, int | None]


def lazy_topo_order(op_ids: Sequence[int], precs: Sequence[Precedence]) -> list[int]:
    """Post-order DFS over zero-distance precedences pulling producers just before consumers."""
    pos = {op: i for i, op in enumerate(op_ids)}
    preds: dict[int, list[int]] = {op: [] for op in op_ids}
    has_out: set[int] = set()
    for pr in precs:
        u, v = pr.producer, pr.consumer
        if pr.distance == 0 and u != v and u in pos and v in pos:
            preds[v].append(u)
            has_out.add(u)
    depth: dict[int, int] = {}

    def get_depth(u: int) -> int:
        if u not in depth:
            depth[u] = 0
            depth[u] = max((get_depth(p) + 1 for p in preds[u]), default=0)
        return depth[u]

    seen, order = set[int](), list[int]()

    def visit(u: int) -> None:
        if u not in seen:
            seen.add(u)
            for p in sorted(preds[u], key=lambda x: (-get_depth(x), pos[x])):
                visit(p)
            order.append(u)

    for op in (*(o for o in op_ids if o not in has_out), *op_ids):
        visit(op)
    return order


def asap_shape_schedule(
    program: ProgramLike[OpT, EdgeT],
    precs: Sequence[Precedence],
    picks: WarmPicks[OpT, EdgeT],
    shape_idx: int,
) -> tuple[dict[int, int], dict[tuple[int, int, int, int], int], int]:
    """Computes an ASAP feasible `(op_starts, edge_starts, period)` honoring all capacities."""

    def earliest_fit(
        intervals: list[tuple[int, int, int]], t0: int, dur: int, amt: int, limit: int
    ) -> int:
        if amt <= 0 or amt > limit:
            return t0
        cand = t0
        while True:
            ev: list[tuple[int, int]] = []
            hi = cand + dur
            for s, e, a in intervals:
                if e > cand and (dur == 0 or s < hi):
                    ev.append((max(s, cand), a))
                    if e < (hi if dur > 0 else INF_T):
                        ev.append((e, -a))
            ev.sort(key=lambda x: (x[0], x[1]))
            cur, bump = amt, -1
            for ts, delta in ev:
                cur += delta
                if cur > limit:
                    bump = ts
                    break
            if bump < 0:
                return cand
            nxt = min(
                (e for s, e, _ in intervals if s <= bump < e and cand < e < INF_T), default=-1
            )
            if nxt < 0:
                return cand
            cand = nxt

    order, fold_of = picks.order, picks.fold_of
    params = program.parameters
    raw_by_int = {int(oid): oid for oid in program.variables.op_ids}
    pos = {op: i for i, op in enumerate(order)}
    preds: dict[int, list[int]] = {op: [] for op in order}
    for pr in precs:
        u, v = pr.producer, pr.consumer
        if pr.distance == 0 and u != v and u in pos and v in pos:
            preds[v].append(u)

    eng_ivs: dict[int, list[tuple[int, int, int]]] = {}
    mem_caps = [
        c
        for c in program.constraints
        if isinstance(c, Capacity) and c.enforce_zero_duration and c.shape == shape_idx
    ]
    mem_lim: dict[int, int] = {c.resource: c.limit for c in mem_caps}
    mem_ivs: dict[int, list[tuple[int, int, int]]] = {c.resource: [] for c in mem_caps}
    span_open: dict[int, list[tuple[int, int, int]]] = {op: [] for op in order}
    span_close: dict[int, list[tuple[int, int, int, tuple[int, ...]]]] = {op: [] for op in order}
    static_mem: dict[int, int] = {c.resource: 0 for c in mem_caps}
    for cap in mem_caps:
        for d in cap.demands:
            g = d.guard
            ow = int(d.owner) if d.owner is not None else None
            fid = fold_of.get(ow) if ow is not None else None
            tv = picks.tiles[fid] if fid is not None else 0
            if (
                d.amount <= 0
                or (g.tile is not None and g.tile != tv)
                or (g.layout is not None and ow is not None and g.layout != picks.layouts[ow])
                or (g.method is not None and ow is not None and g.method != picks.methods[ow])
                or g.hoist is True
            ):
                continue
            if d.span.begin is None:
                static_mem[cap.resource] += d.amount
                continue
            b_op = int(d.span.begin)
            if b_op not in pos:
                continue
            e_ops = tuple(int(x) for x in d.span.ends if int(x) in pos)
            last_op = max(e_ops, key=lambda x: pos[x]) if e_ops else b_op
            slot = len(mem_ivs[cap.resource])
            mem_ivs[cap.resource].append((INF_T, INF_T, 0))
            span_open[b_op].append((cap.resource, slot, d.amount))
            span_close[last_op].append((cap.resource, slot, d.amount, e_ops or (b_op,)))

    op_starts: dict[int, int] = {}
    op_ends: dict[int, int] = {}
    edge_starts: dict[tuple[int, int, int, int], int] = {}
    res_lim, e_costs = params.resource_limits, params.edge_costs

    for op in order:
        t0 = max((op_ends[u] for u in preds[op] if u in op_ends), default=0)
        for e in picks.edge_by_w.get(op, ()):
            eid = int(e.id)
            if (act := picks.active_edges.get(eid)) is None:
                continue
            (lu, lw), pidx = act
            ef = fold_of.get(int(e.producer))
            ef = fold_of.get(int(e.consumer)) if ef is None else ef
            et = picks.tiles[ef] if ef is not None else 0
            sc = e_costs.get(e.id, {}).get((et, lu, lw, pidx))
            edur = sc[shape_idx].duration_ticks if sc is not None else 0
            edems = sc[shape_idx].resource_demands if sc is not None else ()
            et0 = op_ends.get(int(e.producer), 0)
            while True:
                nxt = et0
                for rid, amt in edems:
                    lim = res_lim.get(rid, amt)
                    nxt = max(nxt, earliest_fit(eng_ivs.setdefault(rid, []), et0, edur, amt, lim))
                if nxt == et0:
                    break
                et0 = nxt
            for rid, amt in edems:
                if edur > 0 and amt > 0:
                    eng_ivs.setdefault(rid, []).append((et0, et0 + edur, amt))
            edge_starts[(eid, lu, lw, pidx)] = et0
            t0 = max(t0, et0 + edur)

        fid = fold_of.get(op)
        tv = picks.tiles[fid] if fid is not None else 0
        row = params.op_costs[raw_by_int[op]].get((tv, picks.layouts[op], picks.methods[op], False))
        dur = row[shape_idx].duration_ticks if row is not None else 0
        dems = row[shape_idx].resource_demands if row is not None else ()
        open_sum: dict[int, int] = {}
        for rid, _slot, amt in span_open[op]:
            open_sum[rid] = open_sum.get(rid, 0) + amt

        t = t0
        while True:
            nxt = t
            for rid, amt in dems:
                if rid in mem_ivs:
                    continue
                lim = res_lim.get(rid, amt)
                nxt = max(nxt, earliest_fit(eng_ivs.setdefault(rid, []), t, dur, amt, lim))
            for rid, tot_amt in open_sum.items():
                eff_lim = max(0, mem_lim[rid] - static_mem[rid])
                live = [iv for iv in mem_ivs[rid] if iv[2] > 0]
                nxt = max(nxt, earliest_fit(live, t, 0, tot_amt, eff_lim))
            if nxt == t:
                break
            t = nxt

        op_starts[op] = t
        op_ends[op] = t + dur
        for rid, amt in dems:
            if rid not in mem_ivs and dur > 0 and amt > 0:
                eng_ivs.setdefault(rid, []).append((t, t + dur, amt))
        for rid, slot, amt in span_open[op]:
            mem_ivs[rid][slot] = (t, INF_T, amt)
        for rid, slot, amt, e_ops in span_close[op]:
            s_t = mem_ivs[rid][slot][0]
            close_t = max((op_ends.get(eo, t + dur) for eo in e_ops), default=t + dur)
            mem_ivs[rid][slot] = (s_t, max(s_t + 1, close_t), amt)

    return op_starts, edge_starts, max(op_ends.values(), default=0)
