"""Independent TCB constraint checker for `Program` and `Solution` (zero solver/ortools)."""

from __future__ import annotations

from ..ir.schedule.ir import OpId, op_tag
from ..result import Err, Ok, Result, collect
from ..structures.interval import DemandSpan, peak_load
from .certificate import Violations
from .check_edges import (
    check_excl_queue,
    check_unmatched_edges,
    edge_demand_spans,
    resolve_edges,
)
from .program.law import (
    Capacity,
    Constraint,
    Coupling,
    CouplingKind,
    Guard,
    ObjectiveMetric,
    Precedence,
    ShiftScope,
    Span,
)
from .program.model import OpKey, Program, SegmentSpec, Solution

__all__ = ["check_solution"]

RankItem = tuple[bool, int]


def check_solution(program: Program, solution: Solution) -> Result[None, Violations]:
    """Independently verifies exact domains, shared 1D ranks over ops+edges, wrap, and timings."""
    vars_p, params = program.variables, program.parameters
    seq_v, ten_v, meth_v = vars_p.sequence, vars_p.tensor, vars_p.method
    n_shapes = len(params.shapes)
    if len(solution.sequence.timings) != n_shapes:
        return Err(Violations.one("Solution", "timings length mismatch with Program shapes"))

    exp_fold_set = frozenset(seq_v.folds)
    exp_op_set = frozenset(int(o) for o in vars_p.op_ids)
    if frozenset(solution.sequence.tiles) != exp_fold_set:
        return Err(Violations.one("Domain", "solution tiles key set does not match Program folds"))
    if frozenset(solution.sequence.hoists) != exp_op_set:
        return Err(Violations.one("Domain", "solution hoists key set does not match Program ops"))
    if frozenset(solution.sequence.shifts) != exp_op_set:
        return Err(Violations.one("Domain", "solution shifts key set does not match Program ops"))
    if frozenset(solution.tensor.layouts) != exp_op_set:
        return Err(Violations.one("Domain", "solution layouts key set does not match Program ops"))
    if frozenset(solution.method.methods) != exp_op_set:
        return Err(Violations.one("Domain", "solution methods key set does not match Program ops"))

    op_keys: dict[OpId, OpKey] = {}
    shifts: dict[int, int] = {}
    for oid in vars_p.op_ids:
        oi, tag = int(oid), op_tag(oid)
        fid = seq_v.fold_of.get(oid)
        if fid is not None:
            t_val = solution.sequence.tiles[fid]
            if t_val not in seq_v.folds[fid]:
                return Err(Violations.one("Domain", f"{tag} tile {t_val!r} out of domain"))
        else:
            t_val = 0
        lu = solution.tensor.layouts[oi]
        if lu < 0 or lu >= len(ten_v.layouts.get(oid, ())):
            return Err(Violations.one("Domain", f"{tag} layout {lu} out of domain"))
        mu = solution.method.methods[oi]
        if mu < 0 or mu >= len(meth_v.methods.get(oid, ())):
            return Err(Violations.one("Domain", f"{tag} method {mu} out of domain"))
        ho = solution.sequence.hoists[oi]
        if ho and oid not in seq_v.hoistable:
            return Err(Violations.one("Domain", f"{tag} is not hoistable"))
        sh = solution.sequence.shifts[oi]
        smax = seq_v.shift_max.get(oid, 0)
        if sh < 0 or sh > smax:
            return Err(Violations.one("Domain", f"{tag} shift {sh} outside [0, {smax}]"))
        if (
            sh > 0
            and oid not in seq_v.inner_shift
            and program.objective.metric is ObjectiveMetric.FINITE_EXECUTION_LATENCY
            and program.objective.layers <= 1
        ):
            return Err(Violations.one("FinitePeel", f"{tag} outer shift illegal when layers <= 1"))
        if sh >= 1 and fid is not None:
            if oid in seq_v.inner_shift:
                sh_fid = fid
            else:
                enc = seq_v.fold_enclosing.get(fid, (fid,))
                sh_fid = enc[0] if enc else fid
            sh_tile = solution.sequence.tiles.get(sh_fid)
            if (
                sh_tile is not None
                and (sh_fid, sh_tile) in seq_v.fold_min_trips
                and seq_v.fold_min_trips[(sh_fid, sh_tile)] < 2
            ):
                mt_v = seq_v.fold_min_trips[(sh_fid, sh_tile)]
                msg = f"{tag} shift {sh} requires >=2 trips, tile {sh_tile} has {mt_v}"
                return Err(Violations.one("ShiftTrips", msg))
        shifts[oi] = sh
        key: OpKey = (t_val, lu, mu, ho)
        if key not in params.op_costs.get(oid, {}):
            return Err(Violations.one("Domain", f"{tag} key {key} absent from op_costs"))
        op_keys[oid] = key

    for s, tm in enumerate(solution.sequence.timings):
        if tm.shape != s or tm.period < 0:
            return Err(Violations.one("Timing", f"malformed timing at shape {s}"))
        if frozenset(tm.starts) != exp_op_set or frozenset(tm.ends) != exp_op_set:
            return Err(Violations.one("Timing", f"s{s} starts/ends op set mismatch"))
        for oid in vars_p.op_ids:
            oi, tag = int(oid), op_tag(oid)
            st, en = tm.starts[oi], tm.ends[oi]
            if st < 0 or en < st or en > tm.period:
                return Err(Violations.one("Timing", f"{tag} [{st},{en}] outside [0,{tm.period}]"))
            exp_dur = params.op_costs[oid][op_keys[oid]][s].duration_ticks
            if en - st != exp_dur:
                return Err(Violations.one("Duration", f"{tag} s{s} dur {en - st} != {exp_dur}"))

    edge_res = resolve_edges(program, solution, shifts)
    if isinstance(edge_res, Err):
        return edge_res
    active_edges = edge_res.value
    inner_shift = seq_v.inner_shift

    default_segs: list[SegmentSpec] = (
        [SegmentSpec((), "", tuple(int(o) for o in vars_p.op_ids), None)] if vars_p.op_ids else []
    )
    raw_segs: list[SegmentSpec] = list(seq_v.segments) if seq_v.segments else default_segs
    active_s0 = active_edges[0] if active_edges else ()
    if any(ae.producer is None for ae in active_s0) and not any(sg.path == () for sg in raw_segs):
        raw_segs.insert(0, SegmentSpec((), "", (), None))
    segs = tuple(raw_segs)
    top_seg = next((i for i, sg in enumerate(segs) if sg.path == ()), 0)
    seg_of: dict[int, int] = {o: idx for idx, seg in enumerate(segs) for o in seg.op_ids}
    edge_seg_of: dict[int, int] = {}
    seg_edges: dict[int, list[int]] = {i: [] for i in range(len(segs))}
    for ae in active_s0:
        es = top_seg if ae.producer is None else seg_of.get(ae.producer, top_seg)
        edge_seg_of[ae.edge_id] = es
        seg_edges[es].append(ae.edge_id)

    exp_paths = {seg.path for seg in segs}
    if set(solution.sequence.ranks) != exp_paths:
        return Err(Violations.one("Rank", "ranks segment paths do not match Program segments"))
    item_pos: dict[RankItem, int] = {}
    item_seg: dict[RankItem, int] = {}
    item_hoist: dict[RankItem, bool] = {}
    for seg_i, seg in enumerate(segs):
        perm = solution.sequence.ranks[seg.path]
        if len(perm) != len(seg.op_ids) or set(perm) != set(seg.op_ids):
            return Err(
                Violations.one("Rank", f"segment {seg.path} rank is not a valid permutation")
            )
        s_eids = seg_edges.get(seg_i, [])
        total_n = len(perm) + len(s_eids)
        taken: set[int] = set()
        for eid in s_eids:
            pos = solution.sequence.edge_ranks[eid]
            if pos < 0 or pos >= total_n or pos in taken:
                return Err(Violations.one("Rank", f"edge:{eid} rank {pos} invalid in segment"))
            taken.add(pos)
            item_pos[(True, eid)] = pos
            item_seg[(True, eid)] = seg_i
        free_slots = [idx for idx in range(total_n) if idx not in taken]
        for slot, oi in zip(free_slots, perm, strict=True):
            item_pos[(False, oi)] = slot
            item_seg[(False, oi)] = seg_i
            item_hoist[(False, oi)] = solution.sequence.hoists[oi]
    for ae in active_s0:
        item_hoist[(True, ae.edge_id)] = (
            False if ae.producer is None else solution.sequence.hoists[ae.producer]
        )
        e_it: RankItem = (True, ae.edge_id)
        if (
            ae.producer is not None
            and item_seg.get((False, ae.producer)) == item_seg.get(e_it)
            and item_pos[(False, ae.producer)] > item_pos[e_it]
        ):
            msg = f"rank inverts producer {op_tag(ae.producer)}->edge:{ae.edge_id}"
            return Err(Violations.one("Rank", msg))
        cons = ae.consumers or ((ae.consumer, ae.wrap_k),)
        for c_id, c_wk in cons:
            if (
                c_wk == 0
                and item_seg.get(e_it) == item_seg.get((False, c_id))
                and item_hoist[e_it] == item_hoist[(False, c_id)]
                and item_pos[e_it] > item_pos[(False, c_id)]
            ):
                return Err(
                    Violations.one("Rank", f"rank inverts edge:{ae.edge_id}->{op_tag(c_id)}")
                )
            if (
                ae.war
                and c_wk > 0
                and item_seg.get(e_it) == item_seg.get((False, c_id))
                and item_hoist[e_it] == item_hoist[(False, c_id)]
                and item_pos[(False, c_id)] > item_pos[e_it]
            ):
                return Err(
                    Violations.one(
                        "Rank", f"rank inverts carry WAR {op_tag(c_id)}->edge:{ae.edge_id}"
                    )
                )

    rank_pos: dict[int, int] = {
        it[1]: pos for it, pos in item_pos.items() if not it[0]
    }

    # Build fold member sets for exact fold-boundary [L, H) events.
    fold_members: dict[int, list[int]] = {}
    for oid in vars_p.op_ids:
        if (fid := seq_v.fold_of.get(oid)) is not None:
            for ef in seq_v.fold_enclosing.get(fid, (fid,)):
                fold_members.setdefault(ef, []).append(int(oid))

    def fold_lh(fid: int, s: int) -> tuple[int, int]:
        tm = solution.sequence.timings[s]
        mems = [
            m for m in fold_members.get(fid, ()) if not solution.sequence.hoists.get(m, False)
        ]
        if not mems:
            return (0, tm.period)
        return (min(tm.starts[m] for m in mems), max(tm.ends[m] for m in mems))

    def guard_active(owner: int | None, guard: Guard) -> bool:
        if owner is None or guard.unconditional:
            return True
        t_v, lu, mu, ho = op_keys[OpId(owner)]
        if guard.tile is not None and t_v != guard.tile:
            return False
        if guard.layout is not None and lu != guard.layout:
            return False
        if guard.method is not None and mu != guard.method:
            return False
        return guard.hoist is None or ho == guard.hoist

    def check_constraint(c: Constraint) -> Result[None, Violations]:
        match c:
            case Coupling(left=lf, right=rt, kind=kind):
                ho_l = solution.sequence.hoists.get(lf, False)
                ho_r = solution.sequence.hoists.get(rt, False)
                match kind:
                    case CouplingKind.HOIST_EQ if ho_l != ho_r:
                        return Err(Violations.one("Coupling", f"hoist {op_tag(lf)}!={rt}"))
                    case CouplingKind.SHIFT_IMPLIES_HOIST if shifts[lf] > int(ho_r):
                        return Err(Violations.one("Coupling", f"shift {op_tag(lf)}>{rt}"))
                    case CouplingKind.SHIFT_EQ if shifts[lf] != shifts[rt]:
                        return Err(Violations.one("Coupling", f"shift {op_tag(lf)}!={rt}"))
                    case (
                        CouplingKind.HOIST_EQ
                        | CouplingKind.SHIFT_IMPLIES_HOIST
                        | CouplingKind.SHIFT_EQ
                    ):
                        return Ok(None)

            case Precedence(
                producer=p,
                consumer=q,
                distance=dist,
                scope=scope,
                rf_war=rf_war,
                consumer_layouts=cl,
                barrier=barrier,
                dm_war=dm_war,
                shift_barrier=shift_barrier,
            ):
                if cl is not None and op_keys[OpId(q)][1] not in cl:
                    return Ok(None)
                if shift_barrier:
                    sp_v, sq_v = shifts[p], shifts[q]
                    if (
                        rank_pos
                        and p != q
                        and seg_of.get(p) is not None
                        and seg_of.get(p) == seg_of.get(q)
                        and solution.sequence.hoists.get(p, False)
                        == solution.sequence.hoists.get(q, False)
                    ):
                        if sp_v < sq_v and rank_pos[p] > rank_pos[q]:
                            return Err(
                                Violations.one(
                                    "Rank", f"rank inverts shift barrier {op_tag(p)}->{op_tag(q)}"
                                )
                            )
                        if sp_v > sq_v and rank_pos[q] > rank_pos[p]:
                            return Err(
                                Violations.one(
                                    "Rank", f"rank inverts shift barrier {op_tag(q)}->{op_tag(p)}"
                                )
                            )
                    return Ok(None)
                if barrier:
                    sp_v = 0 if scope is ShiftScope.CONSUMER else shifts[p]
                    sq_v = 0 if scope is ShiftScope.PRODUCER else shifts[q]
                    if (
                        rank_pos
                        and p != q
                        and seg_of.get(p) is not None
                        and seg_of.get(p) == seg_of.get(q)
                        and solution.sequence.hoists.get(p, False)
                        == solution.sequence.hoists.get(q, False)
                    ):
                        if ((sp_v == 0 and sq_v == 0) or sp_v < sq_v) and rank_pos[p] > rank_pos[q]:
                            return Err(
                                Violations.one(
                                    "Rank", f"rank inverts barrier {op_tag(p)}->{op_tag(q)}"
                                )
                            )
                        if sp_v > sq_v and rank_pos[q] > rank_pos[p]:
                            return Err(
                                Violations.one(
                                    "Rank", f"rank inverts shifted barrier {op_tag(q)}->{op_tag(p)}"
                                )
                            )
                    if sp_v == 0 and sq_v == 0:
                        for s in range(n_shapes):
                            tm = solution.sequence.timings[s]
                            if tm.ends[p] > tm.starts[q]:
                                msg = f"barrier {op_tag(p)}->{q} s{s} {tm.ends[p]}>{tm.starts[q]}"
                                return Err(Violations.one("Precedence", msg))
                    return Ok(None)
                match scope:
                    case ShiftScope.NONE:
                        ds = 0
                    case ShiftScope.PRODUCER:
                        ds = shifts[p]
                    case ShiftScope.CONSUMER:
                        ds = -shifts[q]
                    case ShiftScope.BOTH:
                        ds = shifts[p] - shifts[q]
                        if seq_v.shift_max.get(OpId(q), 0) > 0 and shifts[p] < shifts[q] - dist:
                            msg = f"shift order {op_tag(p)} -> {op_tag(q)}"
                            return Err(Violations.one("Precedence", msg))
                if (
                    rank_pos
                    and p != q
                    and seg_of.get(p) is not None
                    and seg_of.get(p) == seg_of.get(q)
                    and solution.sequence.hoists.get(p, False)
                    == solution.sequence.hoists.get(q, False)
                ):
                    if ds + dist == 0 and rank_pos[p] > rank_pos[q]:
                        return Err(
                            Violations.one("Rank", f"rank inverts precedence {op_tag(p)}->{q}")
                        )
                    if (rf_war or dm_war) and ds + dist > 0 and rank_pos[q] > rank_pos[p]:
                        return Err(
                            Violations.one("Rank", f"rank inverts carry WAR {op_tag(q)}->{p}")
                        )
                for s in range(n_shapes):
                    tm = solution.sequence.timings[s]
                    rhs = (ds + dist) * tm.period
                    if tm.ends[p] - tm.starts[q] > rhs:
                        return Err(
                            Violations.one(
                                "Precedence",
                                f"{op_tag(p)}->{q} s{s} {tm.ends[p]}-{tm.starts[q]}>{rhs}",
                            )
                        )
                    if rf_war and p != q and ds + dist > 0 and tm.ends[q] > tm.starts[p]:
                        return Err(
                            Violations.one("Precedence", f"carry WAR {op_tag(q)}->{op_tag(p)} s{s}")
                        )
                return Ok(None)

            case Capacity(resource=rid, shape=s, limit=lim, demands=dems, enforce_zero_duration=ez):
                if rid not in params.resource_limits:
                    return Err(Violations.one("Capacity", f"unknown resource pool r{rid} s{s}"))
                tm = solution.sequence.timings[s]
                period = tm.period
                static_load = 0
                spans: list[DemandSpan] = []
                any_wrap = False
                excl_ops: list[int] = []
                non_wrap_by_span: dict[tuple[int | None, Span], int] = {}
                for d in dems:
                    if d.amount <= 0 or not guard_active(d.owner, d.guard):
                        continue
                    if d.span.is_static:
                        static_load += d.amount
                        continue
                    if ez and d.amount > lim:
                        return Err(
                            Violations.one("Capacity", f"r{rid} s{s} demand {d.amount} > {lim}")
                        )
                    if ez and not d.span.wrap and d.span.begin is not None and d.span.ends:
                        sk = (d.owner, d.span)
                        non_wrap_by_span[sk] = non_wrap_by_span.get(sk, 0) + d.amount
                    if (
                        lim == 1
                        and not ez
                        and d.amount == 1
                        and not d.span.wrap
                        and d.owner is not None
                        and d.span.begin == d.owner
                        and d.span.ends == (d.owner,)
                        and d.owner not in excl_ops
                    ):
                        excl_ops.append(d.owner)
                    if d.span.begin is not None:
                        a = tm.starts[d.span.begin]
                    elif d.span.begins:
                        a = min(tm.starts[k] for k in d.span.begins)
                    else:
                        a = 0
                    cons = d.span.wrap_consumers(d.owner)
                    if d.span.wrap and cons:
                        if (
                            d.owner is not None
                            and OpId(d.owner) in inner_shift
                            and d.span.distance == 0
                        ):
                            fid_o = seq_v.fold_of.get(OpId(d.owner))
                            l_b, h_b = fold_lh(fid_o, s) if fid_o is not None else (0, period)
                            b_read = max(tm.ends[c] for c in cons)
                            max_d = max(
                                (shifts.get(d.owner, 0) - shifts.get(c, 0) for c in cons),
                                default=0,
                            )
                            if max_d <= 0:
                                hi = max(tm.ends[d.owner], b_read)
                                if hi > a:
                                    spans.append(DemandSpan(a, hi, d.amount))
                            else:
                                if h_b > a:
                                    spans.append(DemandSpan(a, h_b, d.amount))
                                if b_read > l_b:
                                    spans.append(DemandSpan(l_b, b_read, d.amount))
                                if max_d > 1 and h_b > l_b:
                                    spans.append(DemandSpan(l_b, h_b, d.amount * (max_d - 1)))
                            continue
                        any_wrap = True
                        lead = (
                            d.span.begin is not None
                            and d.span.ends
                            and d.span.ends[0] == d.span.begin
                            and len(d.span.ends) > 1
                        )
                        b_terms = (
                            [tm.ends[d.span.begin]]
                            if lead and d.span.begin is not None
                            else [tm.ends[k] for k in d.span.ends if k == d.owner]
                        )
                        p_sh = shifts.get(d.owner, 0) if d.owner is not None else 0
                        for c_id in cons:
                            c_sh = 0 if OpId(c_id) in inner_shift else shifts.get(c_id, 0)
                            b_terms.append(tm.ends[c_id] + (p_sh - c_sh + d.span.distance) * period)
                        b = max(0, *b_terms)
                        if b > a:
                            if period > 0:
                                spans.append(DemandSpan(a, b, d.amount))
                            else:
                                static_load += d.amount
                    else:
                        b = max((tm.ends[k] for k in d.span.ends), default=period)
                        if b > a:
                            spans.append(DemandSpan(a, b, d.amount))

                if lim == 1 and not ez:
                    q_rows: list[tuple[int, bool, int, RankItem, int, int]] = []
                    for oa in excl_ops:
                        it_o: RankItem = (False, oa)
                        if it_o in item_pos and it_o in item_seg:
                            q_rows.append(
                                (
                                    item_seg[it_o],
                                    item_hoist[it_o],
                                    item_pos[it_o],
                                    it_o,
                                    tm.starts[oa],
                                    tm.ends[oa],
                                )
                            )
                    for ae in active_edges[s]:
                        amt = next((val for r, val in ae.demands if r == rid), 0)
                        if amt != 1:
                            continue
                        it_e: RankItem = (True, ae.edge_id)
                        if it_e in item_pos and it_e in item_seg:
                            q_rows.append(
                                (
                                    item_seg[it_e],
                                    item_hoist[it_e],
                                    item_pos[it_e],
                                    it_e,
                                    ae.start,
                                    ae.start + ae.dur,
                                )
                            )
                    if isinstance(q_res := check_excl_queue(q_rows, rid, s), Err):
                        return q_res

                if ez and n_shapes > 1 and non_wrap_by_span:
                    rem_lim = lim - static_load
                    nw = [
                        (sp.begin, sp.ends, amt)
                        for (_ow, sp), amt in non_wrap_by_span.items()
                        if sp.begin is not None and sp.ends and amt > 0
                    ]
                    for i_a in range(len(nw)):
                        a_beg, a_ends, a_amt = nw[i_a]
                        it_a: RankItem = (False, a_beg)
                        if it_a not in item_seg:
                            continue
                        a_seg = item_seg[it_a]
                        a_ho = item_hoist[it_a]
                        for i_b in range(i_a + 1, len(nw)):
                            b_beg, b_ends, b_amt = nw[i_b]
                            it_b: RankItem = (False, b_beg)
                            if (
                                a_beg == b_beg
                                or a_amt + b_amt <= rem_lim
                                or item_seg.get(it_b) != a_seg
                                or item_hoist.get(it_b) != a_ho
                            ):
                                continue
                            if item_pos[it_a] < item_pos[it_b]:
                                for ea in a_ends:
                                    if tm.ends[ea] > tm.starts[b_beg]:
                                        msg = (
                                            f"r{rid} s{s} {op_tag(a_beg)}<{op_tag(b_beg)} "
                                            f"{op_tag(ea)} {tm.ends[ea]}>{tm.starts[b_beg]}"
                                        )
                                        return Err(Violations.one("CapacityRank", msg))
                                    it_ea: RankItem = (False, ea)
                                    if (
                                        ea != b_beg
                                        and item_seg.get(it_ea) == a_seg
                                        and item_hoist.get(it_ea) == a_ho
                                        and item_pos[it_ea] >= item_pos[it_b]
                                    ):
                                        msg = (
                                            f"r{rid} s{s} span end {op_tag(ea)} ranked after "
                                            f"{op_tag(b_beg)}"
                                        )
                                        return Err(Violations.one("CapacityRank", msg))
                            else:
                                for eb in b_ends:
                                    if tm.ends[eb] > tm.starts[a_beg]:
                                        msg = (
                                            f"r{rid} s{s} {op_tag(b_beg)}<{op_tag(a_beg)} "
                                            f"{op_tag(eb)} {tm.ends[eb]}>{tm.starts[a_beg]}"
                                        )
                                        return Err(Violations.one("CapacityRank", msg))
                                    it_eb: RankItem = (False, eb)
                                    if (
                                        eb != a_beg
                                        and item_seg.get(it_eb) == a_seg
                                        and item_hoist.get(it_eb) == a_ho
                                        and item_pos[it_eb] >= item_pos[it_a]
                                    ):
                                        msg = (
                                            f"r{rid} s{s} span end {op_tag(eb)} ranked after "
                                            f"{op_tag(a_beg)}"
                                        )
                                        return Err(Violations.one("CapacityRank", msg))

                e_spans, e_wrap = edge_demand_spans(active_edges[s], rid, tm, ez)
                spans.extend(e_spans)
                if e_wrap:
                    any_wrap = True
                dyn = peak_load(spans, period=period if (any_wrap and period > 0) else None)
                if static_load + dyn > lim:
                    return Err(
                        Violations.one("Capacity", f"r{rid} s{s} peak {static_load + dyn} > {lim}")
                    )
                return Ok(None)

    covered = frozenset(
        (c.resource, c.shape) for c in program.constraints if isinstance(c, Capacity)
    )
    rank_ctx = (item_pos, item_seg, item_hoist)
    return collect(
        (
            *(check_constraint(c) for c in program.constraints),
            check_unmatched_edges(program, solution, active_edges, covered, rank_ctx),
        ),
        Violations(),
    ).map(lambda _: None)
