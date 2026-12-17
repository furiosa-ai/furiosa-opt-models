"""Independent TCB constraint checker for `Program` and `Solution` (zero solver/ortools)."""

from __future__ import annotations

from ..ir.schedule.ir import OpId, op_tag
from ..result import Err, Ok, Result, collect
from ..structures.interval import DemandSpan, peak_load
from .certificate import Violations
from .program.law import Capacity, Constraint, Coupling, CouplingKind, Guard, Precedence, ShiftScope
from .program.model import EdgeId, OpKey, Program, Solution

__all__ = ["check_solution"]


def check_solution(program: Program, solution: Solution) -> Result[None, Violations]:
    """Independently verifies domains, timings, `Precedence`, `Capacity` wrap, and `Coupling`."""
    vars_p, params = program.variables, program.parameters
    seq_v, ten_v, meth_v = vars_p.sequence, vars_p.tensor, vars_p.method
    n_shapes = len(params.shapes)
    if len(solution.sequence.timings) != n_shapes:
        return Err(Violations.one("Solution", "timings length mismatch with Program shapes"))

    op_keys: dict[OpId, OpKey] = {}
    shifts: dict[int, int] = {}
    for oid in vars_p.op_ids:
        oi, tag = int(oid), op_tag(oid)
        fid = seq_v.fold_of.get(oid)
        if fid is not None:
            t_val = solution.sequence.tiles.get(fid)
            if t_val is None or t_val not in seq_v.folds.get(fid, ()):
                return Err(Violations.one("Domain", f"{tag} tile {t_val!r} out of domain"))
        else:
            t_val = 0
        lu = solution.tensor.layouts.get(oi, -1)
        if lu < 0 or lu >= len(ten_v.layouts.get(oid, ())):
            return Err(Violations.one("Domain", f"{tag} layout {lu} out of domain"))
        mu = solution.method.methods.get(oi, -1)
        if mu < 0 or mu >= len(meth_v.methods.get(oid, ())):
            return Err(Violations.one("Domain", f"{tag} method {mu} out of domain"))
        ho = solution.sequence.hoists.get(oi, False)
        if ho and oid not in seq_v.hoistable:
            return Err(Violations.one("Domain", f"{tag} is not hoistable"))
        sh = solution.sequence.shifts.get(oi, -1)
        smax = seq_v.shift_max.get(oid, 0)
        if sh < 0 or sh > smax:
            return Err(Violations.one("Domain", f"{tag} shift {sh} outside [0, {smax}]"))
        shifts[oi] = sh
        key: OpKey = (t_val, lu, mu, ho)
        if key not in params.op_costs.get(oid, {}):
            return Err(Violations.one("Domain", f"{tag} key {key} absent from op_costs"))
        op_keys[oid] = key

    for s, tm in enumerate(solution.sequence.timings):
        if tm.shape != s or tm.period < 0:
            return Err(Violations.one("Timing", f"malformed timing at shape {s}"))
        for oid in vars_p.op_ids:
            oi, tag = int(oid), op_tag(oid)
            if oi not in tm.starts or oi not in tm.ends:
                return Err(Violations.one("Timing", f"missing start/end for {tag} at shape {s}"))
            st, en = tm.starts[oi], tm.ends[oi]
            if st < 0 or en < st or en > tm.period:
                return Err(Violations.one("Timing", f"{tag} [{st},{en}] outside [0,{tm.period}]"))
            exp_dur = params.op_costs[oid][op_keys[oid]][s].duration_ticks
            if en - st != exp_dur:
                return Err(Violations.one("Duration", f"{tag} s{s} dur {en - st} != {exp_dur}"))

    edge_by_id = {int(e.id): e for e in ten_v.edges}
    inner_shift = seq_v.inner_shift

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
            case Coupling(left=lf, right=rt, kind=CouplingKind.HOIST_EQ):
                if solution.sequence.hoists.get(lf, False) != solution.sequence.hoists.get(
                    rt, False
                ):
                    msg = f"hoist mismatch {op_tag(lf)} vs {op_tag(rt)}"
                    return Err(Violations.one("Coupling", msg))
                return Ok(None)

            case Precedence(producer=p, consumer=q, edge=eid, distance=dist, scope=scope):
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
                ed = edge_by_id.get(eid) if eid is not None else None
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
                    if ed is not None:
                        lu, lw = solution.tensor.layouts[p], solution.tensor.layouts[q]
                        if (plans := ed.plans.get((lu, lw))) is not None:
                            if not plans:
                                return Err(
                                    Violations.one(
                                        "Edge", f"edge:{ed.id} infeasible pair {(lu, lw)}"
                                    )
                                )
                            pidx = solution.tensor.edges.get(int(ed.id), 0)
                            if pidx < 0 or pidx >= len(plans):
                                return Err(
                                    Violations.one("Edge", f"edge:{ed.id} plan out of range")
                                )
                            fid = seq_v.fold_of.get(OpId(p))
                            if fid is None:
                                fid = seq_v.fold_of.get(OpId(q))
                            t_v = solution.sequence.tiles.get(fid, 0) if fid is not None else 0
                            row = params.edge_costs.get(EdgeId(int(ed.id)), {}).get(
                                (t_v, lu, lw, pidx)
                            )
                            if row is not None:
                                e_dur = row[s].duration_ticks
                                if tm.ends[p] + e_dur - tm.starts[q] > rhs:
                                    return Err(
                                        Violations.one(
                                            "EdgePrecedence",
                                            f"edge:{ed.id} s{s} transfer exceeds slack",
                                        )
                                    )
                                for rid, amt in row[s].resource_demands:
                                    lim = params.resource_limits.get(rid)
                                    if lim is not None and amt > lim:
                                        return Err(
                                            Violations.one(
                                                "EdgeCapacity",
                                                f"edge:{ed.id} r{rid} {amt} > {lim}",
                                            )
                                        )
                return Ok(None)

            case Capacity(resource=rid, shape=s, limit=lim, demands=dems, enforce_zero_duration=ez):
                tm = solution.sequence.timings[s]
                period = tm.period
                static_load = 0
                spans: list[DemandSpan] = []
                any_wrap = False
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
                    if d.span.begin is not None:
                        a = tm.starts[d.span.begin]
                    elif d.span.begins:
                        a = min(tm.starts[k] for k in d.span.begins)
                    else:
                        a = 0
                    cons = d.span.wrap_consumers(d.owner)
                    if d.span.wrap and cons:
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
                dyn = peak_load(spans, period=period if (any_wrap and period > 0) else None)
                if static_load + dyn > lim:
                    return Err(
                        Violations.one("Capacity", f"r{rid} s{s} peak {static_load + dyn} > {lim}")
                    )
                return Ok(None)

    return collect((check_constraint(c) for c in program.constraints), Violations()).map(
        lambda _: None
    )
