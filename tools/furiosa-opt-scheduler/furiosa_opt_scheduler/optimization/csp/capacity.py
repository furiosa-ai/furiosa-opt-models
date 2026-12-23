"""CP-SAT capacity constraint builders over factored `Guard`s, shared 1D rank, and exact wrap."""

from __future__ import annotations

import math

from ortools.sat.python import cp_model, cp_model_helper

from .modulo import (
    ModelVars,
    RankItem,
    SpanKey,
    bool_conjunction,
    enforce_if,
    guard_literal,
    item_before_lit,
    item_same_hoist_lit,
    span_vars,
)
from .protocol import CapacityLike, DemandLike, SpanLike
from .wrap import WrapSpec, add_exact_wrap

__all__ = ["add_capacity", "add_unmatched_edge_caps"]

ExclEntry = tuple[RankItem, cp_model.IntVar | None, cp_model.IntVar, cp_model.IntVar]


def add_rank_queue_order(
    model: cp_model.CpModel, entries: list[ExclEntry], tag_prefix: str, mv: ModelVars
) -> None:
    """Projects exclusive-engine service order from the shared 1D rank over ops and edges."""
    for i, (ia, la, sa, ea) in enumerate(entries):
        seg_a = mv.edge_seg_of.get(ia[1]) if ia[0] else mv.seg_of.get(ia[1])
        if seg_a is None:
            continue
        for ib, lb, sb, eb in entries[i + 1 :]:
            if ia == ib:
                continue
            seg_b = mv.edge_seg_of.get(ib[1]) if ib[0] else mv.seg_of.get(ib[1])
            if seg_b != seg_a:
                continue
            ab = item_before_lit(model, ia, ib, mv)
            same_h = item_same_hoist_lit(model, ia, ib, mv)
            base: list[cp_model_helper.Literal] = [x for x in (la, lb, same_h) if x is not None]
            fwd_lits = [*base, ab]
            rev_lits = [*base, ab.negated()]
            pair_tag = f"{tag_prefix}_{'e' if ia[0] else 'o'}{ia[1]}_{'e' if ib[0] else 'o'}{ib[1]}"
            fwd = (
                fwd_lits[0]
                if len(fwd_lits) == 1
                else bool_conjunction(model, fwd_lits, f"qfw_{pair_tag}")
            )
            rev = (
                rev_lits[0]
                if len(rev_lits) == 1
                else bool_conjunction(model, rev_lits, f"qrv_{pair_tag}")
            )
            enforce_if(model.add(ea <= sb), fwd)
            enforce_if(model.add(eb <= sa), rev)


def add_capacity(model: cp_model.CpModel, rule: CapacityLike, idx: int, mv: ModelVars) -> None:
    """Translates one `Capacity` rule into static sum, rank-coupled `NoOverlap`, or `Cumulative`."""
    extra = mv.edge_caps.pop((rule.resource, rule.shape), ())
    if not extra and all(d.span.is_static for d in rule.demands):
        total: cp_model.LinearExprT = 0
        for d in rule.demands:
            if d.amount <= 0:
                continue
            lit = guard_literal(model, d.owner, d.guard, mv) if d.owner is not None else None
            total += d.amount if lit is None else d.amount * lit
        model.add(total <= rule.limit)
        return

    def can_no_overlap() -> bool:
        if rule.limit != 1 or rule.enforce_zero_duration or any(a != 1 for _, a in extra):
            return False
        return all(not d.span.is_static and not d.span.wrap and d.amount == 1 for d in rule.demands)

    if can_no_overlap():
        ivs: list[cp_model.IntervalVar] = [iv for iv, _ in extra]
        by_owner_span: dict[tuple[int | None, SpanLike], list[DemandLike]] = {}
        for d in rule.demands:
            if d.amount > 0:
                by_owner_span.setdefault((d.owner, d.span), []).append(d)
        op_acts: list[tuple[int, cp_model.IntVar | None]] = []
        for gi, ((owner, sp), group) in enumerate(by_owner_span.items()):
            skey = SpanKey(sp.begin, sp.ends, rule.shape, sp.begins)
            lits = [
                guard_literal(model, owner, d.guard, mv)
                for d in group
                if owner is not None and not d.guard.unconditional
            ]
            if any(d.guard.unconditional for d in group) or not lits:
                sv = span_vars(model, skey, mv)
                ivs.append(
                    sv.interval
                    if sv.interval is not None
                    else model.new_interval_var(sv.start, sv.duration, sv.end, f"no_{idx}_{gi}")
                )
                if owner is not None and sp.begin == owner and sp.ends == (owner,):
                    op_acts.append((owner, None))
            else:
                act_lits = [lt for lt in lits if lt is not None]
                if len(act_lits) == 1:
                    lit = act_lits[0]
                else:
                    lit = model.new_bool_var(f"nol_{idx}_{gi}")
                    model.add_max_equality(lit, act_lits)
                sv = span_vars(model, skey, mv, active=lit)
                ivs.append(
                    model.new_optional_interval_var(
                        sv.start, sv.duration, sv.end, lit, f"ono_{idx}_{gi}"
                    )
                )
                if owner is not None and sp.begin == owner and sp.ends == (owner,):
                    op_acts.append((owner, lit))
        if len(ivs) >= 2:
            model.add_no_overlap(ivs)

        s = rule.shape
        edge_items = mv.edge_excl.pop((rule.resource, s), ())
        excl_entries: list[ExclEntry] = [
            ((False, oa), la, mv.starts[(oa, s)], mv.ends[(oa, s)]) for oa, la in op_acts
        ]
        excl_entries.extend(
            ((True, eid), e_act, e_st, e_en) for eid, e_act, e_st, e_en in edge_items
        )
        if len(excl_entries) >= 2:
            add_rank_queue_order(model, excl_entries, f"c{idx}", mv)
        return

    pos_amts = [d.amount for d in rule.demands if d.amount > 0] + [a for _, a in extra if a > 0]
    if not pos_amts:
        return
    g = math.gcd(rule.limit, *pos_amts) or 1
    scaled_lim = rule.limit // g
    per_s = mv.periods[rule.shape]
    ivs_c: list[cp_model.IntervalVar] = [iv for iv, a in extra if a > 0]
    dems_c: list[int | cp_model.IntVar] = [a // g for _, a in extra if a > 0]
    static_exprs: list[int | cp_model.IntVar] = []
    max_sum = sum(a // g for _, a in extra if a > 0)

    by_span: dict[tuple[int | None, SpanLike], list[tuple[cp_model.IntVar | None, int]]] = {}
    for di, d in enumerate(rule.demands):
        if d.amount <= 0:
            continue
        amt = d.amount // g
        lit = guard_literal(model, d.owner, d.guard, mv) if d.owner is not None else None
        if (rule.enforce_zero_duration or scaled_lim == 0) and amt > scaled_lim:
            if lit is None:
                model.add_bool_or([])
            else:
                model.add(lit == 0)
            continue
        if d.span.is_static:
            max_sum += amt
            if lit is None:
                static_exprs.append(amt)
            else:
                sv = model.new_int_var(0, amt, f"cst_{idx}_{di}")
                model.add(sv == amt * lit)
                static_exprs.append(sv)
            continue
        by_span.setdefault((d.owner, d.span), []).append((lit, amt))

    for gi, ((owner, sp), items) in enumerate(by_span.items()):
        p_sm = mv.shift_max.get(owner, 0) if owner is not None else 0
        w_cons = sp.wrap_consumers(owner)
        if sp.wrap and w_cons and (p_sm + sp.distance > 0):
            for wi, (lit, amt) in enumerate(items):
                max_sum += amt * (p_sm + sp.distance + 1)
                full_d, w_ivs, rem_d = add_exact_wrap(
                    model, WrapSpec(owner, sp, rule.shape, amt, lit), mv, f"{idx}_{gi}_{wi}"
                )
                if not (isinstance(full_d, int) and full_d == 0):
                    static_exprs.append(full_d)
                for wiv in w_ivs:
                    ivs_c.append(wiv)
                    dems_c.append(rem_d)
            continue
        skey = SpanKey(sp.begin, sp.ends, rule.shape, sp.begins)
        if len(items) == 1:
            lit, amt = items[0]
            max_sum += amt
            if lit is None:
                spv = span_vars(model, skey, mv)
                ivs_c.append(
                    spv.interval
                    if spv.interval is not None
                    else model.new_interval_var(spv.start, spv.duration, spv.end, f"ci_{idx}_{gi}")
                )
            else:
                spv = span_vars(model, skey, mv, active=lit)
                ivs_c.append(
                    model.new_optional_interval_var(
                        spv.start, spv.duration, spv.end, lit, f"coi_{idx}_{gi}"
                    )
                )
            dems_c.append(amt)
        else:
            uncond = sum(a for lt, a in items if lt is None)
            guarded = [(lt, a) for lt, a in items if lt is not None]
            hi = uncond + sum(a for _, a in guarded)
            cap_hi = min(hi, scaled_lim) if rule.enforce_zero_duration else hi
            max_sum += cap_hi
            dv = model.new_int_var(uncond, cap_hi, f"cd_{idx}_{gi}")
            model.add(dv == uncond + sum(a * lt for lt, a in guarded))
            spv = span_vars(model, skey, mv)
            ivs_c.append(
                spv.interval
                if spv.interval is not None
                else model.new_interval_var(spv.start, spv.duration, spv.end, f"ci_{idx}_{gi}")
            )
            dems_c.append(dv)

    if max_sum <= scaled_lim:
        return
    if static_exprs:
        st_iv = model.new_interval_var(0, per_s, per_s, f"csiv_{idx}")
        if all(isinstance(e, int) for e in static_exprs):
            st_sum = sum(e for e in static_exprs if isinstance(e, int))
            if st_sum > scaled_lim:
                model.add_bool_or([])
                return
            if st_sum > 0:
                ivs_c.append(st_iv)
                dems_c.append(st_sum)
        else:
            st_var = model.new_int_var(0, scaled_lim, f"css_{idx}")
            model.add(st_var == sum(static_exprs))
            ivs_c.append(st_iv)
            dems_c.append(st_var)
    if ivs_c:
        model.add_cumulative(ivs_c, dems_c, scaled_lim)


def add_unmatched_edge_caps(model: cp_model.CpModel, mv: ModelVars) -> None:
    """Enforces `NoOverlap`/`Cumulative` and shared 1D rank for edge-only resource pools."""
    for (rid, shape), entries in mv.edge_caps.items():
        if not entries:
            continue
        limit = mv.resource_limits.get(rid, 1)
        if limit == 1 and len(entries) >= 2 and all(amt == 1 for _, amt in entries):
            model.add_no_overlap([iv for iv, _ in entries])
            e_items = mv.edge_excl.pop((rid, shape), ())
            if len(e_items) >= 2:
                excl: list[ExclEntry] = [
                    ((True, eid), e_act, e_st, e_en) for eid, e_act, e_st, e_en in e_items
                ]
                add_rank_queue_order(model, excl, f"u{rid}_{shape}", mv)
        elif sum(amt for _, amt in entries) > limit:
            g = math.gcd(limit, *(amt for _, amt in entries)) or 1
            model.add_cumulative(
                [iv for iv, _ in entries], [amt // g for _, amt in entries], limit // g
            )
