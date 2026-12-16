"""CP-SAT capacity constraint builders supporting static sums, `NoOverlap`, and `Cumulative`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .modulo import ModelVars, SpanKey, WrapKey, choice_demand, demand_table, span_vars
from .wrap import WrapSpec, add_exact_wrap

if TYPE_CHECKING:
    from . import CspCapacity, CspSpec

__all__ = ["CapacityRow", "DemandGroupKey", "add_capacity"]


@dataclass(frozen=True, slots=True)
class DemandGroupKey:
    """Key grouping capacity demands sharing `(begin, ends, owner, begins)`."""

    begin: int | None
    ends: tuple[int, ...]
    owner: int | None
    begins: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class CapacityRow:
    """One grouped interval span key and its constant or per-choice demand table."""

    key: DemandGroupKey
    demand: tuple[int, ...] | int


def add_capacity(
    model: cp_model.CpModel, spec: CspSpec, rule: CspCapacity, idx: int, mv: ModelVars
) -> None:
    """Translates a capacity constraint into static sum, `NoOverlap`, or exact-GCD `Cumulative`."""
    extra = mv.edge_caps.pop(rule.name, ())
    if not extra and all(d.is_static for d in rule.demands):
        total: cp_model.LinearExprT = 0
        for d in rule.demands:
            if d.choice is None:
                total += d.amount
            else:
                assert d.owner is not None
                total += d.amount * mv.choice_lits[(d.owner, d.choice)]
        model.add(total <= rule.limit)
        return

    def forbid_over_limit(owner: int | None, demand: tuple[int, ...] | int, cap: int) -> None:
        if isinstance(demand, int):
            if demand > cap:
                model.add_bool_or([])
        elif owner is not None:
            for cid, amt in enumerate(demand):
                if amt > cap:
                    model.add(mv.choice_lits[(owner, cid)] == 0)

    def can_use_no_overlap() -> bool:
        if rule.limit != 1 or rule.enforce_zero_duration or any(a != 1 for _, a in extra):
            return False
        totals: dict[tuple[DemandGroupKey, int | None], int] = {}
        for d in rule.demands:
            if d.amount <= 0:
                continue
            if d.is_static or d.wrap or d.amount > 1:
                return False
            key = DemandGroupKey(d.begin, d.ends, d.owner, d.begins)
            totals[(key, d.choice)] = totals.get((key, d.choice), 0) + d.amount
            if totals[(key, d.choice)] > 1:
                return False
            if d.choice is not None and totals.get((key, None), 0) > 0:
                return False
            if d.choice is None and any(k == key and c is not None for k, c in totals):
                return False
        return True

    def opt_interval(
        skey: SpanKey, owner: int, cids: tuple[int, ...], tag: str
    ) -> cp_model.IntervalVar:
        if len(cids) == 1:
            lit = mv.choice_lits[(owner, cids[0])]
        else:
            lit = model.new_bool_var(f"gl_{tag}")
            model.add(lit == sum(mv.choice_lits[(owner, c)] for c in cids))
        sv = span_vars(model, skey, mv, active=lit)
        return model.new_optional_interval_var(sv.start, sv.duration, sv.end, lit, f"oi_{tag}")

    def add_cumulative() -> None:
        g = math.gcd(
            rule.limit, *(d.amount for d in rule.demands if d.amount > 0),
            *(a for _, a in extra if a > 0),
        ) or 1  # fmt: skip
        by_span: dict[DemandGroupKey, list[tuple[int | None, int]]] = {}
        by_wrap: dict[WrapKey, list[tuple[int | None, int]]] = {}
        static_rows: list[tuple[int | None, int | None, int]] = []
        for d in rule.demands:
            if d.amount <= 0:
                continue
            amt, owner = d.amount // g, d.owner
            d_sm = (
                spec.choice_shift_max[owner][d.choice] if owner is not None and d.choice is not None
                else max(spec.choice_shift_max[owner], default=0) if owner is not None else 0
            )  # fmt: skip
            w_cons = d.wrap_consumers
            if d.is_static:
                static_rows.append((owner, d.choice, amt))
            elif d.wrap and w_cons and (d_sm + d.distance > 0):
                wkey = WrapKey(d.begin, d.ends, owner, w_cons, d.distance, rule.shape, d.begins)
                by_wrap.setdefault(wkey, []).append((d.choice, amt))
            else:
                key = DemandGroupKey(d.begin, d.ends, owner, d.begins)
                by_span.setdefault(key, []).append((d.choice, amt))
        wrap_by_span = {
            DemandGroupKey(wk.begin, wk.ends, wk.owner, wk.begins): wk
            for wk in by_wrap if wk.distance == 0
        }  # fmt: skip
        for key in list(by_span):
            if (wk := wrap_by_span.get(key)) is not None:
                by_wrap[wk].extend(by_span.pop(key))

        scaled_lim, max_sum = rule.limit // g, sum(a // g for _, a in extra if a > 0)
        static_exprs: list[int | cp_model.IntVar] = []
        for owner, cid, amt in static_rows:
            max_sum += amt
            if cid is None or owner is None:
                static_exprs.append(amt)
            else:
                sv = model.new_int_var(0, amt, f"st_{idx}_{len(static_exprs)}")
                model.add(sv == amt * mv.choice_lits[(owner, cid)])
                static_exprs.append(sv)

        rows: list[CapacityRow] = []
        for key, pairs in by_span.items():
            demand: tuple[int, ...] | int = (
                sum(map(itemgetter(1), pairs))
                if key.owner is None
                else demand_table(len(spec.choice_shift_max[key.owner]), pairs)
            )
            peak = demand if isinstance(demand, int) else max(demand, default=0)
            if peak > 0:
                if rule.enforce_zero_duration or scaled_lim == 0:
                    forbid_over_limit(key.owner, demand, scaled_lim)
                max_sum += peak
                rows.append(CapacityRow(key, demand))

        ordered_pairs = frozenset(
            (p.producer, p.consumer)
            for p in spec.precedences
            if p.shape == rule.shape and p.distance == 0 and str(p.shift_scope) == "both"
        )
        wrap_specs: list[WrapSpec] = []
        for wkey, pairs in by_wrap.items():
            owner = wkey.owner
            p_sm = max(spec.choice_shift_max[owner], default=0) if owner is not None else 0
            c_sms = tuple(
                0 if c in spec.inner_shift_ops else max(spec.choice_shift_max[c], default=0)
                for c in wkey.consumers
            )
            tbl = (
                (sum(map(itemgetter(1), pairs)),) if owner is None
                else demand_table(len(spec.choice_shift_max[owner]), pairs)
            )  # fmt: skip
            peak = max(tbl, default=0)
            if peak > 0:
                if rule.enforce_zero_duration or scaled_lim == 0:
                    forbid_over_limit(owner, tbl if owner is not None else peak, scaled_lim)
                max_sum += peak * (p_sm + wkey.distance + 1)
                ord_c = owner is not None and all(
                    c_sm == 0 or (owner, c) in ordered_pairs
                    for c, c_sm in zip(wkey.consumers, c_sms, strict=True)
                )
                wrap_specs.append(WrapSpec(wkey, tbl, p_sm, c_sms, ord_c))

        if (
            not rows and not wrap_specs and not static_exprs and not extra
        ) or max_sum <= scaled_lim:
            return
        ivs: list[cp_model.IntervalVar] = [iv for iv, a in extra if a > 0]
        dems: list[int | cp_model.IntVar] = [a // g for _, a in extra if a > 0]
        for r_idx, row in enumerate(rows):
            rk, dem = row.key, row.demand
            skey = SpanKey(rk.begin, rk.ends, rule.shape, rk.begins)
            act_c = (
                tuple(c for c, a in enumerate(dem) if a > 0)
                if rk.owner is not None and isinstance(dem, tuple)
                else ()
            )
            if rk.owner is not None and isinstance(dem, tuple) and 0 < len(act_c) < len(dem):
                ivs.append(opt_interval(skey, rk.owner, act_c, f"{idx}_{r_idx}"))
                act_vals = {dem[c] for c in act_c}
                dems.append(
                    next(iter(act_vals)) if len(act_vals) == 1
                    else choice_demand(model, rk.owner, dem, mv, f"{idx}_{r_idx}")
                )  # fmt: skip
            else:
                sv = span_vars(model, skey, mv)
                ivs.append(
                    sv.interval
                    or model.new_interval_var(sv.start, sv.duration, sv.end, f"ci_{idx}_{r_idx}")
                )
                dems.append(
                    dem if isinstance(dem, int)
                    else choice_demand(model, rk.owner or 0, dem, mv, f"{idx}_{r_idx}")
                )  # fmt: skip
        full_dems: list[int | cp_model.IntVar] = [*static_exprs]
        for wi, ws in enumerate(wrap_specs):
            full_d, rem_ivs, rem_d = add_exact_wrap(model, ws, mv, f"{idx}_w{wi}")
            full_dems.append(full_d)
            for riv in rem_ivs:
                ivs.append(riv)
                dems.append(rem_d)
        if full_dems:
            eff_cap = model.new_int_var(0, scaled_lim, f"ec_{idx}")
            model.add(eff_cap + sum(full_dems) == scaled_lim)
            if ivs:
                model.add_cumulative(ivs, dems, eff_cap)
        elif ivs:
            model.add_cumulative(ivs, dems, scaled_lim)

    if not can_use_no_overlap():
        add_cumulative()
        return

    grouped: dict[DemandGroupKey, list[int | None]] = {}
    for d in rule.demands:
        if d.amount > 0:
            k = DemandGroupKey(d.begin, d.ends, d.owner, d.begins)
            grouped.setdefault(k, []).append(d.choice)
    cap_ivs: list[cp_model.IntervalVar] = []
    for g_idx, (key, choices) in enumerate(grouped.items()):
        skey = SpanKey(key.begin, key.ends, rule.shape, key.begins)
        all_ch = key.owner is None or len(choices) == len(spec.choice_shift_max[key.owner])
        tag = f"{idx}_{g_idx}"
        if None in choices or all_ch:
            sv = span_vars(model, skey, mv)
            iv = sv.interval or model.new_interval_var(sv.start, sv.duration, sv.end, f"ci_{tag}")
        else:
            assert key.owner is not None
            cids = tuple(c for c in choices if c is not None)
            iv = opt_interval(skey, key.owner, cids, tag)
        cap_ivs.append(iv)
    cap_ivs.extend(iv for iv, _ in extra)
    if cap_ivs:
        model.add_no_overlap(cap_ivs)
