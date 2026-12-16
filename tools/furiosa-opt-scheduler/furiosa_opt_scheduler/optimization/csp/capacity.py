"""CP-SAT capacity constraint builders supporting static sums, `NoOverlap`, and `Cumulative`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .modulo import (
    ModelVars,
    SpanKey,
    SpanVars,
    WrapKey,
    choice_demand,
    demand_table,
    span_vars,
)
from .wrap import WrapSpec, add_exact_wrap

if TYPE_CHECKING:
    from . import CspCapacity, CspSpec

__all__ = ["CapacityRow", "DemandGroupKey", "add_capacity"]


@dataclass(frozen=True, slots=True)
class DemandGroupKey:
    """Key grouping capacity demands sharing `(begin, ends, owner)`."""

    begin: int | None
    ends: tuple[int, ...]
    owner: int | None


@dataclass(frozen=True, slots=True)
class CapacityRow:
    """One grouped interval span and its constant or per-choice demand table."""

    owner: int | None
    span: SpanVars
    demand: tuple[int, ...] | int


def add_capacity(
    model: cp_model.CpModel, spec: CspSpec, rule: CspCapacity, idx: int, mv: ModelVars
) -> None:
    """Translates one capacity constraint into static sum, `NoOverlap`, or scaled `Cumulative`."""
    if all(d.is_static for d in rule.demands):
        total: cp_model.LinearExprT = 0
        for d in rule.demands:
            if d.choice is None:
                total += d.amount
            else:
                assert d.owner is not None
                total += d.amount * mv.choice_lits[(d.owner, d.choice)]
        model.add(total <= rule.limit)
        return

    def add_cumulative() -> None:
        g = math.gcd(rule.limit, *(d.amount for d in rule.demands if d.amount > 0)) or 1
        if rule.limit // g > 65536:
            g = (rule.limit + 65535) // 65536
        by_span: dict[DemandGroupKey, list[tuple[int | None, int]]] = {}
        by_wrap: dict[WrapKey, list[tuple[int | None, int]]] = {}
        static_rows: list[tuple[int | None, int | None, int]] = []
        for d in rule.demands:
            if d.amount <= 0:
                continue
            amt = (d.amount + g - 1) // g
            owner = d.owner
            p_sm = max(spec.choice_shift_max[owner], default=0) if owner is not None else 0
            w_cons = d.wrap_consumers
            if d.is_static:
                static_rows.append((owner, d.choice, amt))
            elif d.wrap and w_cons and (p_sm + d.distance > 0):
                wkey = WrapKey(d.begin, d.ends, owner, w_cons, d.distance, rule.shape)
                by_wrap.setdefault(wkey, []).append((d.choice, amt))
            else:
                key = DemandGroupKey(d.begin, d.ends, owner)
                by_span.setdefault(key, []).append((d.choice, amt))
        wrap_by_span = {
            DemandGroupKey(wk.begin, wk.ends, wk.owner): wk for wk in by_wrap if wk.distance == 0
        }
        for key in list(by_span):
            if (wk := wrap_by_span.get(key)) is not None:
                by_wrap[wk].extend(by_span.pop(key))

        max_sum = 0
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
            sv = span_vars(model, SpanKey(key.begin, key.ends, rule.shape), mv)
            demand: tuple[int, ...] | int = (
                sum(map(itemgetter(1), pairs))
                if key.owner is None
                else demand_table(len(spec.choice_shift_max[key.owner]), pairs)
            )
            peak = demand if isinstance(demand, int) else max(demand, default=0)
            if peak > 0:
                max_sum += peak
                rows.append(CapacityRow(key.owner, sv, demand))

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
                (sum(map(itemgetter(1), pairs)),)
                if owner is None
                else demand_table(len(spec.choice_shift_max[owner]), pairs)
            )
            peak = max(tbl, default=0)
            if peak > 0:
                max_sum += peak * (p_sm + wkey.distance + 1)
                ord_c = owner is not None and all(
                    c_sm == 0 or (owner, c) in ordered_pairs
                    for c, c_sm in zip(wkey.consumers, c_sms, strict=True)
                )
                wrap_specs.append(WrapSpec(wkey, tbl, p_sm, c_sms, ord_c))

        scaled_lim = rule.limit // g
        if (not rows and not wrap_specs and not static_exprs) or max_sum <= scaled_lim:
            return
        ivs: list[cp_model.IntervalVar] = []
        dems: list[int | cp_model.IntVar] = []
        for r_idx, row in enumerate(rows):
            ivs.append(
                row.span.interval
                or model.new_interval_var(
                    row.span.start, row.span.duration, row.span.end, f"ci_{idx}_{r_idx}"
                )
            )
            dems.append(
                row.demand
                if isinstance(row.demand, int)
                else choice_demand(model, row.owner or 0, row.demand, mv, f"{idx}_{r_idx}")
            )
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

    if rule.limit > 1:
        add_cumulative()
        return

    grouped: dict[DemandGroupKey, list[int | None]] = {}
    for d in rule.demands:
        if d.amount > 0:
            grouped.setdefault(DemandGroupKey(d.begin, d.ends, d.owner), []).append(d.choice)
    cap_ivs: list[cp_model.IntervalVar] = []
    for g_idx, (key, choices) in enumerate(grouped.items()):
        sv = span_vars(model, SpanKey(key.begin, key.ends, rule.shape), mv)
        all_ch = key.owner is None or len(choices) == len(spec.choice_shift_max[key.owner])
        if None in choices or all_ch:
            iv = sv.interval or model.new_interval_var(
                sv.start, sv.duration, sv.end, f"ci_{idx}_{g_idx}"
            )
        elif len(choices) == 1 and choices[0] is not None:
            assert key.owner is not None
            iv = model.new_optional_interval_var(
                sv.start,
                sv.duration,
                sv.end,
                mv.choice_lits[(key.owner, choices[0])],
                f"oi_{idx}_{g_idx}",
            )
        else:
            assert key.owner is not None
            lit = model.new_bool_var(f"gl_{idx}_{g_idx}")
            model.add(
                lit == sum(mv.choice_lits[(key.owner, ch)] for ch in choices if ch is not None)
            )
            iv = model.new_optional_interval_var(
                sv.start, sv.duration, sv.end, lit, f"oi_{idx}_{g_idx}"
            )
        cap_ivs.append(iv)
    if cap_ivs:
        model.add_no_overlap(cap_ivs)
