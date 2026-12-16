"""Conditional CP-SAT boundary-transfer intervals (`OptionalIntervalVar` + `OnlyEnforceIf`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .modulo import ModelVars, ShiftBounds, ShiftScope, enforce_if

if TYPE_CHECKING:
    from . import CspSpec

__all__ = [
    "CspEdgeDemand",
    "CspEdgeTransfer",
    "add_edge_transfers",
    "add_unmatched_edge_caps",
    "edge_horizon_bonus",
]


@dataclass(frozen=True, slots=True)
class CspEdgeDemand:
    """One resource capacity demand carried by an active `CspEdgeTransfer`."""

    capacity: str
    shape: int
    limit: int
    amount: int


@dataclass(frozen=True, slots=True)
class CspEdgeTransfer:
    """Conditional edge transfer active iff `choice[producer] == pu && choice[consumer] == cv`."""

    name: str
    producer: int
    consumer: int
    producer_choice: int
    consumer_choice: int
    durations: tuple[int, ...]
    demands: tuple[CspEdgeDemand, ...] = ()
    distance: int = 0
    shift_scope: ShiftScope = ShiftScope.BOTH


SingleKey = tuple[int, int, int, tuple[int, ...], tuple[CspEdgeDemand, ...], int, ShiftScope]


def edge_horizon_bonus(spec: CspSpec) -> list[int]:
    """Returns per-shape horizon headroom summing max boundary transfer duration per edge."""
    if not spec.edge_transfers:
        return [0] * spec.num_shapes
    by_edge: dict[tuple[int, int, int], int] = {}
    for et in spec.edge_transfers:
        for s in range(spec.num_shapes):
            dur = et.durations[s] if s < len(et.durations) else 0
            key = (et.producer, et.consumer, s)
            if dur > by_edge.get(key, 0):
                by_edge[key] = dur
    bonus = [0] * spec.num_shapes
    for (_, _, s), dur in by_edge.items():
        bonus[s] += dur
    return bonus


def add_edge_transfers(
    model: cp_model.CpModel, spec: CspSpec, mv: ModelVars, shift_bounds: ShiftBounds
) -> None:
    """Builds conditional `OptionalIntervalVar`s and precedence/demand hooks for edge transfers."""
    if not spec.edge_transfers:
        return

    def bool_and(a: cp_model.IntVar, b: cp_model.IntVar, tag: str) -> cp_model.IntVar:
        lit = model.new_bool_var(tag)
        model.add_implication(lit, a)
        model.add_implication(lit, b)
        model.add_bool_or([a.negated(), b.negated(), lit])
        return lit

    def wire(et: CspEdgeTransfer, act: cp_model.IntVar, tag: str) -> None:
        smax, zero_sh = shift_bounds.max_shift, shift_bounds.zero_shift
        for s in range(spec.num_shapes):
            dur_s = et.durations[s] if s < len(et.durations) else 0
            hor, per_s = mv.horizons[s], mv.periods[s]
            st = model.new_int_var(0, hor, f"ets_{tag}_{s}")
            en = model.new_int_var(0, hor, f"ete_{tag}_{s}")
            iv = model.new_optional_interval_var(st, dur_s, en, act, f"etiv_{tag}_{s}")
            enforce_if(model.add(mv.ends[(et.producer, s)] <= st), act)
            enforce_if(model.add(en <= per_s), act)
            match et.shift_scope:
                case ShiftScope.NONE:
                    p_zero, c_zero = True, True
                case ShiftScope.PRODUCER:
                    p_zero, c_zero = et.producer in zero_sh, True
                case ShiftScope.CONSUMER:
                    p_zero, c_zero = True, et.consumer in zero_sh
                case ShiftScope.BOTH:
                    p_zero, c_zero = et.producer in zero_sh, et.consumer in zero_sh
            c_st = mv.starts[(et.consumer, s)]
            if smax == 0 or (p_zero and c_zero):
                enforce_if(model.add(en - c_st <= et.distance * per_s), act)
            else:
                ds = model.new_int_var(-smax, smax, f"etds_{tag}_{s}")
                model.add(
                    ds
                    == (
                        mv.shifts[et.producer]
                        if c_zero
                        else -mv.shifts[et.consumer]
                        if p_zero
                        else mv.shifts[et.producer] - mv.shifts[et.consumer]
                    )
                )
                for k in range(-smax, smax + 1):
                    flag = model.new_bool_var(f"etf_{tag}_{s}_{k}")
                    enforce_if(model.add(ds == k), flag)
                    enforce_if(model.add(ds != k), flag.negated())
                    both = bool_and(act, flag, f"etb_{tag}_{s}_{k}")
                    enforce_if(model.add(en - c_st <= (k + et.distance) * per_s), both)
            for d in et.demands:
                if d.shape != s or d.amount <= 0:
                    continue
                if d.amount > d.limit:
                    model.add(act == 0)
                else:
                    mv.edge_caps.setdefault(d.capacity, []).append((iv, d.amount))
                    mv.edge_cap_limits[d.capacity] = d.limit

    by_pair: dict[tuple[int, int, int, int], list[CspEdgeTransfer]] = {}
    for et in spec.edge_transfers:
        key = (et.producer, et.consumer, et.producer_choice, et.consumer_choice)
        by_pair.setdefault(key, []).append(et)

    singles: dict[SingleKey, tuple[CspEdgeTransfer, list[int]]] = {}
    multi: list[tuple[tuple[int, int, int, int], list[CspEdgeTransfer]]] = []
    for pair, alts in by_pair.items():
        if len(alts) == 1:
            et = alts[0]
            skey: SingleKey = (
                et.producer, et.consumer, et.producer_choice,
                et.durations, et.demands, et.distance, et.shift_scope,
            )  # fmt: skip
            if skey not in singles:
                singles[skey] = (et, [])
            singles[skey][1].append(et.consumer_choice)
        else:
            multi.append((pair, alts))

    counter = 0
    for et, cvs in singles.values():
        u, v, pu = et.producer, et.consumer, et.producer_choice
        n_v = len(spec.choice_shift_max[v])
        uniq = tuple(dict.fromkeys(cvs))
        if len(uniq) == n_v:
            act = mv.choice_lits[(u, pu)]
        else:
            if len(uniq) == 1:
                v_lit = mv.choice_lits[(v, uniq[0])]
            else:
                v_lit = model.new_bool_var(f"etv_{counter}")
                model.add(v_lit == sum(mv.choice_lits[(v, c)] for c in uniq))
            act = bool_and(mv.choice_lits[(u, pu)], v_lit, f"eta_{counter}")
        wire(et, act, f"s{counter}")
        counter += 1

    for (u, v, pu, cv), alts in multi:
        pair_act = bool_and(mv.choice_lits[(u, pu)], mv.choice_lits[(v, cv)], f"etp_{counter}")
        plan_lits = [model.new_bool_var(f"etm_{counter}_{k}") for k in range(len(alts))]
        model.add(sum(plan_lits) == pair_act)
        for k, (et, lit) in enumerate(zip(alts, plan_lits, strict=True)):
            wire(et, lit, f"m{counter}_{k}")
        counter += 1


def add_unmatched_edge_caps(model: cp_model.CpModel, mv: ModelVars) -> None:
    """Enforces `NoOverlap`/`Cumulative` for edge-transfer resources with no base op demands."""
    for cap_name, entries in mv.edge_caps.items():
        if not entries:
            continue
        limit = mv.edge_cap_limits[cap_name]
        if limit == 1 and len(entries) >= 2 and all(amt == 1 for _, amt in entries):
            model.add_no_overlap([iv for iv, _ in entries])
        elif sum(amt for _, amt in entries) > limit:
            g = math.gcd(limit, *(amt for _, amt in entries)) or 1
            model.add_cumulative(
                [iv for iv, _ in entries], [amt // g for _, amt in entries], limit // g
            )
