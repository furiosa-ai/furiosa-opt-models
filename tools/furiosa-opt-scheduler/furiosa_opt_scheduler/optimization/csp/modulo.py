"""CP-SAT span cache, choice-demand linearization, and modulo lifetime wrap builders."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ortools.sat.python import cp_model

__all__ = [
    "ModelVars",
    "ObjectiveMetric",
    "SpanKey",
    "SpanVars",
    "WrapKey",
    "WrapSpec",
    "add_eq_if",
    "add_exact_wrap",
    "choice_demand",
    "configure_solver",
    "demand_table",
    "span_vars",
]


class ObjectiveMetric(StrEnum):
    """Scheduling objective optimized directly inside CP-SAT."""

    STEADY_STATE_PERIOD = "steady_state_period"
    FINITE_EXECUTION_LATENCY = "finite_execution_latency"


def configure_solver(num_ops: int, seconds: float) -> cp_model.CpSolver:
    """Configures CP-SAT worker count, probing level, and wall-clock time budget."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 1 if num_ops <= 6 else min(8, os.cpu_count() or 1)
    if num_ops > 6:
        solver.parameters.cp_model_probing_level = 0
    return solver


@dataclass(frozen=True, slots=True)
class SpanKey:
    """Cache key for a shared interval span `[begin, max(ends)]` on one shape."""

    begin: int | None
    ends: tuple[int, ...]
    shape: int


@dataclass(frozen=True, slots=True)
class SpanVars:
    """CP-SAT start, duration, end, and optional base interval variables for one span."""

    start: cp_model.IntVar
    duration: cp_model.IntVar
    end: cp_model.IntVar
    interval: cp_model.IntervalVar | None = None


@dataclass(frozen=True, slots=True)
class WrapKey:
    """Key identifying one exact periodic modulo lifetime wrap."""

    begin: int | None
    ends: tuple[int, ...]
    owner: int | None
    consumers: tuple[int, ...]
    distance: int
    shape: int


@dataclass(frozen=True, slots=True)
class WrapSpec:
    """Scaled per-choice demand table and shift limits for one exact periodic wrap."""

    key: WrapKey
    table: tuple[int, ...]
    producer_shift_max: int
    consumer_shift_max: tuple[int, ...]


@dataclass(slots=True)
class ModelVars:
    """Allocated CP-SAT decision variables and shared interval span cache."""

    choices: list[cp_model.IntVar]
    shifts: list[cp_model.IntVar]
    choice_lits: dict[tuple[int, int], cp_model.IntVar]
    starts: dict[tuple[int, int], cp_model.IntVar]
    durs: dict[tuple[int, int], cp_model.IntVar]
    ends: dict[tuple[int, int], cp_model.IntVar]
    ivs: dict[tuple[int, int], cp_model.IntervalVar]
    periods: list[cp_model.IntVar]
    horizons: list[int]
    spans: dict[SpanKey, SpanVars]


def span_vars(model: cp_model.CpModel, key: SpanKey, mv: ModelVars) -> SpanVars:
    """Returns cached or newly built CP-SAT span variables for `[begin, max(ends)]`."""
    if key.begin is not None and key.ends == (key.begin,):
        op_key = (key.begin, key.shape)
        return SpanVars(mv.starts[op_key], mv.durs[op_key], mv.ends[op_key], mv.ivs[op_key])
    cached = mv.spans.get(key)
    if cached is not None:
        return cached
    s_v = mv.starts[(key.begin, key.shape)] if key.begin is not None else model.new_constant(0)
    if not key.ends:
        e_v = mv.periods[key.shape]
    elif len(key.ends) == 1:
        e_v = mv.ends[(key.ends[0], key.shape)]
    else:
        e_v = model.new_int_var(0, mv.horizons[key.shape], f"se_{len(mv.spans)}_{key.shape}")
        model.add_max_equality(e_v, [mv.ends[(k, key.shape)] for k in key.ends])
    if key.begin is None:
        d_v = e_v
    else:
        d_v = model.new_int_var(0, mv.horizons[key.shape], f"sd_{len(mv.spans)}_{key.shape}")
        model.add(d_v == e_v - s_v)
    created = SpanVars(s_v, d_v, e_v)
    mv.spans[key] = created
    return created


def demand_table(num_choices: int, pairs: Sequence[tuple[int | None, int]]) -> tuple[int, ...]:
    """Aggregates `(choice_id | None, amount)` entries into one per-choice demand table."""
    table = [0] * num_choices
    for cid, amt in pairs:
        if cid is None:
            for idx in range(num_choices):
                table[idx] += amt
        else:
            table[cid] += amt
    return tuple(table)


def choice_demand(
    model: cp_model.CpModel, owner: int, table: Sequence[int], mv: ModelVars, tag: str
) -> int | cp_model.IntVar:
    """Linearizes a per-choice integer demand table for `owner`."""
    if not table:
        return 0
    lo, hi = min(table), max(table)
    if lo == hi:
        return lo
    dv = model.new_int_var(lo, hi, f"dm_{tag}")
    model.add(dv == sum(amt * mv.choice_lits[(owner, k)] for k, amt in enumerate(table) if amt))
    return dv


def add_eq_if(
    model: cp_model.CpModel,
    lhs: cp_model.IntVar,
    rhs: cp_model.LinearExpr | int,
    flag: cp_model.IntVar,
    big_m: int,
) -> None:
    """Enforces `lhs == rhs` when `flag == 1` using bounded big-M linear inequalities."""
    model.add(lhs - rhs <= big_m * (1 - flag))
    model.add(rhs - lhs <= big_m * (1 - flag))


def add_exact_wrap(
    model: cp_model.CpModel, wrap: WrapSpec, mv: ModelVars, tag: str
) -> tuple[int | cp_model.IntVar, tuple[cp_model.IntervalVar, ...], int | cp_model.IntVar]:
    """Encodes exact periodic `(q, r) = divmod(b - a, P)` wrap into full + 2 remainder spans."""
    if not wrap.table or max(wrap.table, default=0) <= 0:
        return (0, (), 0)
    key = wrap.key
    s = key.shape
    per_s, hor = mv.periods[s], mv.horizons[s]
    a_var = mv.starts[(key.begin, s)] if key.begin is not None else model.new_constant(0)
    max_m = max(0, wrap.producer_shift_max + key.distance)

    b_terms: list[cp_model.LinearExprT] = []
    if key.begin is not None and key.ends and key.ends[0] == key.begin and len(key.ends) > 1:
        b_terms.append(mv.ends[(key.begin, s)])
    else:
        b_terms.extend(mv.ends[(k, s)] for k in key.ends if k == key.owner)

    for ci, c in enumerate(key.consumers):
        c_sm = wrap.consumer_shift_max[ci]
        if key.owner is None or (wrap.producer_shift_max == 0 and c_sm == 0):
            b_terms.append(mv.ends[(c, s)] + key.distance * per_s)
        else:
            lo_d, hi_d = -c_sm + key.distance, wrap.producer_shift_max + key.distance
            dc = mv.shifts[key.owner] - (0 if c_sm == 0 else mv.shifts[c]) + key.distance
            dc_p = model.new_int_var(min(0, lo_d) * hor, max(0, hi_d) * hor, f"dp_{tag}_{ci}")
            vals = tuple(range(lo_d, hi_d + 1))
            flags = [model.new_bool_var(f"df_{tag}_{ci}_{k}") for k in vals]
            model.add_exactly_one(flags)
            model.add(dc == sum(k * fl for k, fl in zip(vals, flags, strict=True)))
            big_d = (max(abs(lo_d), abs(hi_d)) + 1) * hor
            for k, fl in zip(vals, flags, strict=True):
                add_eq_if(model, dc_p, k * per_s, fl, big_d)
            bc = model.new_int_var(min(0, lo_d) * hor, (max(0, hi_d) + 1) * hor, f"bc_{tag}_{ci}")
            model.add(bc == mv.ends[(c, s)] + dc_p)
            b_terms.append(bc)

    b_max = (max_m + 1) * hor
    b_var = model.new_int_var(0, b_max, f"wb_{tag}")
    model.add_max_equality(b_var, [0, *b_terms])
    len_var = model.new_int_var(0, b_max, f"wl_{tag}")
    model.add_max_equality(len_var, [0, b_var - a_var])

    q_var = model.new_int_var(0, max_m, f"wq_{tag}")
    r_var = model.new_int_var(0, hor, f"wr_{tag}")
    model.add(r_var <= per_s)
    q_lits = [model.new_bool_var(f"ql_{tag}_{k}") for k in range(max_m + 1)]
    model.add_exactly_one(q_lits)
    model.add(q_var == sum(k * lit for k, lit in enumerate(q_lits)))
    big_l = (max_m + 2) * hor
    for k, lit in enumerate(q_lits):
        add_eq_if(model, len_var, k * per_s + r_var, lit, big_l)

    e1 = model.new_int_var(0, hor, f"we1_{tag}")
    model.add_min_equality(e1, [a_var + r_var, per_s])
    d1 = model.new_int_var(0, hor, f"wd1_{tag}")
    model.add(d1 == e1 - a_var)
    iv1 = model.new_interval_var(a_var, d1, e1, f"wiv1_{tag}")

    e2 = model.new_int_var(0, hor, f"we2_{tag}")
    model.add_max_equality(e2, [0, a_var + r_var - per_s])
    iv2 = model.new_interval_var(0, e2, e2, f"wiv2_{tag}")

    if key.owner is None or min(wrap.table) == max(wrap.table):
        amt = wrap.table[0]
        full_dem = model.new_int_var(0, amt * max_m, f"wfd_{tag}")
        model.add(full_dem == amt * q_var)
        return (full_dem, (iv1, iv2), amt)
    rem_dem = choice_demand(model, key.owner, wrap.table, mv, f"wrd_{tag}")
    max_amt = max(wrap.table, default=0)
    full_dem = model.new_int_var(0, max_amt * max_m, f"wfd_{tag}")
    big_f = max_amt * (max_m + 1)
    for k, lit in enumerate(q_lits):
        add_eq_if(model, full_dem, k * rem_dem, lit, big_f)
    return (full_dem, (iv1, iv2), rem_dem)
