"""CP-SAT span cache, choice-demand linearization, and modulo lifetime wrap builders."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from ortools.sat.python import cp_model, cp_model_helper

__all__ = [
    "Enforceable", "ModelVars", "ObjectiveMetric", "ShiftBounds", "ShiftScope", "SpanKey",
    "SpanVars", "WrapKey", "add_eq_if", "choice_demand", "configure_solver", "demand_table",
    "enforce_if", "span_start", "span_vars",
]  # fmt: skip


class ShiftScope(StrEnum):
    """Which endpoints' modulo shifts participate in a precedence inequality."""

    BOTH = "both"
    PRODUCER = "producer"
    CONSUMER = "consumer"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class ShiftBounds:
    """Global shift ceiling and set of operations fixed to zero shift."""

    max_shift: int
    zero_shift: frozenset[int]


class Enforceable(Protocol):
    """Typed single-literal reification interface for CP-SAT `Constraint`."""

    def only_enforce_if(self, literal: cp_model_helper.Literal) -> cp_model.Constraint: ...


def enforce_if(constraint: Enforceable, literal: cp_model_helper.Literal) -> None:
    """Attaches a single enforcement literal to `constraint` with strict static typing."""
    constraint.only_enforce_if(literal)


class ObjectiveMetric(StrEnum):
    """Scheduling objective optimized directly inside CP-SAT."""

    STEADY_STATE_PERIOD = "steady_state_period"
    FINITE_EXECUTION_LATENCY = "finite_execution_latency"


def configure_solver(num_ops: int, seconds: float) -> cp_model.CpSolver:
    """Configures CP-SAT worker count, deterministic seed, probing level, and time budget."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.random_seed = 0
    solver.parameters.num_workers = 1 if num_ops <= 6 else min(8, os.cpu_count() or 1)
    if num_ops > 6:
        solver.parameters.interleave_search = True
        solver.parameters.cp_model_probing_level = 0
    return solver


@dataclass(frozen=True, slots=True)
class SpanKey:
    """Cache key for a shared interval span `[begin, max(ends)]` on one shape."""

    begin: int | None
    ends: tuple[int, ...]
    shape: int
    begins: tuple[int, ...] = ()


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
    begins: tuple[int, ...] = ()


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
    edge_caps: dict[str, list[tuple[cp_model.IntervalVar, int]]] = field(default_factory=dict)
    edge_cap_limits: dict[str, int] = field(default_factory=dict)


def span_start(
    model: cp_model.CpModel, key: SpanKey | WrapKey, mv: ModelVars, tag: str
) -> cp_model.IntVar:
    """Returns CP-SAT start variable for `key` (`min(starts[begins])`, `starts[begin]`, or `0`)."""
    if key.begins:
        if len(key.begins) == 1:
            return mv.starts[(key.begins[0], key.shape)]
        s_v = model.new_int_var(0, mv.horizons[key.shape], tag)
        model.add_min_equality(s_v, [mv.starts[(k, key.shape)] for k in key.begins])
        return s_v
    return mv.starts[(key.begin, key.shape)] if key.begin is not None else model.new_constant(0)


def span_vars(
    model: cp_model.CpModel, key: SpanKey, mv: ModelVars, active: cp_model.IntVar | None = None
) -> SpanVars:
    """Returns cached or newly built CP-SAT span variables for `[begin, max(ends)]`."""
    if not key.begins and key.begin is not None and key.ends == (key.begin,):
        op_key = (key.begin, key.shape)
        return SpanVars(mv.starts[op_key], mv.durs[op_key], mv.ends[op_key], mv.ivs[op_key])
    if active is None and (cached := mv.spans.get(key)) is not None:
        return cached
    s_v = span_start(model, key, mv, f"ss_{len(mv.spans)}_{key.shape}")
    if not key.ends:
        e_v = mv.periods[key.shape]
    elif len(key.ends) == 1:
        e_v = mv.ends[(key.ends[0], key.shape)]
    else:
        e_v = model.new_int_var(0, mv.horizons[key.shape], f"se_{len(mv.spans)}_{key.shape}")
        model.add_max_equality(e_v, [mv.ends[(k, key.shape)] for k in key.ends])
    if key.begin is None and not key.begins:
        d_v = e_v
    else:
        hor = mv.horizons[key.shape]
        d_v = model.new_int_var(0, hor, f"sd_{len(mv.spans)}_{key.shape}")
        if active is None:
            model.add(d_v == e_v - s_v)
        else:
            add_eq_if(model, d_v, e_v - s_v, active, 2 * hor)
    created = SpanVars(s_v, d_v, e_v)
    if active is None:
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
    model: cp_model.CpModel, lhs: cp_model.IntVar, rhs: cp_model.LinearExpr | int,
    flag: cp_model.IntVar, big_m: int,
) -> None:  # fmt: skip
    """Enforces `lhs == rhs` when `flag == 1` via native CP-SAT reification."""
    del big_m
    enforce_if(model.add(lhs == rhs), flag)
