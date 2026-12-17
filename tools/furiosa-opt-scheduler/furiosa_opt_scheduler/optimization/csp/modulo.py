"""CP-SAT factored variable store, guard literals, and shared span cache."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ortools.sat.python import cp_model, cp_model_helper

from .schema import Guard, Span

__all__ = [
    "Enforceable",
    "ModelVars",
    "SpanKey",
    "SpanVars",
    "bool_and",
    "bool_conjunction",
    "configure_solver",
    "enforce_if",
    "guard_literal",
    "span_start",
    "span_vars",
]


class Enforceable(Protocol):
    """Typed single-literal reification interface for CP-SAT `Constraint`."""

    def only_enforce_if(self, literal: cp_model_helper.Literal) -> cp_model.Constraint: ...


def enforce_if(constraint: Enforceable, literal: cp_model_helper.Literal) -> None:
    """Attaches a single enforcement literal to `constraint` with strict static typing."""
    constraint.only_enforce_if(literal)


def configure_solver(num_ops: int, seconds: float) -> cp_model.CpSolver:
    """Configures deterministic multi-worker CP-SAT parameters for `num_ops` and `seconds`."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.05, seconds)
    solver.parameters.random_seed = 0
    solver.parameters.num_workers = 1 if num_ops <= 6 else min(8, os.cpu_count() or 1)
    if num_ops > 6:
        solver.parameters.interleave_search = True
        solver.parameters.cp_model_probing_level = 0
    return solver


def bool_and(
    model: cp_model.CpModel,
    a: cp_model_helper.Literal,
    b: cp_model_helper.Literal,
    tag: str,
) -> cp_model.IntVar:
    """Returns a boolean variable `lit <=> (a AND b)`."""
    lit = model.new_bool_var(tag)
    model.add_implication(lit, a)
    model.add_implication(lit, b)
    model.add_bool_or([a.negated(), b.negated(), lit])
    return lit


def bool_conjunction(
    model: cp_model.CpModel, lits: Sequence[cp_model_helper.Literal], tag: str
) -> cp_model.IntVar:
    """Returns a boolean `IntVar` equal to `AND(lits)` for a non-empty sequence of literals."""
    if len(lits) == 1 and isinstance(lits[0], cp_model.IntVar):
        return lits[0]
    lit = model.new_bool_var(tag)
    for item in lits:
        model.add_implication(lit, item)
    model.add_bool_or([*(item.negated() for item in lits), lit])
    return lit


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


@dataclass(slots=True)
class ModelVars:
    """Factored CP-SAT variables keyed directly by fold/op/edge IDs (zero flat choice index)."""

    op_ids: tuple[int, ...]
    num_shapes: int
    fold_of: dict[int, int | None]
    shift_max: dict[int, int]
    inner_shift: frozenset[int]
    tile_vars: dict[int, cp_model.IntVar]
    tile_lits: dict[tuple[int, int], cp_model.IntVar]
    layout_vars: dict[int, cp_model.IntVar]
    layout_lits: dict[tuple[int, int], cp_model.IntVar]
    method_vars: dict[int, cp_model.IntVar]
    method_lits: dict[tuple[int, int], cp_model.IntVar]
    hoist_vars: dict[int, cp_model.IntVar]
    shifts: dict[int, cp_model.IntVar]
    starts: dict[tuple[int, int], cp_model.IntVar]
    durs: dict[tuple[int, int], cp_model.IntVar]
    ends: dict[tuple[int, int], cp_model.IntVar]
    ivs: dict[tuple[int, int], cp_model.IntervalVar]
    periods: list[cp_model.IntVar]
    horizons: tuple[int, ...]
    spans: dict[SpanKey, SpanVars] = field(default_factory=dict)
    guard_cache: dict[tuple[int, Guard], cp_model.IntVar] = field(default_factory=dict)
    edge_caps: dict[tuple[int, int], list[tuple[cp_model.IntervalVar, int]]] = field(
        default_factory=dict
    )
    edge_plan_lits: dict[int, list[tuple[tuple[int, int], int, cp_model.IntVar]]] = field(
        default_factory=dict
    )
    edge_starts: dict[tuple[int, int, int, int, int], cp_model.IntVar] = field(default_factory=dict)
    resource_limits: dict[int, int] = field(default_factory=dict)


def guard_literal(
    model: cp_model.CpModel, owner: int, guard: Guard, mv: ModelVars
) -> cp_model.IntVar | None:
    """Returns a cached CP-SAT literal for `guard` on `owner`, or `None` if always active."""
    if guard.unconditional:
        return None
    ckey = (owner, guard)
    if (hit := mv.guard_cache.get(ckey)) is not None:
        return hit
    lits: list[cp_model_helper.Literal] = []
    if guard.tile is not None:
        fid = mv.fold_of.get(owner)
        if fid is not None and (tl := mv.tile_lits.get((fid, guard.tile))) is not None:
            lits.append(tl)
    if guard.layout is not None and (ll := mv.layout_lits.get((owner, guard.layout))) is not None:
        lits.append(ll)
    if guard.method is not None and (ml := mv.method_lits.get((owner, guard.method))) is not None:
        lits.append(ml)
    if guard.hoist is not None:
        hv = mv.hoist_vars.get(owner)
        if hv is not None:
            lits.append(hv if guard.hoist else hv.negated())
    if not lits:
        return None
    res = bool_conjunction(model, lits, f"gd_{owner}_{len(mv.guard_cache)}")
    mv.guard_cache[ckey] = res
    return res


def span_start(
    model: cp_model.CpModel, span: Span, shape: int, mv: ModelVars, tag: str
) -> cp_model.IntVar:
    """Returns start variable for `span` (`min(begins)`, `begin`, or `0`)."""
    if span.begins:
        if len(span.begins) == 1:
            return mv.starts[(span.begins[0], shape)]
        sv = model.new_int_var(0, mv.horizons[shape], tag)
        model.add_min_equality(sv, [mv.starts[(k, shape)] for k in span.begins])
        return sv
    return mv.starts[(span.begin, shape)] if span.begin is not None else model.new_constant(0)


def span_vars(
    model: cp_model.CpModel, key: SpanKey, mv: ModelVars, active: cp_model.IntVar | None = None
) -> SpanVars:
    """Returns cached or newly created CP-SAT variables for `[begin, max(ends)]`."""
    if not key.begins and key.begin is not None and key.ends == (key.begin,):
        op_key = (key.begin, key.shape)
        return SpanVars(mv.starts[op_key], mv.durs[op_key], mv.ends[op_key], mv.ivs[op_key])
    if active is None and (cached := mv.spans.get(key)) is not None:
        return cached
    s_v = span_start(
        model, Span(key.begin, key.ends, key.begins), key.shape, mv, f"ss_{len(mv.spans)}"
    )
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
        d_v = model.new_int_var(0, mv.horizons[key.shape], f"sd_{len(mv.spans)}_{key.shape}")
        if active is None:
            model.add(d_v == e_v - s_v)
        else:
            enforce_if(model.add(d_v == e_v - s_v), active)
    created = SpanVars(s_v, d_v, e_v)
    if active is None:
        mv.spans[key] = created
    return created
