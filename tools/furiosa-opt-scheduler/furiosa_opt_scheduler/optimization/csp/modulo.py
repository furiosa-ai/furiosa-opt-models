"""CP-SAT factored variable store, shared rank literals, fold bounds, and span cache."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ortools.sat.python import cp_model, cp_model_helper

from .protocol import GuardLike, SpanLike
from .schema import BlockPath

__all__ = [
    "Enforceable",
    "ModelVars",
    "RankItem",
    "SpanKey",
    "SpanVars",
    "before_lit",
    "bool_and",
    "bool_conjunction",
    "configure_solver",
    "enforce_if",
    "fold_bounds",
    "guard_literal",
    "item_before_lit",
    "item_same_hoist_lit",
    "same_hoist_lit",
    "span_start",
    "span_vars",
]

RankItem = tuple[bool, int]


class Enforceable(Protocol):
    """Typed single-literal reification interface for CP-SAT `Constraint`."""

    def only_enforce_if(self, literal: cp_model_helper.Literal) -> cp_model.Constraint: ...


def enforce_if(constraint: Enforceable, literal: cp_model_helper.Literal) -> None:
    """Attaches a single enforcement literal to `constraint` with strict static typing."""
    constraint.only_enforce_if(literal)


def configure_solver(num_ops: int, seconds: float) -> cp_model.CpSolver:
    """Configures deterministic multi-worker CP-SAT parameters for `num_ops` and `seconds`."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(1e-4, seconds)
    solver.parameters.random_seed = 0
    solver.parameters.num_workers = 1 if num_ops <= 6 else min(8, os.cpu_count() or 1)
    if num_ops > 6:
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
    """Factored CP-SAT variables keyed directly by fold/op/edge IDs with shared 1D rank vars."""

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
    guard_cache: dict[
        tuple[int, tuple[int | None, int | None, int | None, bool | None]], cp_model.IntVar
    ] = field(default_factory=dict)
    edge_caps: dict[tuple[int, int], list[tuple[cp_model.IntervalVar, int]]] = field(
        default_factory=dict
    )
    edge_plan_lits: dict[int, list[tuple[tuple[int, int], int, cp_model.IntVar]]] = field(
        default_factory=dict
    )
    edge_starts: dict[tuple[int, int, int, int, int], cp_model.IntVar] = field(default_factory=dict)
    edge_loads: dict[
        tuple[int, int], list[tuple[cp_model.IntVar, int | cp_model.IntVar, int]]
    ] = field(default_factory=dict)
    edge_excl: dict[
        tuple[int, int], list[tuple[int, cp_model.IntVar, cp_model.IntVar, cp_model.IntVar]]
    ] = field(default_factory=dict)
    resource_limits: dict[int, int] = field(default_factory=dict)
    hoistable: frozenset[int] = frozenset()
    segments: tuple[tuple[BlockPath, tuple[int, ...], int | None], ...] = ()
    seg_of: dict[int, int] = field(default_factory=dict)
    rank_vars: dict[int, cp_model.IntVar] = field(default_factory=dict)
    edge_seg_of: dict[int, int] = field(default_factory=dict)
    edge_rank_vars: dict[int, cp_model.IntVar] = field(default_factory=dict)
    edge_producer: dict[int, int | None] = field(default_factory=dict)
    seg_edges: dict[int, tuple[int, ...]] = field(default_factory=dict)
    before_lits: dict[tuple[RankItem, RankItem], cp_model.IntVar] = field(default_factory=dict)
    hoist_eq_lits: dict[tuple[int, int], cp_model.IntVar] = field(default_factory=dict)
    fold_members: dict[int, tuple[int, ...]] = field(default_factory=dict)
    fold_l: dict[tuple[int, int], cp_model.IntVar] = field(default_factory=dict)
    fold_h: dict[tuple[int, int], cp_model.IntVar] = field(default_factory=dict)
    active_edge_timings: dict[
        int,
        tuple[int | None, tuple[int, ...], tuple[tuple[cp_model.IntVar, cp_model.IntVar], ...]],
    ] = field(default_factory=dict)


def item_before_lit(
    model: cp_model.CpModel, a: RankItem, b: RankItem, mv: ModelVars
) -> cp_model_helper.Literal:
    """Returns a cached literal equivalent to `rank[a] < rank[b]` for same-segment ops/edges."""
    if a < b:
        key = (a, b)
        if (hit := mv.before_lits.get(key)) is not None:
            return hit
        ra = mv.edge_rank_vars[a[1]] if a[0] else mv.rank_vars[a[1]]
        rb = mv.edge_rank_vars[b[1]] if b[0] else mv.rank_vars[b[1]]
        tag = f"rk_{'e' if a[0] else 'o'}{a[1]}_{'e' if b[0] else 'o'}{b[1]}"
        lit = model.new_bool_var(tag)
        enforce_if(model.add(ra < rb), lit)
        enforce_if(model.add(rb < ra), lit.negated())
        mv.before_lits[key] = lit
        return lit
    return item_before_lit(model, b, a, mv).negated()


def before_lit(
    model: cp_model.CpModel, a: int, b: int, mv: ModelVars
) -> cp_model_helper.Literal:
    """Returns a cached literal equivalent to `rank[a] < rank[b]` for same-segment ops."""
    return item_before_lit(model, (False, a), (False, b), mv)


def same_hoist_lit(
    model: cp_model.CpModel, a: int, b: int, mv: ModelVars
) -> cp_model_helper.Literal | None:
    """Returns literal `hoist[a] == hoist[b]`, or `None` when both are non-hoistable."""
    ha_on, hb_on = a in mv.hoistable, b in mv.hoistable
    if not ha_on and not hb_on:
        return None
    if ha_on and not hb_on:
        return mv.hoist_vars[a].negated()
    if hb_on and not ha_on:
        return mv.hoist_vars[b].negated()
    lo, hi = (a, b) if a < b else (b, a)
    if (hit := mv.hoist_eq_lits.get((lo, hi))) is not None:
        return hit
    lit = model.new_bool_var(f"heq_{lo}_{hi}")
    enforce_if(model.add(mv.hoist_vars[lo] == mv.hoist_vars[hi]), lit)
    enforce_if(model.add(mv.hoist_vars[lo] != mv.hoist_vars[hi]), lit.negated())
    mv.hoist_eq_lits[(lo, hi)] = lit
    return lit


def item_same_hoist_lit(
    model: cp_model.CpModel, a: RankItem, b: RankItem, mv: ModelVars
) -> cp_model_helper.Literal | None:
    """Returns literal `hoist[a] == hoist[b]` over `(op | edge)` items, or `None` if equal."""
    oa = mv.edge_producer.get(a[1]) if a[0] else a[1]
    ob = mv.edge_producer.get(b[1]) if b[0] else b[1]
    if oa == ob:
        return None
    ha_on = oa is not None and oa in mv.hoistable
    hb_on = ob is not None and ob in mv.hoistable
    if not ha_on and not hb_on:
        return None
    if ha_on and not hb_on:
        assert oa is not None
        return mv.hoist_vars[oa].negated()
    if hb_on and not ha_on:
        assert ob is not None
        return mv.hoist_vars[ob].negated()
    assert oa is not None and ob is not None
    return same_hoist_lit(model, oa, ob, mv)


def fold_bounds(
    model: cp_model.CpModel, fid: int, shape: int, mv: ModelVars
) -> tuple[cp_model.IntVar, cp_model.IntVar] | None:
    """Returns cached exact body entry/exit `(L, H)` enclosing all non-hoisted fold members."""
    key = (fid, shape)
    if key in mv.fold_l and key in mv.fold_h:
        return (mv.fold_l[key], mv.fold_h[key])
    members = mv.fold_members.get(fid, ())
    if not members:
        return None
    hor = mv.horizons[shape]
    st_terms: list[cp_model.IntVar] = []
    en_terms: list[cp_model.IntVar] = []
    for m in members:
        if m in mv.hoistable:
            hm = mv.hoist_vars[m]
            sm = model.new_int_var(0, hor, f"fls_{fid}_{m}_{shape}")
            enforce_if(model.add(sm == mv.starts[(m, shape)]), hm.negated())
            enforce_if(model.add(sm == hor), hm)
            em = model.new_int_var(0, hor, f"fhe_{fid}_{m}_{shape}")
            enforce_if(model.add(em == mv.ends[(m, shape)]), hm.negated())
            enforce_if(model.add(em == 0), hm)
            st_terms.append(sm)
            en_terms.append(em)
        else:
            st_terms.append(mv.starts[(m, shape)])
            en_terms.append(mv.ends[(m, shape)])
    l_var = st_terms[0] if len(st_terms) == 1 else model.new_int_var(0, hor, f"fL_{fid}_{shape}")
    if len(st_terms) > 1:
        model.add_min_equality(l_var, st_terms)
    h_var = en_terms[0] if len(en_terms) == 1 else model.new_int_var(0, hor, f"fH_{fid}_{shape}")
    if len(en_terms) > 1:
        model.add_max_equality(h_var, en_terms)
    mv.fold_l[key], mv.fold_h[key] = l_var, h_var
    return (l_var, h_var)


def guard_literal(
    model: cp_model.CpModel, owner: int, guard: GuardLike, mv: ModelVars
) -> cp_model.IntVar | None:
    """Returns a cached CP-SAT literal for `guard` on `owner`, or `None` if always active."""
    if guard.unconditional:
        return None
    ckey = (owner, (guard.tile, guard.layout, guard.method, guard.hoist))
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
    model: cp_model.CpModel, span: SpanLike, shape: int, mv: ModelVars, tag: str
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
    if key.begins:
        if len(key.begins) == 1:
            s_v = mv.starts[(key.begins[0], key.shape)]
        else:
            s_v = model.new_int_var(0, mv.horizons[key.shape], f"ss_{len(mv.spans)}")
            model.add_min_equality(s_v, [mv.starts[(k, key.shape)] for k in key.begins])
    elif key.begin is not None:
        s_v = mv.starts[(key.begin, key.shape)]
    else:
        s_v = model.new_constant(0)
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
