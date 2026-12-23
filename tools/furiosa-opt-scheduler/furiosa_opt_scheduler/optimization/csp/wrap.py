"""Exact periodic `(q, r)` and fold-boundary `[L, H)` wrap encoding for CP-SAT capacities."""

from __future__ import annotations

from dataclasses import dataclass

from ortools.sat.python import cp_model

from .modulo import ModelVars, bool_and, enforce_if, fold_bounds, span_start
from .protocol import SpanLike

__all__ = ["WrapSpec", "add_exact_wrap"]


@dataclass(frozen=True, slots=True)
class WrapSpec:
    """One exact periodic `(q, r) = divmod(b - a, P)` or fold-boundary `[L, H)` lifetime wrap."""

    owner: int | None
    span: SpanLike
    shape: int
    amount: int
    guard: cp_model.IntVar | None = None


def add_exact_wrap(
    model: cp_model.CpModel, wrap: WrapSpec, mv: ModelVars, tag: str
) -> tuple[cp_model.IntVar | int, tuple[cp_model.IntervalVar, ...], int]:
    """Encodes exact fold-boundary `[L, H)` wrap (inner folds) or periodic `(q, r)` wrap."""
    if wrap.amount <= 0:
        return (0, (), 0)
    s, ow, sp = wrap.shape, wrap.owner, wrap.span
    per_s, hor = mv.periods[s], mv.horizons[s]
    a_var = span_start(model, sp, s, mv, f"wa_{tag}")
    p_sm = mv.shift_max.get(ow, 0) if ow is not None else 0
    max_m = max(0, p_sm + sp.distance)
    consumers = sp.wrap_consumers(ow)
    c_sms = tuple(0 if c in mv.inner_shift else mv.shift_max.get(c, 0) for c in consumers)

    if (
        ow is not None
        and ow in mv.inner_shift
        and p_sm >= 1
        and sp.distance == 0
        and all(c_sm == 0 for c_sm in c_sms)
    ):
        fid = mv.fold_of.get(ow)
        fb = fold_bounds(model, fid, s, mv) if fid is not None else None
        l_var, h_var = fb if fb is not None else (model.new_constant(0), per_s)
        sh_o = mv.shifts[ow]
        deltas = [
            sh_o - mv.shifts[c] if (c in mv.inner_shift and mv.shift_max.get(c, 0) > 0) else sh_o
            for c in consumers
        ]
        max_d = model.new_int_var(0, p_sm, f"imd_{tag}")
        model.add_max_equality(max_d, deltas)
        c1 = model.new_bool_var(f"ic1_{tag}")
        enforce_if(model.add(max_d >= 1), c1)
        enforce_if(model.add(max_d == 0), c1.negated())
        c_ends = [mv.ends[(c, s)] for c in consumers]
        b_read = c_ends[0] if len(c_ends) == 1 else model.new_int_var(0, hor, f"ibr_{tag}")
        if len(c_ends) > 1:
            model.add_max_equality(b_read, c_ends)
        hi_0 = model.new_int_var(0, hor, f"ih0_{tag}")
        model.add_max_equality(hi_0, [mv.ends[(ow, s)], b_read])
        g = wrap.guard
        act0 = c1.negated() if g is None else bool_and(model, c1.negated(), g, f"ia0_{tag}")
        act1 = c1 if g is None else bool_and(model, c1, g, f"ia1_{tag}")

        # Unwrapped (d == 0): [a_var, hi_0)
        d0 = model.new_int_var(0, hor, f"id0_{tag}")
        enforce_if(model.add(d0 == hi_0 - a_var), act0)
        iv0 = model.new_optional_interval_var(a_var, d0, hi_0, act0, f"iiv0_{tag}")

        # Wrapped (d >= 1): outgoing [a_var, H) + incoming [L, b_read)
        d_out = model.new_int_var(0, hor, f"ido_{tag}")
        enforce_if(model.add(d_out == h_var - a_var), act1)
        iv_out = model.new_optional_interval_var(a_var, d_out, h_var, act1, f"iivo_{tag}")

        d_in = model.new_int_var(0, hor, f"idi_{tag}")
        enforce_if(model.add(d_in == b_read - l_var), act1)
        iv_in = model.new_optional_interval_var(l_var, d_in, b_read, act1, f"iivi_{tag}")

        ivs_list: list[cp_model.IntervalVar] = [iv0, iv_out, iv_in]
        for k in range(2, p_sm + 1):
            ck = model.new_bool_var(f"ic{k}_{tag}")
            enforce_if(model.add(max_d >= k), ck)
            enforce_if(model.add(max_d <= k - 1), ck.negated())
            actk = ck if g is None else bool_and(model, ck, g, f"iak{k}_{tag}")
            df = model.new_int_var(0, hor, f"idf{k}_{tag}")
            enforce_if(model.add(df == h_var - l_var), actk)
            ivs_list.append(
                model.new_optional_interval_var(l_var, df, h_var, actk, f"iivf{k}_{tag}")
            )
        return (0, tuple(ivs_list), wrap.amount)

    if (
        ow is not None
        and wrap.guard is None
        and p_sm == 1
        and sp.distance == 0
        and all(c_sm == 0 for c_sm in c_sms)
    ):
        sh_o = mv.shifts[ow]
        all_ends = [mv.ends[(k, s)] for k in sp.ends if k == ow]
        if sp.begin is not None and sp.ends and sp.ends[0] == sp.begin and len(sp.ends) > 1:
            all_ends = [mv.ends[(sp.begin, s)]]
        all_ends.extend(mv.ends[(c, s)] for c in consumers)
        b_all = all_ends[0] if len(all_ends) == 1 else model.new_int_var(0, hor, f"wba_{tag}")
        if len(all_ends) > 1:
            model.add_max_equality(b_all, all_ends)
        c_ends = [mv.ends[(c, s)] for c in consumers]
        b_wrap = c_ends[0] if len(c_ends) == 1 else model.new_int_var(0, hor, f"wbw_{tag}")
        if len(c_ends) > 1:
            model.add_max_equality(b_wrap, c_ends)
        e1 = model.new_int_var(0, hor, f"we1_{tag}")
        enforce_if(model.add(e1 == b_all), sh_o.negated())
        enforce_if(model.add(e1 == per_s), sh_o)
        d1 = model.new_int_var(0, hor, f"wd1_{tag}")
        model.add(d1 == e1 - a_var)
        iv1 = model.new_interval_var(a_var, d1, e1, f"wiv1_{tag}")
        iv2 = model.new_optional_interval_var(0, b_wrap, b_wrap, sh_o, f"wiv2_{tag}")
        return (0, (iv1, iv2), wrap.amount)

    b_terms: list[cp_model.LinearExprT] = []
    if sp.begin is not None and sp.ends and sp.ends[0] == sp.begin and len(sp.ends) > 1:
        b_terms.append(mv.ends[(sp.begin, s)])
    else:
        b_terms.extend(mv.ends[(k, s)] for k in sp.ends if k == ow)

    for ci, (c, c_sm) in enumerate(zip(consumers, c_sms, strict=True)):
        if ow is None or (p_sm == 0 and c_sm == 0):
            b_terms.append(mv.ends[(c, s)] + sp.distance * per_s)
            continue
        lo_d, hi_d = -c_sm + sp.distance, p_sm + sp.distance
        dc = mv.shifts[ow] - (0 if c_sm == 0 else mv.shifts[c]) + sp.distance
        dc_p = model.new_int_var(min(0, lo_d) * hor, max(0, hi_d) * hor, f"dp_{tag}_{ci}")
        vals = tuple(range(lo_d, hi_d + 1))
        flags = [model.new_bool_var(f"df_{tag}_{ci}_{k}") for k in vals]
        model.add_exactly_one(flags)
        model.add(dc == sum(k * fl for k, fl in zip(vals, flags, strict=True)))
        for k, fl in zip(vals, flags, strict=True):
            enforce_if(model.add(dc_p == k * per_s), fl)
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
    for k, lit in enumerate(q_lits):
        enforce_if(model.add(len_var == k * per_s + r_var), lit)

    e1 = model.new_int_var(0, hor, f"we1_{tag}")
    model.add_min_equality(e1, [a_var + r_var, per_s])
    d1 = model.new_int_var(0, hor, f"wd1_{tag}")
    model.add(d1 == e1 - a_var)
    e2 = model.new_int_var(0, hor, f"we2_{tag}")
    model.add_max_equality(e2, [0, a_var + r_var - per_s])
    if wrap.guard is None:
        iv1 = model.new_interval_var(a_var, d1, e1, f"wiv1_{tag}")
        iv2 = model.new_interval_var(0, e2, e2, f"wiv2_{tag}")
        full_dem = model.new_int_var(0, wrap.amount * max_m, f"wfd_{tag}")
        model.add(full_dem == wrap.amount * q_var)
    else:
        iv1 = model.new_optional_interval_var(a_var, d1, e1, wrap.guard, f"wiv1_{tag}")
        iv2 = model.new_optional_interval_var(0, e2, e2, wrap.guard, f"wiv2_{tag}")
        full_dem = model.new_int_var(0, wrap.amount * max_m, f"wfd_{tag}")
        enforce_if(model.add(full_dem == wrap.amount * q_var), wrap.guard)
        enforce_if(model.add(full_dem == 0), wrap.guard.negated())
    return (full_dem, (iv1, iv2), wrap.amount)
