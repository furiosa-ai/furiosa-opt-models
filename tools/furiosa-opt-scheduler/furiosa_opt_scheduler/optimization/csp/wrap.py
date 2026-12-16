"""Exact periodic modulo wrap encoding for CP-SAT cumulative lifetime constraints."""

from __future__ import annotations

from dataclasses import dataclass

from ortools.sat.python import cp_model

from .modulo import ModelVars, WrapKey, choice_demand, enforce_if

__all__ = ["WrapSpec", "add_exact_wrap"]


@dataclass(frozen=True, slots=True)
class WrapSpec:
    """Scaled per-choice demand table and shift limits for one exact periodic wrap."""

    key: WrapKey
    table: tuple[int, ...]
    producer_shift_max: int
    consumer_shift_max: tuple[int, ...]
    ordered_consumers: bool = False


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

    if (
        key.owner is not None
        and wrap.producer_shift_max == 1
        and key.distance == 0
        and (wrap.ordered_consumers or all(c_sm == 0 for c_sm in wrap.consumer_shift_max))
    ):
        # Exact identity for shift_diff in {0, 1}: [a, P + b] mod P == [a, P] + [0, b].
        sh_o = mv.shifts[key.owner]
        all_ends = [mv.ends[(k, s)] for k in key.ends if k == key.owner]
        if key.begin is not None and key.ends and key.ends[0] == key.begin and len(key.ends) > 1:
            all_ends = [mv.ends[(key.begin, s)]]
        all_ends.extend(mv.ends[(c, s)] for c in key.consumers)
        if len(all_ends) == 1:
            b_all = all_ends[0]
        else:
            b_all = model.new_int_var(0, hor, f"wba_{tag}")
            model.add_max_equality(b_all, all_ends)
        if all(c_sm == 0 for c_sm in wrap.consumer_shift_max):
            w_flag = sh_o
            c_ends = [mv.ends[(c, s)] for c in key.consumers]
            if len(c_ends) == 1:
                b_wrap = c_ends[0]
            else:
                b_wrap = model.new_int_var(0, hor, f"wbw_{tag}")
                model.add_max_equality(b_wrap, c_ends)
        else:
            w_lits: list[cp_model.IntVar] = []
            w_ends: list[cp_model.IntVar] = []
            for ci, (c, c_sm) in enumerate(
                zip(key.consumers, wrap.consumer_shift_max, strict=True)
            ):
                if c_sm == 0:
                    w_lits.append(sh_o)
                    w_ends.append(mv.ends[(c, s)])
                else:
                    sh_c = mv.shifts[c]
                    wc = model.new_bool_var(f"wc_{tag}_{ci}")
                    model.add(wc <= sh_o)
                    model.add(wc + sh_c <= 1)
                    model.add(wc >= sh_o - sh_c)
                    w_lits.append(wc)
                    ew = model.new_int_var(0, hor, f"wec_{tag}_{ci}")
                    enforce_if(model.add(ew == mv.ends[(c, s)]), wc)
                    enforce_if(model.add(ew == 0), wc.negated())
                    w_ends.append(ew)
            w_flag = w_lits[0] if len(w_lits) == 1 else model.new_bool_var(f"wf_{tag}")
            if len(w_lits) > 1:
                model.add_max_equality(w_flag, w_lits)
            if len(w_ends) == 1:
                b_wrap = w_ends[0]
            else:
                b_wrap = model.new_int_var(0, hor, f"wbw_{tag}")
                model.add_max_equality(b_wrap, w_ends)
        e1 = model.new_int_var(0, hor, f"we1_{tag}")
        enforce_if(model.add(e1 == b_all), w_flag.negated())
        enforce_if(model.add(e1 == per_s), w_flag)
        d1 = model.new_int_var(0, hor, f"wd1_{tag}")
        model.add(d1 == e1 - a_var)
        iv1 = model.new_interval_var(a_var, d1, e1, f"wiv1_{tag}")
        iv2 = model.new_optional_interval_var(0, b_wrap, b_wrap, w_flag, f"wiv2_{tag}")
        dem: int | cp_model.IntVar = (
            wrap.table[0]
            if min(wrap.table) == max(wrap.table)
            else choice_demand(model, key.owner, wrap.table, mv, f"wrd_{tag}")
        )
        return (0, (iv1, iv2), dem)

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
    for k, lit in enumerate(q_lits):
        enforce_if(model.add(full_dem == k * rem_dem), lit)
    return (full_dem, (iv1, iv2), rem_dem)
