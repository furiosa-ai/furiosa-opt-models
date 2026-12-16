"""CP-SAT builders for variables and all four constraint rule families."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from operator import itemgetter
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .capacity import add_capacity
from .modulo import ModelVars, enforce_if

if TYPE_CHECKING:
    from . import CspAllowed, CspPrecedence, CspSpec

__all__ = ["ShiftBounds", "ShiftScope", "add_rules", "build_vars", "probe_warmstart", "seed_hints"]


class ShiftScope(StrEnum):
    """Which endpoints' modulo shifts participate in a precedence inequality."""

    BOTH = "both"
    PRODUCER = "producer"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class ShiftBounds:
    """Global shift ceiling and set of operations fixed to zero shift."""

    max_shift: int
    zero_shift: frozenset[int]


def build_vars(model: cp_model.CpModel, spec: CspSpec) -> ModelVars:
    """Allocates choice, shift, start, duration, end, interval, and period variables."""
    smax = spec.shift_max
    choices = [
        model.new_int_var(0, max(0, len(spec.choice_shift_max[i]) - 1), f"c_{i}")
        for i in range(spec.num_ops)
    ]
    shifts = [
        model.new_bool_var(f"sh_{i}")
        if max(spec.choice_shift_max[i], default=0) == 1
        else model.new_int_var(0, max(spec.choice_shift_max[i], default=0), f"sh_{i}")
        for i in range(spec.num_ops)
    ]
    lits: dict[tuple[int, int], cp_model.IntVar] = {}
    for i, shift_row in enumerate(spec.choice_shift_max):
        op_lits = [model.new_bool_var(f"cl_{i}_{cid}") for cid in range(len(shift_row))]
        for cid, lit in enumerate(op_lits):
            lits[(i, cid)] = lit
        if op_lits:
            model.add_exactly_one(op_lits)
            model.add(choices[i] == sum(cid * lit for cid, lit in enumerate(op_lits)))

    totals = [0] * spec.num_shapes
    for dur in spec.durations:
        if dur.table:
            totals[dur.shape] += max(map(itemgetter(1), dur.table))
    horizons = [max(1, total * (smax + 2) + 10) for total in totals]

    starts: dict[tuple[int, int], cp_model.IntVar] = {}
    durs: dict[tuple[int, int], cp_model.IntVar] = {}
    ends: dict[tuple[int, int], cp_model.IntVar] = {}
    ivs: dict[tuple[int, int], cp_model.IntervalVar] = {}
    periods: list[cp_model.IntVar] = []
    for s, horizon in enumerate(horizons):
        per_s = model.new_int_var(0, horizon, f"p_{s}")
        periods.append(per_s)
        for i in range(spec.num_ops):
            st = model.new_int_var(0, horizon, f"st_{i}_{s}")
            du = model.new_int_var(0, horizon, f"du_{i}_{s}")
            en = model.new_int_var(0, horizon, f"en_{i}_{s}")
            starts[(i, s)], durs[(i, s)], ends[(i, s)] = st, du, en
            ivs[(i, s)] = model.new_interval_var(st, du, en, f"iv_{i}_{s}")
            model.add(en <= per_s)
    return ModelVars(choices, shifts, lits, starts, durs, ends, ivs, periods, horizons, {})


def add_rules(model: cp_model.CpModel, spec: CspSpec, mv: ModelVars) -> None:
    """Translates shift bounds and all four constraint families into CP-SAT constraints."""
    zero_ops: list[int] = []
    for op_idx, shift_row in enumerate(spec.choice_shift_max):
        lo_s = min(shift_row, default=0)
        hi_s = max(shift_row, default=0)
        if hi_s == 0:
            zero_ops.append(op_idx)
        elif lo_s < hi_s:
            bound = sum(
                sm * mv.choice_lits[(op_idx, cid)] for cid, sm in enumerate(shift_row) if sm
            )
            if op_idx in spec.inner_shift_ops:
                model.add(mv.shifts[op_idx] == bound)
            else:
                model.add(mv.shifts[op_idx] <= bound)

    shift_bounds = ShiftBounds(spec.shift_max, frozenset(zero_ops))

    def add_allowed(rule: CspAllowed) -> None:
        if len(rule.operations) == 1:
            op_idx = rule.operations[0]
            permitted = {row[0] for row in rule.tuples}
            for cid in range(len(spec.choice_shift_max[op_idx])):
                if cid not in permitted:
                    model.add(mv.choice_lits[(op_idx, cid)] == 0)
            return
        if len(rule.operations) == 2 and rule.equalities:
            o0, o1 = rule.operations
            for eq in rule.equalities:
                lhs = sum(w * mv.choice_lits[(o0, cid)] for cid, w in enumerate(eq.left_weights))
                rhs = sum(w * mv.choice_lits[(o1, cid)] for cid, w in enumerate(eq.right_weights))
                model.add(lhs == rhs)
            return
        vars_list = [mv.choices[op_idx] for op_idx in rule.operations]
        model.add_allowed_assignments(vars_list, [list(row) for row in rule.tuples])

    def add_precedence(rule: CspPrecedence, idx: int) -> None:
        p_en = mv.ends[(rule.producer, rule.shape)]
        c_st = mv.starts[(rule.consumer, rule.shape)]
        per_s = mv.periods[rule.shape]
        smax = shift_bounds.max_shift
        zero_shift = shift_bounds.zero_shift
        match rule.shift_scope:
            case ShiftScope.NONE:
                model.add(p_en - c_st <= rule.distance * per_s)
                return
            case ShiftScope.PRODUCER:
                c_zero = True
            case ShiftScope.BOTH:
                c_zero = rule.consumer in zero_shift
                if smax > 0 and not c_zero:
                    model.add(mv.shifts[rule.producer] >= mv.shifts[rule.consumer] - rule.distance)
        if smax == 0 or (rule.producer in zero_shift and c_zero):
            model.add(p_en - c_st <= rule.distance * per_s)
            return
        if smax == 1 and rule.distance == 0:
            p_sh = mv.shifts[rule.producer]
            if c_zero:
                enforce_if(model.add(p_en <= c_st), p_sh.negated())
            else:
                same = model.new_bool_var(f"ds0_{idx}")
                c_sh = mv.shifts[rule.consumer]
                enforce_if(model.add(p_sh == c_sh), same)
                enforce_if(model.add(p_sh != c_sh), same.negated())
                enforce_if(model.add(p_en <= c_st), same)
            return
        ds = model.new_int_var(-smax, smax, f"ds_{idx}")
        model.add(
            ds
            == (
                mv.shifts[rule.producer]
                if c_zero
                else mv.shifts[rule.producer] - mv.shifts[rule.consumer]
            )
        )
        for k in range(-smax, smax + 1):
            flag = model.new_bool_var(f"dsb_{idx}_{k}")
            enforce_if(model.add(ds == k), flag)
            enforce_if(model.add(ds != k), flag.negated())
            enforce_if(model.add(p_en - c_st <= (k + rule.distance) * per_s), flag)

    for dur in spec.durations:
        model.add(
            mv.durs[(dur.operation, dur.shape)]
            == sum(ticks * mv.choice_lits[(dur.operation, cid)] for cid, ticks in dur.table)
        )
    for allowed in spec.allowed:
        add_allowed(allowed)
    for idx, prec in enumerate(spec.precedences):
        add_precedence(prec, idx)
    for idx, cap in enumerate(spec.capacities):
        add_capacity(model, spec, cap, idx, mv)


def probe_warmstart(
    model: cp_model.CpModel,
    mv: ModelVars,
    spec: CspSpec,
    scheds: list[tuple[list[int], list[int], int]],
    shifts: list[int],
) -> cp_model.CpSolver | None:
    """Completes a full-model CP-SAT warm-start hint via a fast pinned-choice probe."""
    n = spec.num_ops

    def attempt(
        cand_shifts: list[int] | None, pin_times: bool, limit_s: float
    ) -> cp_model.CpSolver | None:
        probe = cp_model.CpModel()
        probe.proto.copy_from(model.proto)
        for i in range(n):
            probe.add(mv.choices[i] == spec.hint_choices[i])
            if cand_shifts is not None:
                probe.add(mv.shifts[i] == cand_shifts[i])
        if pin_times:
            for s, (st_s, en_s, per_v) in enumerate(scheds):
                for i in range(n):
                    probe.add(mv.starts[(i, s)] == st_s[i])
                    probe.add(mv.ends[(i, s)] == en_s[i])
                probe.add(mv.periods[s] == per_v)
        ps = cp_model.CpSolver()
        ps.parameters.max_time_in_seconds = limit_s
        ps.parameters.num_workers = 1
        ps.parameters.cp_model_probing_level = 0
        if ps.solve(probe) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        for v_idx in range(100_000):
            try:
                var = model.get_int_var_from_proto_index(v_idx)
            except (IndexError, ValueError):
                return ps
            model.add_hint(var, ps.value(probe.get_int_var_from_proto_index(v_idx)))
        return ps

    pin_t = min(0.35, max(0.10, spec.budget_seconds * 0.20))
    if (solved := attempt(shifts, True, pin_t)) is not None:
        return solved
    if spec.budget_seconds >= 0.6:
        return attempt(None, False, min(0.35, spec.budget_seconds * 0.20))
    return None


def seed_hints(
    model: cp_model.CpModel,
    mv: ModelVars,
    spec: CspSpec,
    scheds: list[tuple[list[int], list[int], int]],
    z_floors: tuple[cp_model.IntVar, tuple[int, ...], list[int]],
) -> None:
    """Seeds CP-SAT model hints when pinned-choice probe warmstart did not complete."""
    z, floors, shifts = z_floors
    for i, picked in enumerate(spec.hint_choices):
        model.add_hint(mv.choices[i], picked)
        model.add_hint(mv.shifts[i], shifts[i])
        for cid in range(len(spec.choice_shift_max[i])):
            model.add_hint(mv.choice_lits[(i, cid)], int(cid == picked))
    z_hint = 0
    for s, (st_s, en_s, per_v) in enumerate(scheds):
        for i in range(spec.num_ops):
            model.add_hint(mv.starts[(i, s)], st_s[i])
            model.add_hint(mv.durs[(i, s)], en_s[i] - st_s[i])
            model.add_hint(mv.ends[(i, s)], en_s[i])
        model.add_hint(mv.periods[s], per_v)
        z_hint = max(z_hint, (per_v * spec.scale + floors[s] - 1) // floors[s])
    model.add_hint(z, z_hint)
