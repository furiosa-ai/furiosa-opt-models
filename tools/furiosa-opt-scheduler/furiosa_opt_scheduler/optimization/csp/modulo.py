from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Protocol

from ortools.sat.python import cp_model, cp_model_helper

from ...structures.cycle import Clock, Cycle, PlanError, Position

__all__ = [
    "configure_solver",
    "bool_conjunction",
    "enforce_if",
    "schedule",
    "Unresolved",
    "Infeasible",
]


class Unresolved(PlanError):
    pass


class Infeasible(PlanError):
    pass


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


def schedule(cycle: Cycle, budget: float = 10) -> Clock:
    jobs = cycle.jobs
    lower = cycle.minimum
    serial = sum(j.duration for j in jobs.values())
    if lower > serial or sum(j.size for j in jobs.values()) > cycle.capacity:
        raise Infeasible("infeasible periodic dependencies or storage")
    for upper in dict.fromkeys((lower, serial)):
        model = cp_model.CpModel()
        ii = model.new_int_var(lower, upper, "ii")
        horizon = (cycle.depth + 1) * upper
        starts = {n: model.new_int_var(0, horizon - 1, n) for n in jobs}
        ends = {n: starts[n] + j.duration for n, j in jobs.items()}
        engines: dict[str, list[cp_model.IntervalVar]] = {}
        slots: list[cp_model.LinearExpr] = []
        offsets: dict[str, cp_model.IntVar] = {}
        decisions: list[cp_model.IntVar] = []
        orders: list[cp_model.IntVar] = []
        buffers: list[cp_model.IntVar] = []
        for n, j in jobs.items():
            stage = model.new_int_var(0, cycle.depth, f"stage:{n}")
            offset = model.new_int_var(0, upper - 1, f"offset:{n}")
            decisions.append(stage)
            if upper == lower:
                model.add(starts[n] == offset + stage * lower)
            for k in range(cycle.depth + 1 if upper != lower else 0):
                active = model.new_bool_var(f"{n}:{k}")
                enforce_if(model.add(stage == k), active)
                enforce_if(model.add(stage != k), active.negated())
                enforce_if(model.add(starts[n] == offset + k * ii), active)
            model.add(offset < ii)
            for other, previous in offsets.items():
                if j.locks & jobs[other].locks:
                    first = model.new_bool_var(f"{other}<{n}")
                    orders.append(first)
                    duration = jobs[other].duration
                    enforce_if(model.add(previous + duration <= offset), first)
                    enforce_if(model.add(offset + j.duration <= previous + ii), first)
                    enforce_if(model.add(offset + j.duration <= previous), first.negated())
                    enforce_if(model.add(previous + duration <= offset + ii), first.negated())
            offsets[n] = offset
            for src, d in j.deps.items():
                model.add(ends[src] <= starts[n] + d * ii)
            # The translated copy excludes exactly the wrapped prefix of the next period.
            copy = model.new_int_var(lower, 2 * upper - 1, f"next:{n}")
            model.add(copy == offset + ii)
            spans = [model.new_fixed_size_interval_var(x, j.duration, n) for x in (offset, copy)]
            engines[n] = spans
            if j.size:
                users = {
                    m: max(k.deps[n], int(n in k.previous)) for m, k in jobs.items() if n in k.deps
                }
                limit = cycle.depth + 2 + max(users.values(), default=0)
                copies = model.new_int_var(1, limit, f"slots:{n}")
                buffers.append(copies)
                if upper == lower:
                    for m, d in users.items():
                        model.add(ends[m] <= starts[n] + (copies - d) * lower)
                for k in range(1, limit if upper != lower else 1):
                    fits = model.new_bool_var(f"slots:{n}<={k}")
                    enforce_if(model.add(copies <= k), fits)
                    enforce_if(model.add(copies > k), fits.negated())
                    for m, d in users.items():
                        enforce_if(model.add(ends[m] <= starts[n] + (k - d) * ii), fits)
                slots.append(j.size * copies)
        if slots:
            model.add(sum(slots) <= cycle.capacity)
        for group in cycle.cliques:
            model.add_no_overlap([span for name in sorted(group) for span in engines[name]])
        model.minimize(ii)
        model.add_min_equality(0, list(starts.values()))
        model.add_decision_strategy(decisions, cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE)
        model.add_decision_strategy(orders, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)
        model.add_decision_strategy(buffers, cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE)
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_deterministic_time = budget
        solver.parameters.max_time_in_seconds = 1.0 if budget < 1 else budget
        solver.parameters.cp_model_presolve = False
        solver.parameters.search_branching = cp_model.FIXED_SEARCH
        solver.parameters.cp_model_probing_level = 0
        status = solver.solve(model)
        if status == cp_model.INFEASIBLE:
            continue
        if status in (cp_model.UNKNOWN, cp_model.FEASIBLE):
            raise Unresolved("period not proven within search budget")
        if status != cp_model.OPTIMAL:
            raise PlanError(f"unresolved cyclic model: {solver.status_name(status)}")
        period = solver.value(ii)
        positions: dict[str, Position] = {}
        for n, start in starts.items():
            last = max(
                [
                    solver.value(ends[n]),
                    *(
                        solver.value(ends[m]) + max(k.deps[n], int(n in k.previous)) * period
                        for m, k in jobs.items()
                        if n in k.deps
                    ),
                ]
            )
            t = solver.value(start)
            positions[n] = Position(
                stage=t // period, offset=t % period, slots=(last - t + period - 1) // period
            )
        clock = Clock(ii=period, positions=positions)
        cycle.verify(clock)
        return clock
    raise Infeasible("no feasible cyclic assignment")
