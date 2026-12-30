from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Protocol

from ortools.sat.python import cp_model, cp_model_helper

from ...structures.cycle import Clock, Cycle, PlanError, Position
from .separation import Unresolved, separate

__all__ = [
    "decide",
    "TICK",
    "configure_solver",
    "bool_conjunction",
    "enforce_if",
    "schedule",
    "Unresolved",
    "Infeasible",
]

TICK = 500


class Infeasible(PlanError):
    pass


def decide(model: cp_model.CpModel, solver: cp_model.CpSolver, carried: bool) -> bool:
    solver.parameters.search_branching = cp_model.FIXED_SEARCH
    solver.parameters.cp_model_presolve = False
    solver.parameters.num_workers = 1
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.linearization_level = 0
    solver.parameters.max_deterministic_time = 10 if carried else 0.02
    status = solver.solve(model)
    if status == cp_model.UNKNOWN:
        solver.parameters.cp_model_presolve = True
        solver.parameters.search_branching = cp_model.AUTOMATIC_SEARCH
        solver.parameters.num_workers = 4
        solver.parameters.max_deterministic_time = 10
        status = solver.solve(model)
    if status == cp_model.MODEL_INVALID:
        raise PlanError(model.validate())
    if status not in (cp_model.OPTIMAL, cp_model.INFEASIBLE):
        raise Unresolved(f"joint period: {solver.status_name(status)}")
    return status == cp_model.OPTIMAL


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
    if num_ops <= 6:
        solver.parameters.num_workers = 1
        solver.parameters.linearization_level = 2
    else:
        solver.parameters.num_workers = min(8, os.cpu_count() or 1)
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


def schedule(
    cycle: Cycle, budget: float = 10, *, tick: int = 1, period: int | None = None
) -> Clock:
    if tick < 1:
        raise PlanError("expected a positive clock tick")
    jobs = {
        n: j.model_copy(update={"duration": (j.duration + tick - 1) // tick})
        for n, j in cycle.jobs.items()
    }
    rounded = Cycle(
        jobs=jobs, capacity=cycle.capacity, depth=cycle.depth, registers=cycle.registers
    )
    lower = period or rounded.minimum
    upper = period or sum(j.duration for j in jobs.values())
    if lower > upper or any(sum(p.sizes.values()) > p.capacity for p in cycle.pools):
        raise Infeasible("infeasible periodic dependencies or storage")
    best: Clock | None = None
    ii = lower
    while lower <= upper:
        paths = rounded.distances(ii)
        horizon = (cycle.depth + 1) * ii
        if paths is None or any(max(p.values()) >= horizon for p in paths.values()):
            lower = ii + 1
            ii = (lower + upper) // 2
            continue
        model = cp_model.CpModel()
        feedback = [n for n, j in jobs.items() if any(d and m != n for m, d in j.deps.items())]
        busiest = max(rounded.cliques, key=lambda g: sum(jobs[n].duration for n in g))
        carried = not feedback and any(j.previous for j in jobs.values())
        anchor = feedback[0] if feedback else next(n for n in jobs if carried or n in busiest)
        origin = model.new_int_var(1 - horizon, 0, "origin")
        starts = {
            n: model.new_int_var(
                max(1 - horizon, paths[anchor].get(n, 1 - horizon)),
                min(horizon - 1, -paths[n].get(anchor, 1 - horizon)),
                n,
            )
            for n in jobs
        }
        ends = {n: starts[n] + j.duration for n, j in jobs.items()}
        slots: dict[str, cp_model.IntVar] = {}
        stages: list[cp_model.IntVar] = []
        orders: list[cp_model.IntVar] = []
        buffers: list[cp_model.IntVar] = []
        spans: dict[str, list[cp_model.IntervalVar]] = {}
        offsets: dict[str, cp_model.IntVar] = {}
        for n, j in jobs.items():
            model.add_linear_constraint(starts[n] - origin, 0, horizon - 1)
            stage = model.new_int_var(-cycle.depth - 1, cycle.depth, "")
            offset = model.new_int_var(0, ii - 1, "")
            stages.append(stage)
            model.add(starts[n] == offset + stage * ii)
            spans[n] = [
                model.new_fixed_size_interval_var(x, j.duration, n) for x in (offset, offset + ii)
            ]
            for other, prior in offsets.items():
                if j.locks & jobs[other].locks:
                    first = model.new_bool_var("")
                    orders.append(first)
                    width = jobs[other].duration
                    enforce_if(model.add(prior + width <= offset), first)
                    enforce_if(model.add(offset + j.duration <= prior + ii), first)
                    enforce_if(model.add(offset + j.duration <= prior), first.negated())
                    enforce_if(model.add(prior + width <= offset + ii), first.negated())
            offsets[n] = offset
            for dst, delay in paths[n].items():
                if dst != n:
                    model.add(starts[dst] >= starts[n] + delay)
            if any(n in pool.sizes for pool in cycle.pools):
                users = {
                    m: max(k.deps[n], int(n in k.previous)) for m, k in jobs.items() if n in k.deps
                }
                limit = cycle.depth + 2 + max(users.values(), default=0)
                copies = model.new_int_var(1, limit, f"slots:{n}")
                buffers.append(copies)
                for m, d in users.items():
                    model.add(ends[m] <= starts[n] + (copies - d) * ii)
                slots[n] = copies
        for pool in cycle.pools:
            if pool.sizes:
                model.add(sum(slots[n] * size for n, size in pool.sizes.items()) <= pool.capacity)
        for group in rounded.cliques:
            model.add_no_overlap([span for name in sorted(group) for span in spans[name]])
        model.add_min_equality(origin, list(starts.values()))
        if not carried:
            model.add_decision_strategy(buffers, cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE)
        model.add_decision_strategy(stages, cp_model.CHOOSE_FIRST, cp_model.SELECT_MEDIAN_VALUE)
        model.add_decision_strategy(orders, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)
        if carried:
            model.add_decision_strategy(buffers, cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE)
        model.add_decision_strategy(
            list(starts.values()), cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE
        )
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_deterministic_time = min(0.02, budget)
        solver.parameters.max_time_in_seconds = budget
        solver.parameters.cp_model_presolve = False
        solver.parameters.linearization_level = 0
        solver.parameters.search_branching = cp_model.FIXED_SEARCH
        solver.parameters.cp_model_probing_level = 0
        load = max((n for n in jobs if not jobs[n].deps), key=lambda n: jobs[n].size, default=None)
        if carried or (feedback and load):
            load = anchor if carried else load
            assert load is not None
            consumers = [j.locks for j in jobs.values() if load in j.deps]
            peers = [
                n
                for n, j in reversed(jobs.items())
                if not j.locks & jobs[load].locks and j.locks in consumers
            ]
            preferred = model.clone()
            preferred.add(starts[load] == origin)
            if feedback and peers:
                preferred.add(starts[peers[0]] == origin + ii)
            status = solver.solve(preferred)
            if status != cp_model.OPTIMAL:
                status = solver.solve(model)
        else:
            status = solver.solve(model)
        if status == cp_model.UNKNOWN and feedback:
            solver.parameters.cp_model_presolve = True
            solver.parameters.search_branching = cp_model.AUTOMATIC_SEARCH
            solver.parameters.max_deterministic_time = budget
            status = solver.solve(model)
        if status == cp_model.UNKNOWN:
            witness = separate(rounded, paths, ii)
        elif status == cp_model.OPTIMAL:
            witness = {n: solver.value(start) for n, start in starts.items()}
        elif status == cp_model.INFEASIBLE:
            witness = None
        else:
            raise PlanError(f"unresolved cyclic model: {solver.status_name(status)}")
        if witness is None:
            lower = ii + 1
            ii = (lower + upper) // 2
            continue
        period = ii * tick
        positions: dict[str, Position] = {}
        times = {n: start * tick for n, start in witness.items()}
        earliest = min(times.values())
        for n, time in times.items():
            last = max(
                (
                    times[m] + j.duration + max(j.deps[n], int(n in j.previous)) * period
                    for m, j in cycle.jobs.items()
                    if n in j.deps
                ),
                default=time + cycle.jobs[n].duration,
            )
            t = time - earliest
            positions[n] = Position(
                stage=t // period,
                offset=t % period,
                slots=max(1, (last - time + period - 1) // period),
            )
        best = Clock(ii=period, positions=positions)
        upper = ii - 1
        ii = (lower + upper) // 2
    if best is None:
        raise Infeasible("no feasible cyclic assignment")
    cycle.verify(best)
    return best
