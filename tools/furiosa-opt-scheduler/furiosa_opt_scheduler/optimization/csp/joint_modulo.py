from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ortools.sat.python import cp_model as cp

from ...structures.cycle import Clock, PlanError, Position
from .benders_master import MasterChoice, MasterModel
from .modulo import Unresolved, enforce_if

__all__ = ["Alternative", "Joint", "Task", "Solution"]

TICK = 500
Sizes = tuple[int, ...]


class Alternative(NamedTuple):
    ps: int
    locks: int
    bindings: dict[str, int]
    sizes: Sizes = ()
    fixed: Sizes = ()
    service: Sizes = ()

    @property
    def ticks(self) -> int:
        return (self.ps + TICK - 1) // TICK


@dataclass(frozen=True, slots=True)
class Task:
    name: str
    alternatives: list[Alternative]
    deps: dict[str, int]
    previous: tuple[str, ...] = ()


class Solution(NamedTuple):
    choice: MasterChoice
    clock: Clock


class Joint:
    def __init__(self, tasks: list[Task], capacity: Sizes, depth: int = 3):
        self.tasks = tasks
        self.capacity = capacity
        self.depth = depth
        domains = [t.alternatives for t in tasks]
        self.upper = sum(max(a.ticks for a in group) for group in domains) or 1
        self.master = MasterModel.build(tuple(tuple(a.ticks for a in g) for g in domains))
        self.master.couple(tuple(tuple(a.bindings for a in g) for g in domains))
        model, ii = self.master.model, self.master.z_master
        model.add_linear_constraint(ii, 1, self.upper)
        self.rows = {
            t.name: list(zip(t.alternatives, row, strict=True))
            for t, row in zip(tasks, self.master.rows, strict=True)
        }
        self.jobs = [t for t in tasks if any(a.ps for a in t.alternatives)]
        self.duration = {n: sum(p * a.ticks for a, p in row) for n, row in self.rows.items()}
        self.users = {
            t.name: {
                u.name: max(u.deps[t.name], int(t.name in u.previous))
                for u in self.jobs
                if t.name in u.deps
            }
            for t in self.jobs
        }
        alternatives = [pair for row in self.rows.values() for pair in row]
        resources = {
            frozenset(i for i, (a, _) in enumerate(alternatives) if a.locks & (1 << bit))
            for bit in range(max(a.locks.bit_length() for a, _ in alternatives))
        }
        self.locks = [sorted(g) for g in resources if g and not any(g < h for h in resources)]
        for group in self.locks:
            model.add(sum(alternatives[i][0].ticks * alternatives[i][1] for i in group) <= ii)
        starts = {t.name: model.new_int_var(0, (depth + 1) * self.upper, "") for t in self.jobs}
        for t in self.jobs:
            model.add(starts[t.name] < (depth + 1) * ii)
            for src, distance in t.deps.items():
                model.add(starts[src] + self.duration[src] <= starts[t.name] + distance * ii)
        self.loads = [
            sum(p * a.service[k] for a, p in alternatives)
            for k in range(len(alternatives[0][0].service))
        ]
        self.minimum = 1

    def exclude(self, choice: MasterChoice) -> bool:
        return self.master.add_nogood(choice)

    def solve(self, ceiling: int = 1 << 60, periods: int = 0) -> Solution | None:
        model = self.master.model
        for load in self.loads:
            model.add(load < ceiling)
        upper = min(self.upper, (ceiling - 1) // (periods * TICK)) if periods else self.upper
        if upper < self.minimum:
            return None
        model.add(self.master.z_master <= upper)
        solver = cp.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = 10
        status = solver.solve(model)
        if status == cp.INFEASIBLE:
            return None
        if status != cp.OPTIMAL:
            raise Unresolved(f"joint lower bound: {solver.status_name(status)} {model.validate()}")
        lower = solver.value(self.master.z_master)
        ii = lower
        best = None
        while lower <= upper:
            trial = self.at(ii, solver)
            if trial is None:
                lower = ii + 1
            else:
                best = trial
                upper = ii - 1
            ii = (lower + upper) // 2
        self.minimum = lower
        return best

    def at(self, ii: int, solver: cp.CpSolver) -> Solution | None:
        model = self.master.model.clone()
        model.clear_objective()
        model.add(self.master.z_master == ii)
        horizon = (self.depth + 1) * ii
        starts = {t.name: model.new_int_var(0, horizon - 1, t.name) for t in self.jobs}
        ends = {n: s + self.duration[n] for n, s in starts.items()}
        if starts:
            model.add_min_equality(0, list(starts.values()))
        spans: list[list[cp.IntervalVar]] = []
        demands: list[list[cp.LinearExpr]] = [[] for _ in self.capacity]
        stages: list[cp.IntVar] = []
        for name, row in self.rows.items():
            copies = model.new_constant(1)
            offset = model.new_constant(0)
            limit = 1
            if name in starts:
                stage = model.new_int_var(0, self.depth, "")
                stages.append(stage)
                offset = model.new_int_var(0, ii - 1, "")
                model.add(starts[name] == stage * ii + offset)
                users = self.users[name]
                limit = self.depth + 2 + max(users.values(), default=0)
                copies = model.new_int_var(1, limit, "")
                for dst, distance in users.items():
                    model.add(ends[dst] <= starts[name] + (copies - distance) * ii)
            for a, pick in row:
                # Adjacent replicas cover both pieces of every wrap, including self-overlap.
                spans.append(
                    [
                        model.new_optional_fixed_size_interval_var(x, a.ticks, pick, name)
                        for x in (offset, offset + ii)
                    ]
                    if a.ps
                    else []
                )
                count = copies
                if len(row) > 1 and any(a.sizes):
                    count = model.new_int_var(0, limit, "")
                    enforce_if(model.add(count == copies), pick)
                    enforce_if(model.add(count == 0), pick.negated())
                for i, size in enumerate(a.sizes):
                    if size:
                        demands[i].append(size * count)
                for i, size in enumerate(a.fixed):
                    if size:
                        demands[i].append(size * pick)
        for t in self.jobs:
            for src, d in t.deps.items():
                model.add(ends[src] <= starts[t.name] + d * ii)
        for group in self.locks:
            model.add_no_overlap([span for i in group for span in spans[i]])
        for terms, capacity in zip(demands, self.capacity, strict=True):
            if terms:
                model.add(sum(terms) <= capacity)
        model.add_decision_strategy(stages, cp.CHOOSE_FIRST, cp.SELECT_MIN_VALUE)
        model.add_decision_strategy(list(starts.values()), cp.CHOOSE_FIRST, cp.SELECT_MIN_VALUE)
        solver.parameters.search_branching = cp.FIXED_SEARCH
        solver.parameters.cp_model_probing_level = 0
        solver.parameters.linearization_level = 0
        status = solver.solve(model)
        if status == cp.INFEASIBLE:
            return None
        if status == cp.MODEL_INVALID:
            raise PlanError(model.validate())
        if status != cp.OPTIMAL:
            raise Unresolved(f"joint period {ii}: {solver.status_name(status)}")
        choice = self.master.extract_choice(solver)
        picked = {t.name: t.alternatives[j] for t, j in zip(self.tasks, choice, strict=True)}
        times = {n: solver.value(s) * TICK for n, s in starts.items()}
        period = ii * TICK
        positions: dict[str, Position] = {}
        for n, time in times.items():
            last = max(
                (times[m] + picked[m].ps + d * period for m, d in self.users[n].items()),
                default=time + picked[n].ps,
            )
            positions[n] = Position(
                stage=time // period,
                offset=time % period,
                slots=max(1, (last - time + period - 1) // period),
            )
        return Solution(choice, Clock(ii=period, positions=positions))
