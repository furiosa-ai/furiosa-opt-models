from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ortools.sat.python import cp_model as cp

from ...structures.cycle import Clock, Cycle, Job, PlanError, Position
from .benders_master import MasterChoice, MasterModel
from .launch import Launch
from .modulo import TICK, Unresolved, configure_solver, enforce_if

__all__ = ["Alternative", "Joint", "Task", "Solution"]

Sizes = tuple[int, ...]


class Alternative(NamedTuple):
    ps: int
    locks: int
    bindings: dict[str, int]
    sizes: Sizes = ()
    fixed: Sizes = ()
    service: Sizes = ()
    before: int = 0
    after: int = 0
    endpoints: Sizes = ()

    @property
    def ticks(self) -> int:
        return (self.ps + TICK - 1) // TICK


@dataclass(frozen=True, slots=True)
class Task:
    name: str
    alternatives: list[Alternative]
    deps: dict[str, int]
    previous: tuple[str, ...] = ()
    tail: tuple[str, ...] = ()


class Solution(NamedTuple):
    choice: MasterChoice
    clock: Clock
    lower_ps: int


class Joint:
    def __init__(
        self, tasks: list[Task], capacity: Sizes, depth: int = 3, *, launch: Launch | None = None
    ):
        self.tasks = tasks
        self.capacity = capacity
        self.depth = depth
        domains = [t.alternatives for t in tasks]
        self.upper = sum(max(a.ticks for a in group) for group in domains) or 1
        self.master = MasterModel.build(tuple(tuple(a.ticks for a in g) for g in domains))
        self.master.couple(tuple(tuple(a.bindings for a in g) for g in domains))
        model = self.master.model
        ii = self.ii = model.new_int_var(1, self.upper, "period")
        model.add(ii == self.master.z_master)
        self.rows = {
            t.name: list(zip(t.alternatives, row, strict=True))
            for t, row in zip(tasks, self.master.rows, strict=True)
        }
        self.jobs = [t for t in tasks if any(a.ps for a in t.alternatives)]
        self.duration: dict[str, cp.IntVar] = {}
        for n, row in self.rows.items():
            lengths = [a.ticks for a, _ in row]
            duration = model.new_int_var(min(lengths), max(lengths), "")
            self.duration[n] = duration
            for a, p in row:
                enforce_if(model.add(duration == a.ticks), p)
        self.users = {
            t.name: {
                u.name: max(u.deps[t.name], int(t.name in u.previous))
                for u in self.jobs
                if t.name in u.deps
            }
            for t in self.jobs
        }
        alternatives = [pair for row in self.rows.values() for pair in row]
        jobs = {
            str(i): Job(duration=a.ticks, locks=a.locks)
            for i, (a, _) in enumerate(alternatives)
            if a.ps
        }
        resources = Cycle(jobs=jobs, capacity=0).cliques if jobs else []
        self.locks = [sorted(map(int, g)) for g in resources]
        for group in self.locks:
            model.add(sum(alternatives[i][0].ticks * alternatives[i][1] for i in group) <= ii)
        starts = {t.name: model.new_int_var(0, (depth + 1) * self.upper, t.name) for t in self.jobs}
        self.starts = starts
        owners = [t.name for t in tasks for _ in t.alternatives]
        self.releases: list[cp.IntVar] = []
        for group in self.locks:
            first = model.new_int_var(0, (depth + 1) * self.upper, "release")
            model.add_min_equality(first, [starts[n] for n in {owners[i] for i in group}])
            self.releases.append(first)
        if starts:
            model.add_min_equality(0, list(starts.values()))
        prior = {u.name: u.deps for u in self.jobs}
        for t in self.jobs:
            model.add(starts[t.name] < (depth + 1) * ii)
            for src, distance in t.deps.items():
                model.add(starts[src] + self.duration[src] <= starts[t.name] + distance * ii)
            parents = [n for n, d in t.deps.items() if not d]
            for i, a in enumerate(parents):
                for b in parents[:i]:
                    if all(x.locks & y.locks for x, _ in self.rows[a] for y, _ in self.rows[b]):
                        for src in prior[a].keys() & prior[b].keys():
                            if not prior[a][src] and not prior[b][src]:
                                length = self.duration[src] + self.duration[a] + self.duration[b]
                                model.add(starts[src] + length <= starts[t.name])
        self.loads = [
            sum(p * a.service[k] for a, p in alternatives)
            for k in range(len(alternatives[0][0].service))
        ]
        self.orders: dict[tuple[str, str, int], cp.IntVar] = {}
        self.constrain()
        self.cost = launch.objective(self) if launch else None
        self.overlap = launch.overlap(self) if launch else 0
        if self.cost is not None:
            model.minimize(self.cost)
        self.bound = 1 << 61

    def exclude(self, result: Solution) -> bool:
        """Visit one clock per binding, not every replay-distinct issue order."""
        return self.master.add_nogood(result.choice)

    def solve(self, ceiling: int | None = None) -> Solution | None:
        """Continue at the current ceiling or tighten it; relaxation requires a fresh model."""
        model = self.master.model
        if ceiling is not None and ceiling > self.bound:
            raise PlanError("cannot relax a joint ceiling; start a new search")
        if ceiling is not None and ceiling < self.bound:
            for load in self.loads:
                model.add(load < ceiling)
            if self.cost is not None:
                model.add(self.cost - self.overlap < ceiling)
            self.bound = ceiling
        solver = configure_solver(len(self.tasks), float("inf"))
        status = solver.solve(model)
        if status == cp.INFEASIBLE:
            return None
        if status != cp.OPTIMAL:
            raise Unresolved(f"joint lower bound: {solver.status_name(status)} {model.validate()}")
        choice = self.master.extract_choice(solver)
        lower = 0
        if self.cost is not None:
            lower = solver.value(self.cost)
            fixed = model.clone()
            fixed.add(self.cost == lower)
            fixed.add(self.ii == solver.value(self.ii))
            fixed.minimize(sum(self.starts.values()))
            for lit in self.master.decision_lits(choice):
                fixed.add(lit == 1)
            # The first optimum starts the search, so only its bound remains to be proved.
            for var in (*self.starts.values(), *self.duration.values()):
                fixed.add_hint(var, solver.value(var))
            tie = configure_solver(1, float("inf"))
            # The sum of starts is a linear objective, so cuts close its bound.
            tie.parameters.linearization_level = 2
            if tie.solve(fixed) != cp.OPTIMAL:
                raise Unresolved("joint issue delay")
            solver = tie
        picked = {t.name: t.alternatives[j] for t, j in zip(self.tasks, choice, strict=True)}
        times = {n: solver.value(s) * TICK for n, s in self.starts.items()}
        period = solver.value(self.ii) * TICK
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
        return Solution(choice, Clock(ii=period, positions=positions), lower)

    def constrain(self) -> None:
        model, ii = self.master.model, self.ii
        starts = self.starts
        ends = {n: s + self.duration[n] for n, s in starts.items()}
        demands: list[list[cp.LinearExpr]] = [[] for _ in self.capacity]
        for name, row in self.rows.items():
            copies = model.new_constant(1)
            limit = 1
            if name in starts:
                for other in starts:
                    if name == other:
                        break
                    conflicts = [
                        (p, q) for a, p in row for b, q in self.rows[other] if a.locks & b.locks
                    ]
                    if not conflicts:
                        continue
                    active = model.new_bool_var("")
                    if len(conflicts) == len(row) * len(self.rows[other]):
                        model.add(active == 1)
                    else:
                        for p, q in conflicts:
                            model.add_bool_or([p.negated(), q.negated(), active])
                    for k in range(-self.depth - 1, self.depth + 2):
                        order = model.new_bool_var("")
                        self.orders[name, other, k] = order
                        left = model.add(ends[name] <= starts[other] + k * ii)
                        right = model.add(ends[other] + k * ii <= starts[name])
                        enforce_if(left, active)
                        enforce_if(left, order)
                        enforce_if(right, active)
                        enforce_if(right, order.negated())
                users = self.users[name]
                limit = self.depth + 2 + max(users.values(), default=0)
                if users and any(any(a.sizes) for a, _ in row):
                    copies = model.new_int_var(1, limit, "")
                    for k in range(1, limit):
                        fits = model.new_bool_var("")
                        enforce_if(model.add(copies > k), fits.negated())
                        for dst, distance in users.items():
                            enforce_if(
                                model.add(ends[dst] <= starts[name] + (k - distance) * ii), fits
                            )
            for a, pick in row:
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
        for terms, capacity in zip(demands, self.capacity, strict=True):
            if terms:
                model.add(sum(terms) <= capacity)
