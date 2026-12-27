from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ortools.sat.python import cp_model as cp

from ...structures.cycle import Clock, Cycle, Job, Position
from .benders_master import MasterChoice, MasterModel
from .modulo import TICK, Unresolved, decide, enforce_if

__all__ = ["Alternative", "Joint", "Task", "Solution"]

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
        starts = {
            t.name: model.new_int_var(-(depth + 1) * self.upper, (depth + 1) * self.upper, "")
            for t in self.jobs
        }
        self.starts = starts
        self.origin = model.new_int_var(-(depth + 1) * self.upper, 0, "origin")
        if starts:
            anchor = next((t.name for t in self.jobs if any(t.deps.values())), next(iter(starts)))
            model.add(starts[anchor] == 0)
        prior = {u.name: u.deps for u in self.jobs}
        for t in self.jobs:
            model.add(starts[t.name] >= self.origin)
            model.add(starts[t.name] - self.origin < (depth + 1) * ii)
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
        self.minimum = 1
        self.bound = 1 << 61

    def exclude(self, choice: MasterChoice) -> bool:
        return self.master.add_nogood(choice)

    def solve(self, ceiling: int = 1 << 60, periods: int = 0) -> Solution | None:
        model = self.master.model
        if ceiling < self.bound:
            for load in self.loads:
                model.add(load < ceiling)
            self.bound = ceiling
        upper = min(self.upper, (ceiling - 1) // (periods * TICK)) if periods else self.upper
        if upper < self.minimum:
            return None
        model.add_linear_constraint(self.master.z_master, self.minimum, upper)
        solver = cp.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = 10
        status = solver.solve(model)
        if status == cp.INFEASIBLE:
            return None
        if status != cp.OPTIMAL:
            raise Unresolved(f"joint lower bound: {solver.status_name(status)} {model.validate()}")
        lower = max(self.minimum, solver.value(self.master.z_master))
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
        starts = self.starts
        ends = {n: s + self.duration[n] for n, s in starts.items()}
        spans: list[list[cp.IntervalVar]] = []
        demands: list[list[cp.LinearExpr]] = [[] for _ in self.capacity]
        stages: list[cp.IntVar] = []
        orders: list[cp.IntVar] = []
        slots: list[cp.IntVar] = []
        for name, row in self.rows.items():
            copies = model.new_constant(1)
            offset = model.new_constant(0)
            limit = 1
            if name in starts:
                stage = model.new_int_var(-self.depth - 1, self.depth, "")
                stages.append(stage)
                offset = model.new_int_var(0, ii - 1, "")
                model.add(starts[name] == stage * ii + offset)
                for other, prior in starts.items():
                    if other == name:
                        break
                    common = [
                        p for a, p in row if all(a.locks & b.locks for b, _ in self.rows[other])
                    ]
                    back = [
                        q for b, q in self.rows[other] if all(a.locks & b.locks for a, _ in row)
                    ]
                    if not common and not back:
                        continue
                    gap = model.new_int_var(-self.depth - 1, self.depth, "")
                    orders.append(gap)
                    delta = starts[name] - prior - gap * ii
                    left = model.add(delta >= self.duration[other])
                    right = model.add(delta <= ii - self.duration[name])
                    if len(common) != len(row):
                        active = model.new_bool_var("")
                        for pick in common + back:
                            model.add_implication(pick, active)
                        enforce_if(left, active)
                        enforce_if(right, active)
                users = self.users[name]
                limit = self.depth + 2 + max(users.values(), default=0)
                copies = model.new_int_var(1, limit, "")
                slots.append(copies)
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
        for group in self.locks:
            model.add_no_overlap([span for i in group for span in spans[i]])
        for terms, capacity in zip(demands, self.capacity, strict=True):
            if terms:
                model.add(sum(terms) <= capacity)
        ordered = sorted(
            self.rows.values(),
            key=lambda row: max(a.ticks for a, _ in row) - min(a.ticks for a, _ in row),
            reverse=True,
        )
        model.add_decision_strategy(
            [
                p
                for row in ordered
                if row[0][0].ticks != row[-1][0].ticks
                for _, p in sorted(row, key=lambda pair: pair[0].ticks)
            ],
            cp.CHOOSE_FIRST,
            cp.SELECT_MAX_VALUE,
        )
        model.add_decision_strategy(orders, cp.CHOOSE_MIN_DOMAIN_SIZE, cp.SELECT_MEDIAN_VALUE)
        model.add_decision_strategy(slots, cp.CHOOSE_FIRST, cp.SELECT_MIN_VALUE)
        model.add_decision_strategy(stages, cp.CHOOSE_FIRST, cp.SELECT_MEDIAN_VALUE)
        picks = [p for row in self.master.rows for p in row]
        model.add_decision_strategy(picks, cp.CHOOSE_FIRST, cp.SELECT_MAX_VALUE)
        model.add_decision_strategy(list(starts.values()), cp.CHOOSE_FIRST, cp.SELECT_MIN_VALUE)
        if not decide(model, solver, any(t.previous for t in self.jobs)):
            return None
        choice = self.master.extract_choice(solver)
        picked = {t.name: t.alternatives[j] for t, j in zip(self.tasks, choice, strict=True)}
        earliest = min((solver.value(s) for s in starts.values()), default=0)
        times = {n: (solver.value(s) - earliest) * TICK for n, s in starts.items()}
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
