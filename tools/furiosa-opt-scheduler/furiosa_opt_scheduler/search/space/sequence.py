from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import reduce
from itertools import groupby
from operator import or_
from typing import NamedTuple, assert_never

from ...ir.plan import Kind, Layout
from ...ir.work import MemorySpace as Mem
from ...optimization.csp.joint_modulo import Alternative, Joint, Task
from ...optimization.csp.launch import Launch
from ...structures.cycle import Clock, Position
from .cache import ChoiceKey, PlanKey, Prepared
from .legality import Placement
from .period import Scheduled, cycle_of, dependencies
from .pipeline import Pipeline
from .resources import Candidate, Demand

__all__ = ["Frontier", "Binding", "Rows", "Policy"]
Rows = tuple[Candidate, ...]


class Binding(NamedTuple):
    memory: Mem
    space: Layout


class Storage(NamedTuple):
    dm: int
    local: int
    trf: int
    vrf: int

    @classmethod
    def of(cls, places: list[Placement]) -> Storage:
        return cls(
            sum(p.dm for p in places),
            *(
                sum(p.per_slice for p in places if p.memory == space)
                for space in (Mem.DM, Mem.TRF, Mem.VRF)
            ),
        )


class Policy(Enum):
    JOINT = auto()
    CANONICAL = auto()
    EARLIEST = auto()

    def greedy(self, base: Pipeline, groups: list[Rows]) -> bool:
        match self:
            case Policy.EARLIEST:
                return base.uniform(groups) and not any(r.op.carry for r in base.rows)
            case Policy.JOINT | Policy.CANONICAL:
                return False
        assert_never(self)

    def enumerate_bindings(self) -> bool:
        match self:
            case Policy.CANONICAL | Policy.EARLIEST:
                return False
            case Policy.JOINT:
                return True
        assert_never(self)


@dataclass(slots=True)
class Frontier:
    counts: Counter[str] = field(default_factory=Counter)
    policy: Policy = Policy.JOINT
    choices: dict[ChoiceKey, tuple[Candidate, ...]] = field(default_factory=dict)
    prepared: dict[PlanKey, Prepared | None] = field(default_factory=dict)

    def sequences(self, groups: list[Rows]) -> Iterator[Rows]:
        labels: dict[str, dict[Binding, int]] = {}
        tasks: list[Task] = []
        for group in groups:
            options: list[Alternative] = []
            for row in group:
                indices: dict[str, int] = {}
                for p in (*row.inputs, *row.outputs):
                    domain = labels.setdefault(p.tensor.id, {})
                    indices[p.tensor.id] = domain.setdefault(
                        Binding(p.memory, p.space), len(domain)
                    )
                options.append(Alternative(0, 0, indices))
            tasks.append(Task(group[0].op.id, options, {}))
        joint = Joint(tasks, ())
        while result := joint.solve():
            yield tuple(g[i] for g, i in zip(groups, result.choice, strict=True))
            if not joint.exclude(result):
                break

    def schedules(
        self, base: Pipeline, groups: list[Rows], demand: Demand, ceiling: Callable[[], int] | None
    ) -> Iterator[Scheduled]:
        limits = base.limits
        if base.uniform(groups) and base.memory() is None:
            return
        machine = limits.machine
        sram = machine.chip.cluster.pe.sram
        # Resident registers and one command's fill share the register file.
        held: dict[str, int] = {}
        for group in groups:
            for p in (p for r in group for p in (*r.inputs, *r.outputs) if p.memory == Mem.TRF):
                held[p.tensor.id] = min(p.per_slice, held.get(p.tensor.id, p.per_slice))
        room = sram.trf - sum(held.values())
        groups = [tuple(r for r in group if base.scratch(r) <= room) for group in groups]
        if not all(groups):
            return
        scratch = max(min(base.scratch(r) for r in group) for group in groups)
        capacity = Storage(
            limits.compiler.dm_limit(machine),
            limits.compiler.slice_dm_limit(machine),
            sram.trf - scratch,
            sram.vrf_usable,
        )
        labels: dict[str, dict[Binding, int]] = {}
        edges = dependencies(base) if base.trips > 1 else {}
        if edges is None:
            return
        if self.policy.greedy(base, groups):
            ready: dict[str, int] = {}
            free: dict[int, int] = {}
            starts: dict[str, int] = {}
            chosen: list[Candidate] = []
            for group in groups:
                op = group[0].op
                release = max((ready.get(n, 0) for n in op.inputs), default=0)

                def finish(row: Candidate, release: int = release) -> int:
                    locks = reduce(or_, (cmd.locks for cmd in row.commands), 0)
                    start = max([release, *(v for k, v in free.items() if k & locks)])
                    return start + sum(c.ps for c in row.commands)

                row = min(group, key=finish)
                chosen.append(row)
                if op.phase != "body":
                    continue
                end = finish(row)
                ready.update(dict.fromkeys(op.outputs, end))
                if row.items:
                    starts[op.id] = end - sum(c.ps for c in row.commands)
                    free[reduce(or_, (cmd.locks for cmd in row.commands))] = end
            pipe = replace(base, rows=tuple(chosen))
            if edges and (cycle := cycle_of(pipe)):
                ends = {n: t + cycle.jobs[n].duration for n, t in starts.items()}
                # Translating by the widest lock span separates every pair of conflicting trips.
                span = max(
                    max(ends[n] for n in group) - min(starts[n] for n in group)
                    for group in cycle.cliques
                )
                span = max(span, max(starts.values()) // (cycle.depth + 1) + 1)
                last = ends.copy()
                for name, job in cycle.jobs.items():
                    for dep in job.deps:
                        last[dep] = max(last[dep], ends[name])
                for period in (span, max(ends.values())):
                    slots = {n: (last[n] - t + period - 1) // period for n, t in starts.items()}
                    if not all(pool.fits(slots) for pool in cycle.pools):
                        continue
                    clock = Clock(
                        ii=period,
                        positions={
                            n: Position(stage=t // period, offset=t % period, slots=slots[n])
                            for n, t in starts.items()
                        },
                    )
                    cycle.verify(clock)
                    pipe = replace(pipe, clock=clock)
                    if pipe.memory():
                        break
            if memory := pipe.memory():
                yield Scheduled(pipe, memory)
                return
        if edges:
            # Packet runs share an engine binding. Prefer the least solo service before replay.
            groups = [
                tuple(
                    min(runs, key=lambda r: sum(c.ps for c in r.commands))
                    for _, runs in groupby(
                        group,
                        lambda r: (r.inputs, r.outputs, r.op.method, r.op.routes, r.op.sequence),
                    )
                )
                for group in groups
            ]
        owned = {n for row in base.rows for n in row.op.outputs}
        producers: dict[str, str] = {}
        tasks: list[Task] = []
        for group in groups:
            op = group[0].op
            edge = edges.get(op.id)
            options: list[Alternative] = []
            for row in group:
                indices: dict[str, int] = {}
                for p in (*row.inputs, *row.outputs):
                    name = p.tensor.id
                    domain = labels.setdefault(name, {})
                    indices[name] = domain.setdefault(Binding(p.memory, p.space), len(domain))
                copies = 1 if edge else base.buffers(row.op)
                sizes = Storage.of(list(row.outputs) * copies if op.kind != Kind.VIEW else [])
                external = {p.tensor.id: p for p in row.inputs if p.tensor.id not in owned}
                fixed = Storage.of(list(external.values()))
                repeat = demand.trips if op.phase == "body" else 1
                service = demand.services.get(row.items, ())
                options.append(
                    Alternative(
                        sum(s.ps for s in row.commands) if edge else 0,
                        reduce(or_, (s.locks for s in row.commands), 0)
                        if edge or (op.phase == "after" and len(row.commands) == 1)
                        else 0,
                        indices,
                        sizes,
                        fixed,
                        tuple(int(v * repeat * demand.outer * 1e6) for v in service),
                        sum(s.ps for s in row.commands) if op.phase == "before" else 0,
                        sum(s.ps for s in row.commands) if op.phase == "after" else 0,
                        (sum(s.lower for s in row.commands), sum(s.upper for s in row.commands)),
                    )
                )
            owned.update(op.inputs)
            tail = tuple(producers[n] for n in op.inputs if n in producers)
            tasks.append(
                Task(op.id, options, edge.deps if edge else {}, edge.previous if edge else (), tail)
            )
            if edge or (op.phase == "after" and group[0].items and tail):
                producers.update(dict.fromkeys(op.outputs, op.id))
            elif op.kind == Kind.VIEW and tail:
                producers.update(dict.fromkeys(op.outputs, tail[0]))
        launch = Launch(base.trips, demand.outer, demand.boundary) if edges else None
        joint = Joint(tasks, capacity, launch=launch)
        self.counts["models"] += 1
        while result := joint.solve(ceiling() if ceiling else 1 << 60):
            rows = tuple(g[i] for g, i in zip(groups, result.choice, strict=True))
            pipe = replace(base, rows=rows, clock=result.clock if edges else None)
            if memory := pipe.memory():
                if edges and (cycle := cycle_of(pipe)):
                    cycle.verify(result.clock)
                    self.counts["cycles"] += 1
                yield Scheduled(pipe, memory)
                if not self.policy.enumerate_bindings():
                    return
                if ceiling and result.lower_ps - joint.overlap >= ceiling():
                    self.counts["closed"] += 1
                    return
            if not joint.exclude(result):
                break
            self.counts["cuts"] += 1
