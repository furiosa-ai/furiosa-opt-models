from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import reduce
from itertools import islice
from operator import or_
from typing import TYPE_CHECKING, NamedTuple

from ...ir import mapping as mp
from ...ir import work
from ...structures.cycle import Clock, Cycle, Job, Pool
from .domain import Timing
from .pipeline import Pipeline
from .resources import Demand, Resources

if TYPE_CHECKING:
    from .sequence import Frontier
    from .tiles import Replay

__all__ = ["schedules", "price_batches"]

Costs = list[tuple[Timing, Resources]]
Key = tuple[work.Memory, tuple[tuple[mp.Mapping | None, tuple[work.Item, ...]], ...]]


def price_batches(
    runs: Iterator[Replay], scheduler: Frontier | None, prices: dict[Key, Costs]
) -> Iterator[tuple[Replay, Costs]]:
    batch = 1
    while chunk := list(islice(runs, batch)):
        if scheduler:
            costs = scheduler.evaluate(type(chunk[0]).costs, chunk)
            yield from zip(chunk, costs, strict=True)
            batch = min(2048, batch * 8)
        else:
            for run in chunk:
                key = run.memory, tuple((r.op.sequence, r.items) for r in run.pipeline.rows)
                if key not in prices:
                    prices[key] = run.costs()
                yield run, prices[key]


class Scheduled(NamedTuple):
    pipeline: Pipeline
    memory: work.Memory


def schedules(
    pipes: Iterator[Pipeline],
    clock: Clock | None,
    scheduler: Frontier | None,
    demand: Demand,
    ceiling: Callable[[], int] | None,
) -> Iterator[Scheduled]:
    pending: list[Pipeline] = []

    def flush() -> Iterator[Scheduled]:
        assert scheduler
        problems: list[Cycle] = []
        active: list[Pipeline] = []
        for pipe in pending:
            problem = cycle_of(pipe)
            if not problem:
                if memory := pipe.memory():
                    yield Scheduled(pipe, memory)
                continue
            if (
                ceiling
                and all(r.op.phase == "body" for r in pipe.rows)
                and problem.minimum * (pipe.trips - 1) * demand.outer >= ceiling()
            ):
                continue
            problems.append(problem)
            active.append(pipe)
        for pipe, result in zip(active, scheduler.solve(iter(problems)), strict=True):
            if result:
                pipeline = replace(pipe, clock=result)
                if memory := pipeline.memory():
                    yield Scheduled(pipeline, memory)
        pending.clear()

    batch = 1
    for pipe in pipes:
        if ceiling and demand.bound((r,) for r in pipe.rows) >= ceiling():
            continue
        if clock or not scheduler or pipe.trips == 1:
            if clock and (problem := cycle_of(pipe)):
                problem.verify(clock)
                pipe = replace(pipe, clock=clock)
            if memory := pipe.memory():
                yield Scheduled(pipe, memory)
            continue
        pending.append(pipe)
        if len(pending) >= batch:
            yield from flush()
            batch = min(2048, batch * 8)
    if pending:
        yield from flush()


def cycle_of(pipeline: Pipeline) -> Cycle | None:
    memory = pipeline.memory()
    if memory is None:
        return None
    machine = pipeline.limits.machine
    rows = [r for r in pipeline.rows if r.op.phase == "body"]
    writers: dict[str, str] = {}
    for r in rows:
        if r.items:
            writers.update(dict.fromkeys(r.op.outputs, r.op.id))
        elif r.op.inputs[0] in writers:
            writers[r.op.outputs[0]] = writers[r.op.inputs[0]]
    jobs: dict[str, Job] = {}
    for r in rows:
        if not r.items:
            continue
        previous = tuple(writers[n] for n in r.op.carry.values())
        deps = dict.fromkeys(previous, pipeline.tiles) | {
            writers[n]: 0 for n in r.op.inputs if n in writers
        }
        jobs[r.op.id] = Job(
            duration=sum(cmd.ps for cmd in r.commands),
            locks=reduce(or_, (cmd.locks for cmd in r.commands)),
            deps=deps,
            previous=previous,
            size=sum(p.dm for p in r.outputs),
        )
    fixed = memory.dm - sum(j.size for j in jobs.values())
    if not jobs:
        return None
    sram = machine.chip.cluster.pe.sram
    registers: list[Pool] = []
    for space, free in (
        (work.MemorySpace.TRF, sram.trf - memory.trf),
        (work.MemorySpace.VRF, sram.vrf_usable - memory.vrf),
    ):
        sizes = {
            r.op.id: sum(p.per_slice for p in r.outputs if p.memory == space)
            for r in rows
            if r.items and any(p.memory == space for p in r.outputs)
        }
        if sizes:
            registers.append(Pool(sizes=sizes, capacity=free + sum(sizes.values())))
    return Cycle(
        jobs=jobs,
        capacity=pipeline.limits.compiler.dm_limit(machine) - fixed,
        registers=tuple(registers),
    )
