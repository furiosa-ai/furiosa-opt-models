from __future__ import annotations

from dataclasses import replace
from functools import reduce
from operator import or_
from typing import Protocol

from ...cost.duration import duration
from ...cost.fabric_profile import ENG_BIT, ItemProfile
from ...ir import work
from ...machine import MemoryContention
from ...structures.cycle import Clock, Cycle, Job
from .domain import ticks
from .pipeline import Pipeline

__all__ = ["periodic", "Scheduler"]


class Scheduler(Protocol):
    def schedule(self, cycle: Cycle) -> Clock | None: ...


def periodic(
    pipeline: Pipeline, clock: Clock | None, scheduler: Scheduler | None
) -> Pipeline | None:
    if not clock and (not scheduler or pipeline.trips == 1):
        return pipeline
    memory = pipeline.memory()
    if memory is None:
        return pipeline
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
        deps = dict.fromkeys(previous, 1) | {writers[n]: 0 for n in r.op.inputs if n in writers}
        locks = reduce(or_, (ItemProfile.of(item, machine).locks for item in r.items))
        for item in r.items:
            if isinstance(item, work.Link):
                locks |= ENG_BIT[item.channel]
        us = sum(
            duration(item, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
            for item in r.items
        )
        jobs[r.op.id] = Job(
            duration=max(1, ticks(us)),
            locks=locks,
            deps=deps,
            previous=previous,
            size=sum(p.dm for p in r.outputs),
        )
    fixed = memory.dm - sum(j.size for j in jobs.values())
    if not jobs:
        return pipeline
    cycle = Cycle(jobs=jobs, capacity=pipeline.limits.compiler.dm_limit(machine) - fixed)
    if clock:
        cycle.verify(clock)
    elif scheduler:
        clock = scheduler.schedule(cycle)
        if not clock:
            return None
    return replace(pipeline, clock=clock)
