from __future__ import annotations

from dataclasses import replace
from functools import reduce
from operator import or_
from typing import Protocol

from ...ir import work
from ...structures.cycle import Clock, Cycle, Job, Pool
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
        return pipeline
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
    cycle = Cycle(
        jobs=jobs,
        capacity=pipeline.limits.compiler.dm_limit(machine) - fixed,
        registers=tuple(registers),
    )
    if clock:
        cycle.verify(clock)
    elif scheduler:
        clock = scheduler.schedule(cycle)
        if not clock:
            return None
    return replace(pipeline, clock=clock)
