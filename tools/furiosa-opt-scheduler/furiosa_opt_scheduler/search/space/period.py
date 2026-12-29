from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from functools import reduce
from operator import or_
from typing import TYPE_CHECKING, NamedTuple

from ...ir import work
from ...structures.cycle import Clock, Cycle, Job, Pool
from .legality import Placement
from .pipeline import Pipeline

if TYPE_CHECKING:
    from .sequence import Rows

__all__ = ["Scheduled", "cycle_of", "dependencies", "replay"]


class Scheduled(NamedTuple):
    pipeline: Pipeline
    memory: work.Memory


def replay(base: Pipeline, groups: list[Rows], clock: Clock | None) -> Iterator[Scheduled]:
    def compatible(groups: list[Rows], assigned: dict[str, Placement]) -> Iterator[Rows]:
        if not groups:
            yield ()
            return
        for row in groups[0]:
            chosen = assigned.copy()
            if all(chosen.setdefault(p.tensor.id, p) == p for p in (*row.inputs, *row.outputs)):
                for rest in compatible(groups[1:], chosen):
                    yield (row, *rest)

    for choice in compatible(groups, {}):
        pipe = replace(base, rows=choice)
        if clock and (problem := cycle_of(pipe)):
            problem.verify(clock)
            pipe = replace(pipe, clock=clock)
        if memory := pipe.memory():
            yield Scheduled(pipe, memory)


class Inputs(NamedTuple):
    deps: dict[str, int]
    previous: tuple[str, ...]


def dependencies(pipeline: Pipeline) -> dict[str, Inputs] | None:
    rows = [r for r in pipeline.rows if r.op.phase == "body"]
    writers: dict[str, str] = {}
    for r in rows:
        if r.items:
            writers.update(dict.fromkeys(r.op.outputs, r.op.id))
        elif r.op.inputs[0] in writers:
            writers[r.op.outputs[0]] = writers[r.op.inputs[0]]
    result: dict[str, Inputs] = {}
    for r in rows:
        if not r.items:
            continue
        if any(n not in writers for n in r.op.carry.values()):
            return None
        previous = tuple(writers[n] for n in r.op.carry.values())
        deps = dict.fromkeys(previous, pipeline.tiles) | {
            writers[n]: 0 for n in r.op.inputs if n in writers
        }
        result[r.op.id] = Inputs(deps, previous)
    return result


def cycle_of(pipeline: Pipeline) -> Cycle | None:
    memory = pipeline.memory()
    if memory is None:
        return None
    machine = pipeline.limits.machine
    edges = dependencies(pipeline)
    if edges is None:
        return None
    rows = [r for r in pipeline.rows if r.op.id in edges]
    jobs = {
        r.op.id: Job(
            duration=sum(cmd.ps for cmd in r.commands),
            locks=reduce(or_, (cmd.locks for cmd in r.commands)),
            deps=edges[r.op.id].deps,
            previous=edges[r.op.id].previous,
            size=sum(p.dm for p in r.outputs),
        )
        for r in rows
    }
    if not jobs:
        return None
    copies = {r.op.id: pipeline.buffers(r.op) for r in rows}
    fixed = memory.dm - sum(j.size * copies[n] for n, j in jobs.items())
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
            reserved = sum(size * copies[n] for n, size in sizes.items())
            registers.append(Pool(sizes=sizes, capacity=free + reserved))
    return Cycle(
        jobs=jobs,
        capacity=pipeline.limits.compiler.dm_limit(machine) - fixed,
        registers=tuple(registers),
    )
