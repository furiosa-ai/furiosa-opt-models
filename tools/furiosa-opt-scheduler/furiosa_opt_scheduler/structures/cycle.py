from __future__ import annotations

from itertools import pairwise
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

__all__ = ["Clock", "Cycle", "Job", "Position", "PlanError"]


class PlanError(ValueError):
    pass


class StrictModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid", strict=True)


class Job(StrictModel):
    duration: PositiveInt
    locks: PositiveInt
    deps: dict[str, NonNegativeInt] = Field(default_factory=dict)
    previous: tuple[str, ...] = ()
    size: NonNegativeInt = 0

    def engines(self) -> list[int]:
        return [bit for bit in range(self.locks.bit_length()) if self.locks & (1 << bit)]


class Position(StrictModel):
    stage: NonNegativeInt
    offset: NonNegativeInt
    slots: PositiveInt

    def start(self, ii: int) -> int:
        return self.stage * ii + self.offset


class Clock(StrictModel):
    ii: PositiveInt
    positions: dict[str, Position]


class Cycle(StrictModel):
    jobs: dict[str, Job] = Field(min_length=1)
    capacity: NonNegativeInt
    depth: NonNegativeInt = 3

    @property
    def cliques(self) -> list[frozenset[str]]:
        conflicts = {
            n: {m for m, k in self.jobs.items() if m != n and j.locks & k.locks}
            for n, j in self.jobs.items()
        }
        groups: list[frozenset[str]] = []

        def extend(chosen: frozenset[str], candidates: set[str], visited: set[str]) -> None:
            if not candidates and not visited:
                groups.append(chosen)
                return
            pivot = max(candidates | visited, key=lambda n: (len(conflicts[n] & candidates), n))
            for n in sorted(candidates - conflicts[pivot]):
                extend(chosen | {n}, candidates & conflicts[n], visited & conflicts[n])
                candidates.remove(n)
                visited.add(n)

        extend(frozenset(), set(self.jobs), set())
        return groups

    @property
    def minimum(self) -> int:
        lo = max(sum(self.jobs[n].duration for n in sorted(group)) for group in self.cliques)
        hi = sum(j.duration for j in self.jobs.values())
        # A positive cycle in the distance-adjusted precedence graph rules out this period.
        while lo <= hi:
            ii = (lo + hi) // 2
            times = dict.fromkeys(self.jobs, 0)
            changed = False
            for _ in self.jobs:
                changed = False
                for n, job in self.jobs.items():
                    for src, d in job.deps.items():
                        end = times[src] + self.jobs[src].duration - d * ii
                        if end > times[n]:
                            times[n] = end
                            changed = True
                if not changed:
                    break
            if changed:
                lo = ii + 1
            else:
                hi = ii - 1
        return lo

    def verify(self, clock: Clock) -> None:
        ii, pos = clock.ii, clock.positions
        if ii < 1 or self.jobs.keys() != pos.keys():
            raise PlanError("invalid periodic domain")
        starts = {n: p.start(ii) for n, p in pos.items()}
        ends = {n: starts[n] + j.duration for n, j in self.jobs.items()}
        last = ends.copy()
        occupied: dict[int, list[tuple[int, int]]] = {}
        for n, job in self.jobs.items():
            p = pos[n]
            if not 0 <= p.offset < ii or not 0 <= p.stage <= self.depth:
                raise PlanError(f"{n}: outside cyclic clock")
            for src, d in job.deps.items():
                if ends[src] > starts[n] + d * ii:
                    raise PlanError(f"{n}: input not ready")
                last[src] = max(last[src], ends[n] + max(d, int(src in job.previous)) * ii)
            for bit in job.engines():
                stop = p.offset + job.duration
                spans = occupied.setdefault(bit, [])
                spans.append((p.offset, min(stop, ii)))
                if stop > ii:
                    spans.append((0, stop - ii))
        for spans in occupied.values():
            if any(a[1] > b[0] for a, b in pairwise(sorted(spans))):
                raise PlanError("cyclic engine overlap")
        if any(p.slots != (last[n] - starts[n] + ii - 1) // ii for n, p in pos.items()):
            raise PlanError("invalid cyclic lifetime")
        if sum(self.jobs[n].size * p.slots for n, p in pos.items()) > self.capacity:
            raise PlanError("cyclic allocation exceeds capacity")
