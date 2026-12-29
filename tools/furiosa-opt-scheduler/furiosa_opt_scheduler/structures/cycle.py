from __future__ import annotations

from functools import cached_property
from itertools import pairwise
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

__all__ = ["Clock", "Cycle", "Job", "Position", "PlanError", "Pool"]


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


class Pool(StrictModel):
    sizes: dict[str, NonNegativeInt]
    capacity: NonNegativeInt

    def fits(self, copies: dict[str, int]) -> bool:
        return sum(size * copies[n] for n, size in self.sizes.items()) <= self.capacity


class Cycle(StrictModel):
    jobs: dict[str, Job] = Field(min_length=1)
    capacity: NonNegativeInt
    depth: NonNegativeInt = 3
    registers: tuple[Pool, ...] = ()

    @cached_property
    def pools(self) -> tuple[Pool, ...]:
        dm = Pool(sizes={n: j.size for n, j in self.jobs.items() if j.size}, capacity=self.capacity)
        return (dm, *self.registers)

    @cached_property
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

    @cached_property
    def forks(self) -> dict[str, dict[str, int]]:
        bounds: dict[str, dict[str, int]] = {n: {} for n in self.jobs}
        for n, job in self.jobs.items():
            for group in self.cliques if len(job.deps) > 1 else ():
                parents = [p for p in job.deps if p in group and not job.deps[p]]
                if len(parents) < 2:
                    continue
                for src in self.jobs[parents[0]].deps:
                    if all(self.jobs[p].deps.get(src) == 0 for p in parents):
                        duration = self.jobs[src].duration + sum(
                            self.jobs[p].duration for p in parents
                        )
                        bounds[n][src] = max(bounds[n].get(src, 0), duration)
        return bounds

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
                    for src, duration in self.forks[n].items():
                        if times[src] + duration > times[n]:
                            times[n] = times[src] + duration
                            changed = True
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

    def distances(self, ii: int) -> dict[str, dict[str, int]] | None:
        """Minimum start separations, including resource-serialized forks that rejoin."""
        paths = {n: {n: 0} for n in self.jobs}
        limits: dict[str, int] = {}
        for pool in self.pools:
            spare = pool.capacity - sum(pool.sizes.values())
            for name, size in pool.sizes.items():
                if size:
                    count = 1 + spare // size
                    limits[name] = min(limits.get(name, count), count)
        for n, job in self.jobs.items():
            for src, d in job.deps.items():
                paths[src][n] = max(paths[src].get(n, -d * ii), self.jobs[src].duration - d * ii)
                if src in limits:
                    distance = max(d, int(src in job.previous))
                    bound = job.duration - (limits[src] - distance) * ii
                    paths[n][src] = max(paths[n].get(src, bound), bound)
            for src, duration in self.forks[n].items():
                paths[src][n] = max(paths[src].get(n, 0), duration)
        while True:
            for mid, suffix in paths.items():
                for prefix in paths.values():
                    if mid not in prefix:
                        continue
                    for dst, delay in suffix.items():
                        value = prefix[mid] + delay
                        if value > prefix.get(dst, value - 1):
                            prefix[dst] = value
                if suffix[mid] > 0:
                    return None
            changed = False
            for src, reachable in paths.items():
                for dst, delay in reachable.items():
                    if src == dst or not self.jobs[src].locks & self.jobs[dst].locks:
                        continue
                    # The start must fall in a gap between consecutive copies of src.
                    period, offset = divmod(delay, ii)
                    period += int(offset + self.jobs[dst].duration > ii)
                    bound = period * ii + self.jobs[src].duration
                    if bound > delay:
                        reachable[dst] = bound
                        changed = True
            if not changed:
                return paths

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
        if not all(pool.fits({n: p.slots for n, p in pos.items()}) for pool in self.pools):
            raise PlanError("cyclic allocation exceeds capacity")
