from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from os import cpu_count
from typing import NamedTuple, TypeVar

from ...cost.fabric_profile import BIT_SWITCH, ENG_BIT
from ...ir.plan import Kind, Layout
from ...ir.work import Engine, MemorySpace
from ...optimization.csp.modulo import Infeasible, schedule
from ...structures.cycle import Clock, Cycle
from .resources import Candidate

__all__ = ["Frontier", "Binding"]
Rows = tuple[Candidate, ...]
T = TypeVar("T")
U = TypeVar("U")


class Binding(NamedTuple):
    memory: MemorySpace
    space: Layout


class Ready(NamedTuple):
    main: int = 0
    sub: int = 0
    tdma: int = 0
    pdma: int = 0
    switch: int = 0


ENGINES = Ready(
    ENG_BIT[Engine.MAIN],
    ENG_BIT[Engine.SUB],
    ENG_BIT[Engine.TDMA],
    ENG_BIT[Engine.PDMA],
    BIT_SWITCH,
)


class Prefix(NamedTuple):
    live: dict[str, Binding]
    rows: Rows
    engine_ready: Ready
    peak_dm: int
    completion: dict[str, int]

    def extend(self, row: Candidate, future: Counter[str]) -> Prefix | None:
        live = self.live.copy()
        for p in (*row.inputs, *row.outputs):
            binding = Binding(p.memory, p.space)
            if live.setdefault(p.tensor.id, binding) != binding:
                return None
        ready = self.engine_ready
        end = max(self.completion.get(n, 0) for n in row.op.inputs)
        for command in row.commands:
            used = [i for i, bit in enumerate(ENGINES) if command.locks & bit]
            end = max([end, *(ready[i] for i in used)]) + command.ps
            ready = Ready(*(end if i in used else t for i, t in enumerate(ready)))
        done = self.completion | dict.fromkeys(row.op.outputs, end)
        allocated = sum(p.dm for p in row.outputs if row.op.kind != Kind.VIEW)
        allocated += sum(p.dm for p in row.inputs if p.tensor.id not in self.live)
        peak = self.peak_dm + allocated
        return Prefix(
            {n: b for n, b in live.items() if future[n]}, (*self.rows, row), ready, peak, done
        )


@dataclass(slots=True)
class Frontier:
    counts: Counter[str] = field(default_factory=Counter)
    clocks: dict[str, Clock | None] = field(default_factory=dict)

    pool: ProcessPoolExecutor | None = field(default=None, init=False, repr=False)

    def evaluate(self, fn: Callable[[T], U], batch: Sequence[T]) -> Iterator[U]:
        if len(batch) >= 64 and not self.pool:
            self.pool = ProcessPoolExecutor(
                max_workers=min(16, cpu_count() or 1), mp_context=get_context("forkserver")
            )
        if self.pool and len(batch) >= 8:
            return self.pool.map(fn, batch, chunksize=8)
        return map(fn, batch)

    @staticmethod
    def decide(cycle: Cycle) -> Clock | None:
        try:
            return schedule(cycle, tick=500)
        except Infeasible:
            return None

    def schedule(self, cycle: Cycle) -> Clock | None:
        return next(self.solve(iter([cycle])))

    def solve(self, cycles: Iterator[Cycle]) -> Iterator[Clock | None]:
        entries = [(c.model_dump_json(), c) for c in cycles]
        missing = {k: c for k, c in entries if k not in self.clocks}
        results = self.evaluate(self.decide, list(missing.values()))
        for key, result in zip(missing, results, strict=True):
            self.clocks[key] = result
            self.counts["cycles"] += 1
            if result is None:
                self.counts["infeasible"] += 1
        for key, _ in entries:
            yield self.clocks[key]

    def sequences(self, groups: list[Rows]) -> Iterator[Rows]:
        future = Counter(n for g in groups for n in g[0].op.inputs)
        states = [Prefix({}, (), Ready(), 0, {})]
        for group in groups:
            future.subtract(group[0].op.inputs)
            states = [
                state for prefix in states for row in group if (state := prefix.extend(row, future))
            ]
            self.counts["states"] += len(states)
        # Later trips can overlap dead producers, so clocks rank histories but never erase them.
        states.sort(key=lambda s: (max(s.engine_ready), s.engine_ready, s.peak_dm))
        for state in states:
            yield state.rows
