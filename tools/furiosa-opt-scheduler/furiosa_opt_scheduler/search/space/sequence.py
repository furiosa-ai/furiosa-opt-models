from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

from ...cost.fabric_profile import BIT_SWITCH, ENG_BIT
from ...ir.plan import Kind, Layout
from ...ir.work import Engine, MemorySpace
from ...optimization.csp.modulo import Infeasible, Unresolved, schedule
from ...structures.cycle import Clock, Cycle
from .resources import Candidate
from .tiles import Rows

__all__ = ["Frontier", "Binding"]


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

    def dominates(self, other: Prefix) -> bool:
        return self.peak_dm <= other.peak_dm and all(
            a <= b for a, b in zip(self.engine_ready, other.engine_ready, strict=True)
        )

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

    def schedule(self, cycle: Cycle) -> Clock | None:
        key = cycle.model_dump_json()
        if key not in self.clocks:
            try:
                self.clocks[key] = schedule(cycle, tick=500)
            except Infeasible:
                self.counts["infeasible"] += 1
                self.clocks[key] = None
            except Unresolved:
                self.counts["unresolved"] += 1
                self.clocks[key] = None
            self.counts["cycles"] += 1
        return self.clocks[key]

    def sequences(self, groups: list[Rows]) -> Iterator[Rows]:
        future = Counter(n for g in groups for n in g[0].op.inputs)
        states = [Prefix({}, (), Ready(), 0, {})]
        for group in groups:
            future.subtract(group[0].op.inputs)
            following: dict[frozenset[tuple[str, Binding]], list[Prefix]] = {}
            for prefix in states:
                for row in group:
                    state = prefix.extend(row, future)
                    if not state:
                        continue
                    peers = following.setdefault(frozenset(state.live.items()), [])
                    if any(s.dominates(state) for s in peers):
                        self.counts["dominated"] += 1
                        continue
                    kept = [s for s in peers if not state.dominates(s)]
                    self.counts["dominated"] += len(peers) - len(kept)
                    peers[:] = [*kept, state]
            states = [s for peers in following.values() for s in peers]
            self.counts["states"] += len(states)
        ranked = sorted(states, key=lambda s: (max(s.engine_ready), s.engine_ready.sub))
        for state in ranked:
            yield state.rows
