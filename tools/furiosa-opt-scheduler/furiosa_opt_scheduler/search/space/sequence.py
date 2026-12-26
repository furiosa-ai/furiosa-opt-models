from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

from ...ir.plan import Layout, Method
from ...ir.work import MemorySpace
from ...optimization.csp.modulo import Infeasible, Unresolved, schedule
from ...structures.cycle import Clock, Cycle
from .resources import Resources
from .tiles import Rows

__all__ = ["Frontier", "Binding"]


class Binding(NamedTuple):
    memory: MemorySpace
    space: Layout


class Prefix(NamedTuple):
    live: dict[str, Binding]
    rows: Rows
    demand: Resources


@dataclass(slots=True)
class Frontier:
    counts: Counter[str] = field(default_factory=Counter)
    clocks: dict[str, Clock | None] = field(default_factory=dict)

    def schedule(self, cycle: Cycle) -> Clock | None:
        key = cycle.model_dump_json()
        if key not in self.clocks:
            try:
                self.clocks[key] = schedule(cycle, 0.003)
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
        states = [Prefix({}, (), Resources._make([0] * len(Resources._fields)))]
        for group in groups:
            future.subtract(group[0].op.inputs)
            following: dict[frozenset[tuple[str, Binding]], list[Prefix]] = {}
            for prefix in states:
                for row in group:
                    if row.op.method in (Method.MAIN, Method.SUB) and any(
                        prev.op.kind == row.op.kind
                        and prev.op.method in (Method.MAIN, Method.SUB)
                        and prev.op.method != row.op.method
                        for prev in prefix.rows
                    ):
                        continue
                    live = prefix.live.copy()
                    for p in (*row.inputs, *row.outputs):
                        binding = Binding(p.memory, p.space)
                        if live.setdefault(p.tensor.id, binding) != binding:
                            break
                    else:
                        live = {n: b for n, b in live.items() if future[n]}
                        peers = following.setdefault(frozenset(live.items()), [])
                        cost = Resources._make(
                            [a + b for a, b in zip(prefix.demand, row.resources, strict=True)]
                        )
                        if any(s.demand == cost or s.demand.dominates(cost) for s in peers):
                            self.counts["dominated"] += 1
                            continue
                        kept = [s for s in peers if not cost.dominates(s.demand)]
                        self.counts["dominated"] += len(peers) - len(kept)
                        peers[:] = [*kept, Prefix(live, (*prefix.rows, row), cost)]
            states = [s for peers in following.values() for s in peers]
            self.counts["states"] += len(states)
        ranked = sorted(states, key=lambda s: (max(*s.demand[:6], s.demand.ve), s.demand.sub))
        for state in ranked:
            yield state.rows
