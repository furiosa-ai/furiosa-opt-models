from __future__ import annotations

from dataclasses import dataclass
from math import floor

from ...cost.fabric import simulate_fluid
from ...ir.plan import Decided, Plan, PlanError, Undecided
from ...ir.schema import StrictModel
from ...ir.work import Engine
from ...machine import Machine
from ...result import Err
from .capture import Replay
from .choices import Choices
from .legality import Limits
from .pipeline import realize
from .resources import Candidate

__all__ = ["Domain", "Evaluation", "Timing", "Choice", "ticks"]
Choice = tuple[int, ...]


def ticks(us: float) -> int:
    return round(us * 1_000_000)


class Timing(StrictModel):
    us: float
    fast_us: float
    slow_us: float
    peak_dm: int
    peak_ppn: int
    bottleneck: Engine
    stages: dict[str, float]
    events: int


@dataclass(frozen=True, slots=True)
class Evaluation:
    plan: Plan[Decided]
    timing: Timing


@dataclass(frozen=True, slots=True)
class Domain:
    source: Plan[Undecided]
    limits: Limits
    rows: tuple[tuple[Candidate, ...], ...]
    replay: Replay | None

    @classmethod
    def of(cls, source: Plan[Undecided]) -> Domain:
        limits = Limits(Machine(chips=source.chips))
        if source.capture is not None:
            return cls(source, limits, (), Replay.bind(source, limits))
        places = {t.id: limits.places(t) for t in source.tensors}
        rows = tuple(
            tuple(Choices(limits, op, i).generate(places)) for i, op in enumerate(source.ops)
        )
        if not all(rows):
            raise PlanError("empty legal operation domain")
        return cls(source, limits, rows, None)

    @property
    def bounds(self) -> tuple[tuple[int, ...], ...]:
        if self.replay:
            return tuple(tuple(0 for _ in d) for d in self.replay.domains)
        return tuple(
            tuple(floor(max(c.resources[:6]) * 1_000_000) for c in row) for row in self.rows
        )

    def evaluate(self, choice: Choice) -> Evaluation | None:
        priorities: tuple[int, ...] = ()
        if self.replay:
            captured = self.replay.realize(choice, self.limits)
            if captured is None:
                return None
            plan, graph, priorities = captured
        else:
            picked = tuple(row[i] for i, row in zip(choice, self.rows, strict=True))
            built = realize(self.source, picked, self.limits)
            if built is None:
                return None
            plan, graph, priorities = built
        if not self.limits.fits(graph.memory.dm):
            return None
        result = simulate_fluid(graph, self.limits.machine, priorities)
        if isinstance(result, Err):
            raise PlanError(result.error.reason)
        spans, total = result.value
        busy = dict.fromkeys(Engine, 0.0)
        stages = dict.fromkeys((o.stage or o.id for o in plan.ops), 0.0)
        for span, event in zip(spans, graph.events, strict=True):
            end = span.end.midpoint.microseconds
            busy[span.engine] += end - span.start.midpoint.microseconds
            key = event.scopes[0]
            stages[key] = max(stages[key], end)
        cursor = 0.0
        for name, end in stages.items():
            stages[name] = max(0.0, end - cursor)
            cursor = max(cursor, end)
        return Evaluation(
            plan,
            Timing(
                us=total.midpoint.microseconds,
                fast_us=total.lower.microseconds,
                slow_us=total.upper.microseconds,
                peak_dm=graph.memory.dm,
                peak_ppn=self.limits.pages(graph.memory.dm),
                bottleneck=max(busy, key=busy.__getitem__),
                stages=stages,
                events=len(spans),
            ),
        )
