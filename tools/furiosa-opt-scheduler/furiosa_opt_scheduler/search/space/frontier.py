from ...cost.events import Event, EventGraph
from ...cost.fabric import simulate_fluid
from ...ir.plan import PlanError
from ...machine import Interval, Machine
from ...result import Err
from .resources import Candidate

__all__ = ["frontier"]


def frontier(row: tuple[Candidate, ...], machine: Machine) -> list[int]:
    def price(c: Candidate) -> Interval:
        events = tuple(Event(None, (), item) for item in c.items)
        graph = EventGraph(events, tuple((i - 1, i) for i in range(1, len(events))))
        result = simulate_fluid(graph, machine)
        if isinstance(result, Err):
            raise PlanError(result.error.reason)
        return result.value[1]

    times = tuple(price(c) for c in row)

    def dominates(i: int, j: int) -> bool:
        a, b = row[i], row[j]
        return (
            a.inputs == b.inputs
            and a.outputs == b.outputs
            and a.op.ports == b.op.ports
            and a.op.sequence == b.op.sequence
            and a.resources.dominates(b.resources)
            and times[i].lower <= times[j].lower
            and times[i].upper <= times[j].upper
        )

    return [i for i in range(len(row)) if not any(dominates(j, i) for j in range(len(row)))]
