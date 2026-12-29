from ...cost.events import Event, EventGraph
from ...cost.fabric import simulate_fluid
from ...ir.plan import PlanError
from ...machine import Interval, Machine
from ...result import Err
from .resources import Candidate
from .tiles import Block, Table

__all__ = ["frontier", "serial"]


def serial(table: Table) -> Table:
    groups: list[tuple[Block, ...]] = []
    bindings: list[tuple[dict[str, int], ...]] = []
    for group, labels in zip(table.groups, table.bindings, strict=True):
        inputs = {n for row in group[0].rows for n in row.op.inputs}
        outputs = {n for row in group[0].rows for n in row.op.outputs}
        boundary = inputs ^ outputs
        indices = [
            i
            for i, b in enumerate(group)
            if not any(
                labels[i] == labels[j]
                and a.cost <= b.cost
                and a.resources.dominates(b.resources)
                and all(a.tensors[k] == b.tensors[k] for k in boundary)
                for j, a in enumerate(group)
            )
        ]
        groups.append(tuple(group[i] for i in indices))
        bindings.append(tuple(labels[i] for i in indices))
    return Table(tuple(groups), tuple(bindings))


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
