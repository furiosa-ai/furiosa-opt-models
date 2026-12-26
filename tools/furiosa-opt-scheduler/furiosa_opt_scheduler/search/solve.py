from typing import overload

from ..ir.graph import Graph
from ..ir.plan import Plan, Undecided
from ..optimization.csp import solve_benders
from ..optimization.csp.benders import solve_serial
from .certificate import Certificate, certify
from .curve import Curve
from .space.domain import Choice, Domain, ticks
from .space.frontier import frontier, serial
from .space.legality import Placement
from .space.resources import Candidate
from .space.tiles import Table
from .synthesis import synthesize

__all__ = ["solve"]


@overload
def solve(source: Plan[Undecided]) -> Certificate: ...


@overload
def solve(source: Graph) -> Certificate | Curve: ...


def solve(source: Plan[Undecided] | Graph) -> Certificate | Curve:
    if isinstance(source, Graph):
        return Curve.of(source) if source.runtime else synthesize(source, {})
    if source.loops:
        table = Table.of(source)
        reduced_table = serial(table)
        selected = solve_serial(
            tuple(tuple(b.bound for b in group) for group in reduced_table.groups),
            tuple(tuple(b.cost for b in group) for group in reduced_table.groups),
            reduced_table.bindings,
        )
        winner = tuple(
            group.index(kept[j])
            for group, kept, j in zip(table.groups, reduced_table.groups, selected, strict=True)
        )
        return certify(source, winner)
    domain = Domain.of(source)
    bounds = domain.bounds
    indices = [list(range(len(row))) for row in bounds]
    # Aggregate demand alone cannot justify replacing an operation that overlaps other work.
    if domain.rows and all(
        set(a.outputs).intersection(b.inputs)
        for a, b in zip(source.ops, source.ops[1:], strict=False)
    ):
        indices = [frontier(row, domain.limits.machine) for row in domain.rows]

    def expand(choice: Choice) -> Choice:
        return tuple(group[i] for group, i in zip(indices, choice, strict=True))

    def evaluate(choice: Choice) -> int | None:
        result = domain.evaluate(expand(choice))
        return ticks(result.timing.us) if result else None

    reduced = tuple(
        tuple(row[i] for i in group) for group, row in zip(indices, bounds, strict=True)
    )
    labels: dict[str, list[Placement]] = {}

    def binding(candidate: Candidate) -> dict[str, int]:
        result: dict[str, int] = {}
        for p in (*candidate.inputs, *candidate.outputs):
            options = labels.setdefault(p.tensor.id, [])
            if p not in options:
                options.append(p)
            result[p.tensor.id] = options.index(p)
        return result

    bindings = tuple(
        tuple(binding(row[j]) for j in indices[i]) for i, row in enumerate(domain.rows)
    )
    return certify(source, expand(solve_benders(reduced, evaluate, bindings)))
