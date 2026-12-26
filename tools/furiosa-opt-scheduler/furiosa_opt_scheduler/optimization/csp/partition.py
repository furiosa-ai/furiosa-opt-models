from collections.abc import Callable
from typing import NamedTuple

from ortools.sat.python import cp_model

from .benders import SearchError
from .modulo import configure_solver

__all__ = ["Arc", "partition"]


class Arc(NamedTuple):
    start: int
    end: int


def partition(bounds: dict[Arc, int], price: Callable[[Arc], int | None], size: int) -> list[Arc]:
    model = cp_model.CpModel()
    edges = {a: model.new_bool_var(f"edge{a.start}_{a.end}") for a in bounds}
    for i in range(size):
        model.add_exactly_one(x for a, x in edges.items() if a.start <= i < a.end)
    costs = bounds.copy()
    fixed: set[Arc] = set()
    while edges:
        model.minimize(sum(x * costs[a] for a, x in edges.items()))
        solver = configure_solver(size, 30.0)
        status = solver.solve(model)
        if status == cp_model.INFEASIBLE:
            return []
        if status != cp_model.OPTIMAL:
            raise SearchError("no proven partition optimum")
        path = sorted(a for a, x in edges.items() if solver.value(x))
        if fixed.issuperset(path):
            return path
        for arc in path:
            if arc in fixed:
                continue
            cost = price(arc)
            if cost is None:
                model.add(edges[arc] == 0)
                break
            if cost < bounds[arc]:
                raise SearchError("invalid interval lower bound")
            costs[arc] = cost
            fixed.add(arc)
    return []
