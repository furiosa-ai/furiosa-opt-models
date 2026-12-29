from __future__ import annotations

from collections.abc import Callable

from .benders_master import (
    MasterChoice,
    MasterInfeasible,
    MasterInvalid,
    MasterModel,
    MasterSolved,
    MasterUnknown,
    solve_master,
)

__all__ = ["solve_benders", "solve_serial", "SearchError"]


class SearchError(RuntimeError):
    pass


def solve_serial(
    bounds: tuple[tuple[int, ...], ...],
    costs: tuple[tuple[int, ...], ...],
    bindings: tuple[tuple[dict[str, int], ...], ...],
) -> MasterChoice:
    master = MasterModel.build(bounds)
    master.couple(bindings)
    terms = [
        master.model.new_int_var(min(bounds[i]), max(row), f"cost{i}")
        for i, row in enumerate(costs)
    ]
    master.model.add(master.z_master == sum(terms))
    for row, values, term in zip(master.rows, bounds, terms, strict=True):
        master.model.add(term >= sum(x * v for x, v in zip(row, values, strict=True)))
    incumbent: tuple[int, MasterChoice] | None = None
    priced = [set[int]() for _ in costs]
    while True:
        result = solve_master(master, 30.0)
        if not isinstance(result, MasterSolved) or not result.optimal:
            raise SearchError(f"no proven serial master optimum: {result}")
        if incumbent and result.dual_z >= incumbent[0]:
            return incumbent[1]
        choice = result.choice
        price = sum(row[j] for row, j in zip(costs, choice, strict=True))
        if price < result.dual_z:
            raise SearchError("invalid serial lower bound")
        if incumbent is None or price < incumbent[0]:
            incumbent = price, choice
        if result.dual_z == price:
            return choice
        for i, j in enumerate(choice):
            if j in priced[i]:
                continue
            # A barrier makes every price for this boundary independent of the other loops.
            peers = [k for k, label in enumerate(bindings[i]) if label == bindings[i][j]]
            master.model.add(terms[i] >= sum(master.rows[i][k] * costs[i][k] for k in peers))
            priced[i].update(peers)


def solve_benders(
    bounds: tuple[tuple[int, ...], ...],
    evaluate: Callable[[MasterChoice], int | None],
    bindings: tuple[tuple[dict[str, int], ...], ...] = (),
) -> MasterChoice:
    master = MasterModel.build(bounds)
    if bindings:
        master.couple(bindings)
    incumbent: tuple[int, MasterChoice] | None = None
    while True:
        match solve_master(master, 30.0):
            case MasterInvalid(reason=reason):
                raise SearchError(reason)
            case MasterUnknown():
                raise SearchError("master did not establish a bound")
            case MasterInfeasible():
                break
            case MasterSolved(choice=choice, dual_z=lower, optimal=optimal):
                if not optimal:
                    raise SearchError("master time limit")
                if incumbent is not None and lower >= incumbent[0]:
                    break
                cost = evaluate(choice)
                if cost is None:
                    if not master.add_nogood(choice):
                        break
                    continue
                if cost < lower:
                    raise SearchError("subproblem violates the master bound")
                if incumbent is None or cost < incumbent[0]:
                    incumbent = cost, choice
                if not master.add_optimality_cut(choice, cost):
                    break
    if incumbent is None:
        raise SearchError("no feasible assignment")
    return incumbent[1]
