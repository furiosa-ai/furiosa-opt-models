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

__all__ = ["solve_benders", "SearchError"]


class SearchError(RuntimeError):
    pass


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
