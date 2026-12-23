"""Direct CP-SAT solver entrypoint delegating to Logic-Based Benders Decomposition."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from .benders import BendersStats, solve_benders
from .protocol import ProgramLike
from .schema import Outcome

__all__ = ["solve_program"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
SolT = TypeVar("SolT")


def solve_program(
    program: ProgramLike[OpT, EdgeT, SolT],
    budget: float = 5.0,
    *,
    deadline: float | None = None,
    validator: Callable[[SolT], bool] | None = None,
    stats: list[BendersStats] | None = None,
) -> Outcome[SolT]:
    """Solves `program` via exact Logic-Based Benders Decomposition (`L <= OPT <= U`)."""
    return solve_benders(
        program,
        budget=budget,
        deadline=deadline,
        validator=validator,
        stats=stats,
    )
