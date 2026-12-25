from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Protocol

from ortools.sat.python import cp_model, cp_model_helper

__all__ = ["configure_solver", "bool_conjunction", "enforce_if"]


class Enforceable(Protocol):
    """Typed single-literal reification interface for CP-SAT `Constraint`."""

    def only_enforce_if(self, literal: cp_model_helper.Literal) -> cp_model.Constraint: ...


def enforce_if(constraint: Enforceable, literal: cp_model_helper.Literal) -> None:
    """Attaches a single enforcement literal to `constraint` with strict static typing."""
    constraint.only_enforce_if(literal)


def configure_solver(num_ops: int, seconds: float) -> cp_model.CpSolver:
    """Configures deterministic multi-worker CP-SAT parameters for `num_ops` and `seconds`."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(1e-4, seconds)
    solver.parameters.random_seed = 0
    solver.parameters.num_workers = 1 if num_ops <= 6 else min(8, os.cpu_count() or 1)
    if num_ops > 6:
        solver.parameters.cp_model_probing_level = 0
    return solver


def bool_conjunction(
    model: cp_model.CpModel, lits: Sequence[cp_model_helper.Literal], tag: str
) -> cp_model.IntVar:
    """Returns a boolean `IntVar` equal to `AND(lits)` for a non-empty sequence of literals."""
    if len(lits) == 1 and isinstance(lits[0], cp_model.IntVar):
        return lits[0]
    lit = model.new_bool_var(tag)
    for item in lits:
        model.add_implication(lit, item)
    model.add_bool_or([*(item.negated() for item in lits), lit])
    return lit
