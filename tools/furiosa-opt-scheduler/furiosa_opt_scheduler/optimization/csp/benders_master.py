from __future__ import annotations

import math
from dataclasses import dataclass

from ortools.sat.python import cp_model

from .modulo import bool_conjunction, configure_solver, enforce_if

__all__ = [
    "MasterChoice",
    "MasterModel",
    "MasterSolved",
    "MasterInfeasible",
    "MasterInvalid",
    "MasterUnknown",
    "solve_master",
]
MasterChoice = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MasterSolved:
    choice: MasterChoice
    z_val: int
    dual_z: int
    optimal: bool


@dataclass(frozen=True, slots=True)
class MasterInfeasible:
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MasterUnknown:
    dual_z: int


@dataclass(frozen=True, slots=True)
class MasterInvalid:
    reason: str


MasterOutcome = MasterSolved | MasterInfeasible | MasterUnknown | MasterInvalid


@dataclass(slots=True)
class MasterModel:
    model: cp_model.CpModel
    z_master: cp_model.IntVar
    rows: list[list[cp_model.IntVar]]
    nogood_cuts: int = 0
    opt_cuts: int = 0

    @classmethod
    def build(cls, bounds: tuple[tuple[int, ...], ...]) -> MasterModel:
        model = cp_model.CpModel()
        rows = [
            [model.new_bool_var(f"v{i}_{j}") for j in range(len(domain))]
            for i, domain in enumerate(bounds)
        ]
        z = model.new_int_var(0, 1 << 56, "makespan")
        for row, domain in zip(rows, bounds, strict=True):
            model.add_exactly_one(row)
            model.add(z >= sum(lit * lb for lit, lb in zip(row, domain, strict=True)))
        model.minimize(z)
        return cls(model, z, rows)

    def decision_lits(self, choice: MasterChoice) -> list[cp_model.IntVar]:
        return [row[j] for row, j in zip(self.rows, choice, strict=True) if len(row) > 1]

    def couple(self, bindings: tuple[tuple[dict[str, int], ...], ...]) -> None:
        owners: dict[str, dict[int, list[cp_model.IntVar]]] = {}
        for row, values in zip(self.rows, bindings, strict=True):
            groups: dict[str, dict[int, list[cp_model.IntVar]]] = {}
            for lit, assignment in zip(row, values, strict=True):
                for name, index in assignment.items():
                    groups.setdefault(name, {}).setdefault(index, []).append(lit)
            for name, labels in groups.items():
                if name not in owners:
                    owners[name] = labels
                    continue
                previous = owners[name]
                for index in labels.keys() | previous.keys():
                    self.model.add(sum(labels.get(index, [])) == sum(previous.get(index, [])))

    def add_nogood(self, choice: MasterChoice) -> bool:
        """Excludes `choice` via proved nogood `not choice`; returns `False` if domain exhausted."""
        lits = self.decision_lits(choice)
        if not lits:
            return False
        self.model.add_bool_or([lit.negated() for lit in lits])
        self.nogood_cuts += 1
        return True

    def add_optimality_cut(self, choice: MasterChoice, lb_z: int) -> bool:
        """Adds exact optimality cut `choice => z_master >= lb_z`."""
        lits = self.decision_lits(choice)
        self.opt_cuts += 1
        if not lits:
            self.model.add(self.z_master >= lb_z)
            return False
        tag = f"bopt_{self.opt_cuts}"
        conj = lits[0] if len(lits) == 1 else bool_conjunction(self.model, lits, tag)
        enforce_if(self.model.add(self.z_master >= lb_z), conj)
        return True

    def extract_choice(self, solver: cp_model.CpSolver) -> MasterChoice:
        return tuple(next(j for j, x in enumerate(row) if solver.value(x)) for row in self.rows)


def solve_master(master: MasterModel, budget: float) -> MasterOutcome:
    """Solves Stage-1 Master CP-SAT model within `budget` seconds."""
    solver = configure_solver(len(master.rows), budget)
    status = solver.solve(master.model)
    if status == cp_model.MODEL_INVALID:
        return MasterInvalid(master.model.validate())
    if status == cp_model.INFEASIBLE:
        return MasterInfeasible(("master_infeasible",))
    raw_lb = solver.best_objective_bound
    if math.isfinite(raw_lb):
        lb_proj = math.floor(raw_lb)
        dual_z = max(0, lb_proj)
    else:
        dual_z = 0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return MasterUnknown(dual_z)
    z_val = int(solver.value(master.z_master))
    if status == cp_model.OPTIMAL or dual_z > z_val:
        dual_z = z_val
    choice = master.extract_choice(solver)
    return MasterSolved(
        choice=choice, z_val=z_val, dual_z=dual_z, optimal=status == cp_model.OPTIMAL
    )
