from __future__ import annotations

from itertools import product
from typing import Literal, NamedTuple

from ..ir.plan import Decided, Plan, PlanError, Undecided
from ..ir.schema import StrictModel
from .space.domain import Choice, Domain, Timing, ticks

__all__ = ["PrunedCandidate", "Proof", "Certificate", "certify"]


class PrunedCandidate(NamedTuple):
    """Record of one candidate pruned during branch-and-bound or search."""

    name: str
    reason: str
    witness: str


class Stage(StrictModel):
    lower_us: float
    upper_us: float


class Proof(Timing):
    objective: Literal["fluid_midpoint_ps"] = "fluid_midpoint_ps"
    domain: Literal["capture", "generated"]
    lower_us: float
    upper_us: float
    breakdown: dict[str, Stage]
    choice: Choice
    feasible: int
    pruned: tuple[PrunedCandidate, ...]


class Certificate(StrictModel):
    plan: Plan[Decided]
    proof: Proof

    def verify(self, source: Plan[Undecided]) -> None:
        if self != certify(source, self.proof.choice):
            raise PlanError("certificate differs from independent replay")


def certify(source: Plan[Undecided], choice: Choice) -> Certificate:
    domain = Domain.of(source)
    best: int | None = None
    selected = None
    feasible = 0
    minima: dict[str, float] = {}
    pruned: list[PrunedCandidate] = []
    for key in product(*(range(len(row)) for row in domain.bounds)):
        evaluated = domain.evaluate(key)
        if evaluated is None:
            pruned.append(
                PrunedCandidate(str(key), "infeasible", "storage, dependency or layout conflict")
            )
            continue
        timing = evaluated.timing
        feasible += 1
        cost = ticks(timing.us)
        best = cost if best is None else min(best, cost)
        for stage, us in timing.stages.items():
            minima[stage] = min(us, minima.get(stage, us))
        if choice == key:
            selected = evaluated
        else:
            pruned.append(PrunedCandidate(str(key), "replayed", f"{cost} ps"))
    if selected is None or best is None or ticks(selected.timing.us) != best:
        raise PlanError("selected assignment is infeasible or not optimal")
    win = selected.timing
    proof = Proof(
        **win.model_dump(),
        domain="capture" if domain.replay else "generated",
        lower_us=best / 1e6,
        upper_us=ticks(win.us) / 1e6,
        breakdown={s: Stage(lower_us=minima[s], upper_us=u) for s, u in win.stages.items()},
        choice=choice,
        feasible=feasible,
        pruned=tuple(pruned),
    )
    return Certificate(plan=selected.plan, proof=proof)
