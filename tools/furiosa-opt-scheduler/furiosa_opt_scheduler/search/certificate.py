"""Neutral solver outcome and proof-certificate ADTs shared by `solver` and `certify`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from ..cost import Shape
from ..ir.schedule import ScheduleIr
from ..ir.schedule.rewrite import Fuse, Rewrite, SubTile
from ..machine import Duration
from .program import Assignment, AxisSplit, AxisSwap, Envelope

__all__ = [
    "Bounded",
    "Certificate",
    "ModelInvalid",
    "Optimal",
    "Outcome",
    "ProvenInfeasible",
    "PrunedCandidate",
    "RegimeProof",
    "RegionOutcome",
    "RegionSolution",
    "RegretBound",
    "Unknown",
]


@dataclass(frozen=True, slots=True)
class RegionSolution:
    """Solved primal assignment and solver bounds for one single-regime `Program`."""

    assignment: Assignment
    dual_lower: float
    primal_upper: float
    optimal: bool


@dataclass(frozen=True, slots=True)
class ProvenInfeasible:
    """Proven-unsatisfiable program outcome carrying participating constraint names."""

    constraints: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unknown:
    """Time-budget-exhausted outcome preserving the solver's dual lower bound."""

    lower_bound: float


@dataclass(frozen=True, slots=True)
class ModelInvalid:
    """Malformed scheduling program rejected before search."""

    reason: str


RegionOutcome = RegionSolution | ProvenInfeasible | Unknown | ModelInvalid


class PrunedCandidate(NamedTuple):
    """Record of one candidate pruned during search along with its witness."""

    name: str
    reason: str
    witness: str


@dataclass(frozen=True, slots=True)
class RegretBound:
    """Dimensionless minimax regret interval `[lower, upper]` (`0 <= lower <= upper`)."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.lower)
            or not math.isfinite(self.upper)
            or self.lower < 0.0
            or self.lower > self.upper
        ):
            raise ValueError(f"invalid regret bound: [{self.lower!r}, {self.upper!r}]")


@dataclass(frozen=True, slots=True)
class RegimeProof:
    """One regime's sub-envelope paired with its solved `Assignment` and typed `derivation`."""

    envelope: Envelope
    assignment: Assignment
    fission: tuple[str, ...] = ()
    interchange: tuple[AxisSwap, ...] = ()
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()
    splits: tuple[AxisSplit, ...] = ()
    derivation: tuple[Rewrite, ...] = ()
    fusions: tuple[Fuse, ...] = ()
    subtiles: tuple[SubTile, ...] = ()


@dataclass(frozen=True, slots=True)
class Certificate:
    """Unverified solver proof: per-regime assignments, dual bound, cover, and pruned reasons."""

    regimes: tuple[RegimeProof, ...]
    dual_lower: float
    primal_upper: float
    cover_complete: bool
    pruned: tuple[PrunedCandidate, ...] = ()


@dataclass(frozen=True, slots=True)
class Optimal:
    """Solver proved `lower == upper` inside the modeled search space."""

    schedule: ScheduleIr
    objective: float
    certificate: Certificate


@dataclass(frozen=True, slots=True)
class Bounded:
    """Time budget exhausted with a legal schedule and guaranteed `[lower, upper]` bound."""

    schedule: ScheduleIr
    objective: RegretBound
    certificate: Certificate


Outcome = Optimal | Bounded | ProvenInfeasible | Unknown | ModelInvalid
