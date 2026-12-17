"""Neutral inductive `Proof`, `Certificate`, and `Outcome` ADTs shared by solver and certify."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from ...cost.clean_events import Shape as CleanShape
from ...cost.events import Shape
from ...ir.schedule import ir as sc
from ...ir.schedule import rewrites as rw
from ...machine import Compiler, Duration, Machine
from .program.model import Program, Solution
from .space.proof import AxisRange, Envelope

__all__ = [
    "Bounded", "Certificate", "CleanShape", "LeafProof", "ModelInvalid", "Optimal", "Outcome",
    "PartitionOutcome", "PartitionSolved", "Proof", "ProvenInfeasible", "PrunedCandidate",
    "RegionOutcome", "RegionSolved", "RegretBound", "SplitProof", "Target", "Violations",
    "envelope_bounds", "resolve_target", "slice_envelope", "to_clean_shape",
]  # fmt: skip


def to_clean_shape(shape: Shape | CleanShape) -> CleanShape:
    """Converts a `Shape` into `cost.clean_events.Shape`."""
    return shape if isinstance(shape, CleanShape) else CleanShape(shape.axes)


@dataclass(frozen=True, slots=True)
class Target:
    """Target `Machine` hardware paired with explicit `Compiler` debt assumptions."""

    machine: Machine
    compiler: Compiler = field(default_factory=Compiler)


def resolve_target(target: Machine | Target) -> Target:
    """Normalizes a bare `Machine` or `Target` into `Target(machine, compiler)`."""
    return target if isinstance(target, Target) else Target(target)


@dataclass(frozen=True, slots=True)
class Violations:
    """`Monoid` collecting one or more verification or rewrite `Violation`s."""

    items: tuple[sc.Violation, ...] = ()

    @classmethod
    def one(cls, rule: str, reason: str) -> Violations:
        return cls((sc.Violation(rule, reason),))

    def combine(self, other: Violations) -> Violations:
        return Violations((*self.items, *other.items))


@dataclass(frozen=True, slots=True)
class RegretBound:
    """Dimensionless minimax regret interval `[lower, upper]` (`0 <= lower <= upper`)."""

    lower: float
    upper: float


class PrunedCandidate(NamedTuple):
    """Record of one candidate pruned during branch-and-bound or search."""

    name: str
    reason: str
    witness: str


@dataclass(frozen=True, slots=True)
class LeafProof:
    """Inductive proof leaf: one single-regime envelope, replayable `derivation`, and `solution`."""

    envelope: Envelope
    derivation: tuple[rw.Rewrite, ...]
    solution: Solution
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()


@dataclass(frozen=True, slots=True)
class SplitProof:
    """Inductive proof split: disjoint partition at `axis <= threshold` vs `> threshold`."""

    axis: str
    threshold: int
    then_proof: Proof
    else_proof: Proof


Proof = LeafProof | SplitProof


@dataclass(frozen=True, slots=True)
class Certificate:
    """Unverified solver proof tree carrying global dual/primal bounds and pruned candidates."""

    proof: Proof
    dual_lower: float
    primal_upper: float
    pruned: tuple[PrunedCandidate, ...] = ()


@dataclass(frozen=True, slots=True)
class Optimal:
    """Solver proved `dual_lower == primal_upper` across the modeled search space."""

    schedule: sc.ScheduleIr
    objective: float
    certificate: Certificate


@dataclass(frozen=True, slots=True)
class Bounded:
    """Budget exhausted with a legal schedule and sound `[dual_lower, primal_upper]` bound."""

    schedule: sc.ScheduleIr
    objective: RegretBound
    certificate: Certificate


@dataclass(frozen=True, slots=True)
class ProvenInfeasible:
    """Proven-unsatisfiable scheduling problem carrying conflict reasons."""

    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unknown:
    """Budget exhausted before finding a feasible schedule, preserving global dual bound."""

    lower_bound: float


@dataclass(frozen=True, slots=True)
class ModelInvalid:
    """Malformed scheduling problem rejected before or during solving."""

    reason: str


Outcome = Optimal | Bounded | ProvenInfeasible | Unknown | ModelInvalid


@dataclass(frozen=True, slots=True)
class RegionSolved:
    """Solved single-regime loop-nest winner with combined derivation and bounds."""

    schedule: sc.ScheduleIr
    nest_schedule: sc.ScheduleIr
    derivation: tuple[rw.Rewrite, ...]
    program: Program
    solution: Solution
    dual_lower: float
    primal_upper: float
    optimal: bool
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()
    pruned: tuple[PrunedCandidate, ...] = ()


RegionOutcome = RegionSolved | ProvenInfeasible | Unknown | ModelInvalid


@dataclass(frozen=True, slots=True)
class PartitionSolved:
    """Solved single- or multi-regime schedule paired with its inductive `Proof` tree."""

    schedule: sc.ScheduleIr
    proof: Proof
    dual_lower: float
    primal_upper: float
    optimal: bool
    pruned: tuple[PrunedCandidate, ...] = ()


PartitionOutcome = PartitionSolved | ProvenInfeasible | Unknown | ModelInvalid


def envelope_bounds(envelope: Envelope) -> dict[str, int]:
    """Extracts per-axis maximum inclusive extents from `envelope`."""
    return {entry.axis: entry.span.stop - 1 for entry in envelope.axes if len(entry.span) > 0}


def slice_envelope(envelope: Envelope, axis_idx: int, span: range | int) -> Envelope:
    """Replaces axis `axis_idx` in `envelope` with `span` (or singleton `[span, span + 1)`)."""
    rng = range(span, span + 1) if isinstance(span, int) else span
    axes = tuple(
        AxisRange(entry.axis, rng) if idx == axis_idx else entry
        for idx, entry in enumerate(envelope.axes)
    )
    return Envelope(axes)
