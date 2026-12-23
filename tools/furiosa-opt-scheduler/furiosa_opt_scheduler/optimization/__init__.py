"""Domain-agnostic discrete CP-SAT solver over 4-part `ProgramLike`."""

from __future__ import annotations

from . import csp
from .csp import (
    Bounded,
    CapacityLike,
    ConstraintLike,
    CouplingLike,
    DemandLike,
    EdgeDomainLike,
    GuardLike,
    MethodVarsLike,
    ModelInvalid,
    ModelVars,
    ObjectiveLike,
    Optimal,
    Outcome,
    ParametersLike,
    PrecedenceLike,
    ProgramLike,
    ProvenInfeasible,
    SegmentSpecLike,
    SequenceVarsLike,
    ShapeCostLike,
    SolvedTiming,
    SolvedWitness,
    SpanLike,
    TensorVarsLike,
    Unknown,
    VariablesLike,
    configure_solver,
    solve_program,
)

__all__ = [
    "Bounded", "CapacityLike", "ConstraintLike", "CouplingLike", "DemandLike", "EdgeDomainLike",
    "GuardLike", "MethodVarsLike", "ModelInvalid", "ModelVars", "ObjectiveLike", "Optimal",
    "Outcome", "ParametersLike", "PrecedenceLike", "ProgramLike", "ProvenInfeasible",
    "SegmentSpecLike", "SequenceVarsLike", "ShapeCostLike", "SolvedTiming", "SolvedWitness",
    "SpanLike", "TensorVarsLike", "Unknown", "VariablesLike", "configure_solver", "csp",
    "solve_program",
]  # fmt: skip
