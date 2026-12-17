"""Domain-agnostic discrete CP-SAT solver over 4-part `Program`."""

from __future__ import annotations

from . import csp
from .csp import (
    Bounded,
    Capacity,
    Constraint,
    Coupling,
    CouplingKind,
    Demand,
    EdgeDomainLike,
    Guard,
    MethodSol,
    MethodVarsLike,
    ModelInvalid,
    ModelVars,
    ObjectiveLike,
    ObjectiveMetric,
    Optimal,
    Outcome,
    ParametersLike,
    Precedence,
    ProgramLike,
    ProvenInfeasible,
    SequenceSol,
    SequenceVarsLike,
    ShapeCostLike,
    ShapeTiming,
    ShiftScope,
    Solution,
    Span,
    TensorSol,
    TensorVarsLike,
    Unknown,
    VariablesLike,
    configure_solver,
    solve_program,
)

__all__ = [
    "Bounded", "Capacity", "Constraint", "Coupling", "CouplingKind", "Demand", "EdgeDomainLike",
    "Guard", "MethodSol", "MethodVarsLike", "ModelInvalid", "ModelVars", "ObjectiveLike",
    "ObjectiveMetric", "Optimal", "Outcome", "ParametersLike", "Precedence", "ProgramLike",
    "ProvenInfeasible", "SequenceSol", "SequenceVarsLike", "ShapeCostLike", "ShapeTiming",
    "ShiftScope", "Solution", "Span", "TensorSol", "TensorVarsLike", "Unknown", "VariablesLike",
    "configure_solver", "csp", "solve_program",
]  # fmt: skip
