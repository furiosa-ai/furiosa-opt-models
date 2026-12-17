"""Direct CP-SAT solver over 4-part `Program` with zero `CspSpec` duplication."""

from .modulo import ModelVars, configure_solver
from .protocol import (
    EdgeDomainLike,
    MethodVarsLike,
    ObjectiveLike,
    ParametersLike,
    ProgramLike,
    SequenceVarsLike,
    ShapeCostLike,
    TensorVarsLike,
    VariablesLike,
)
from .schema import (
    Bounded,
    Capacity,
    Constraint,
    Coupling,
    CouplingKind,
    Demand,
    Guard,
    MethodSol,
    ModelInvalid,
    ObjectiveMetric,
    Optimal,
    Outcome,
    Precedence,
    ProvenInfeasible,
    SequenceSol,
    ShapeTiming,
    ShiftScope,
    Solution,
    Span,
    TensorSol,
    Unknown,
)
from .solve import solve_program

__all__ = [
    "Bounded", "Capacity", "Constraint", "Coupling", "CouplingKind", "Demand", "EdgeDomainLike",
    "Guard", "MethodSol", "MethodVarsLike", "ModelInvalid", "ModelVars", "ObjectiveLike",
    "ObjectiveMetric", "Optimal", "Outcome", "ParametersLike", "Precedence", "ProgramLike",
    "ProvenInfeasible", "SequenceSol", "SequenceVarsLike", "ShapeCostLike", "ShapeTiming",
    "ShiftScope", "Solution", "Span", "TensorSol", "TensorVarsLike", "Unknown", "VariablesLike",
    "configure_solver", "solve_program",
]  # fmt: skip
