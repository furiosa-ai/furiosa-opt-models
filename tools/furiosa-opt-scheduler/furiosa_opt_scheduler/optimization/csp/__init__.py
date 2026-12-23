"""Logic-Based Benders CP-SAT solver over 4-part `ProgramLike` with solver-only status ADTs."""

from .benders import BendersStats, solve_benders
from .benders_master import (
    MasterChoice,
    MasterInfeasible,
    MasterInvalid,
    MasterModel,
    MasterOutcome,
    MasterSolved,
    MasterUnknown,
    build_master,
    solve_master,
)
from .benders_sub import (
    Stage2Bounded,
    Stage2Infeasible,
    Stage2Invalid,
    Stage2Optimal,
    Stage2Outcome,
    Stage2Unknown,
    solve_fixed_timing,
)
from .modulo import ModelVars, configure_solver
from .protocol import (
    CapacityLike,
    ConstraintLike,
    CouplingLike,
    DemandLike,
    EdgeDomainLike,
    GuardLike,
    MethodVarsLike,
    ObjectiveLike,
    ParametersLike,
    PrecedenceLike,
    ProgramLike,
    SegmentSpecLike,
    SequenceVarsLike,
    ShapeCostLike,
    SpanLike,
    TensorVarsLike,
    VariablesLike,
)
from .schema import (
    Bounded,
    ModelInvalid,
    Optimal,
    Outcome,
    ProvenInfeasible,
    SolvedTiming,
    SolvedWitness,
    Unknown,
)
from .solve import solve_program

__all__ = [
    "BendersStats", "Bounded", "CapacityLike", "ConstraintLike", "CouplingLike", "DemandLike",
    "EdgeDomainLike", "GuardLike", "MasterChoice", "MasterInfeasible", "MasterInvalid",
    "MasterModel", "MasterOutcome", "MasterSolved", "MasterUnknown", "MethodVarsLike",
    "ModelInvalid", "ModelVars", "ObjectiveLike", "Optimal", "Outcome", "ParametersLike",
    "PrecedenceLike", "ProgramLike", "ProvenInfeasible", "SegmentSpecLike", "SequenceVarsLike",
    "ShapeCostLike", "SolvedTiming", "SolvedWitness", "SpanLike", "Stage2Bounded",
    "Stage2Infeasible", "Stage2Invalid", "Stage2Optimal", "Stage2Outcome", "Stage2Unknown",
    "TensorVarsLike", "Unknown", "VariablesLike", "build_master", "configure_solver",
    "solve_benders", "solve_fixed_timing", "solve_master", "solve_program",
]  # fmt: skip
