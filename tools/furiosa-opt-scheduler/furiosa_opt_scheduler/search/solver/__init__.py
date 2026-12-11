"""Solver layer: OR-Tools CP-SAT MM-RCPSP, flat/hierarchical certification, and multicell."""

from . import cpsat, multicell, solve
from .cpsat import CpSatOutcome, SolveBudget
from .multicell import (
    BranchEvidence,
    HardwareConstraint,
    LeafBranchSpec,
    MulticellResult,
    prove_multicell_optimal,
)
from .polish import solve_region_cpsat
from .solve import solve_flat_exact, solve_hierarchical_exact

__all__ = [
    "BranchEvidence",
    "CpSatOutcome",
    "HardwareConstraint",
    "LeafBranchSpec",
    "MulticellResult",
    "SolveBudget",
    "cpsat",
    "multicell",
    "prove_multicell_optimal",
    "solve",
    "solve_flat_exact",
    "solve_hierarchical_exact",
    "solve_region_cpsat",
]
