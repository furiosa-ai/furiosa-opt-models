"""Layer 4b: dual projections, bounded depth-first B&B, hierarchical and multicell solvers."""

from .bnb import solve_flat_exact
from .dual import compute_duals
from .hier import solve_hierarchical_exact
from .multicell import MulticellResult, prove_multicell_optimal

__all__ = [
    "MulticellResult",
    "compute_duals",
    "prove_multicell_optimal",
    "solve_flat_exact",
    "solve_hierarchical_exact",
]
