"""Layer 4a: FetchTopology bridges, dominance, contraction and op cut spaces."""

from .bridge import BridgeCost, classify_fetch_topology, price_bridge
from .contraction import contraction_candidates
from .cuts import CutCandidate, DominanceWitness, Step, check_pointwise_dominance, prune_dominated
from .ops import populate_candidates, populate_with_witnesses

__all__ = [
    "BridgeCost",
    "CutCandidate",
    "DominanceWitness",
    "Step",
    "check_pointwise_dominance",
    "classify_fetch_topology",
    "contraction_candidates",
    "populate_candidates",
    "populate_with_witnesses",
    "price_bridge",
    "prune_dominated",
]
