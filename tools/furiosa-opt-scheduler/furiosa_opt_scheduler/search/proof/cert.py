"""Frozen proof certificates, verdicts, and JSON codec exports (TCB: zero solver imports)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ...ir.program import FrozenMapping
from ..space.cuts import DominanceWitness


class VerdictStatus(StrEnum):
    PROVEN_OPTIMAL = "proven_optimal"
    VALID_GAP = "valid_gap"
    CONTRADICTION = "contradiction"
    INVALID = "invalid"


class WaitStatus(StrEnum):
    SAFE = "safe"
    RACE = "race"
    INCOMPLETE = "incomplete"
    INVALID_GRAPH = "invalid_graph"


@dataclass(frozen=True, slots=True)
class DualProof:
    mode: str
    claimed_lb_us: float
    potentials: tuple[tuple[str, str, FrozenMapping[str, float]], ...] = ()
    path_ops: tuple[str, ...] = ()
    path_ports: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class LeafRecord:
    prefix: tuple[tuple[str, str], ...]
    lb_us: float
    status: str


@dataclass(frozen=True, slots=True)
class ProofCertificate:
    program_name: str
    chosen: FrozenMapping[str, str]
    lower_bound_us: float
    upper_bound_us: float
    engine_lbs: FrozenMapping[str, float]
    dual_proofs: tuple[DualProof, ...] = ()
    leaves: tuple[LeafRecord, ...] = ()
    dominance_witnesses: tuple[DominanceWitness, ...] = ()
    domain_bounded: bool = False
    chips: int = 1
    op_order: tuple[str, ...] | None = None
    order_mode: str = "dag"
    edge_bridges: FrozenMapping[str, str] | None = None
    active_lower_bound_us: float = 0.0


@dataclass(frozen=True, slots=True)
class RegionCertificate:
    region_name: str
    kind: str
    count: int
    active_arm: int | None
    cert: ProofCertificate


@dataclass(frozen=True, slots=True)
class HierarchicalCertificate:
    program_name: str
    chosen: FrozenMapping[str, str]
    lower_bound_us: float
    upper_bound_us: float
    outer_engine_lbs: FrozenMapping[str, float]
    regions: tuple[RegionCertificate, ...] = ()
    dominance_witnesses: tuple[DominanceWitness, ...] = ()
    domain_bounded: bool = False
    chips: int = 1
    op_order: tuple[str, ...] | None = None
    order_mode: str = "dag"
    edge_bridges: FrozenMapping[str, str] | None = None
    active_lower_bound_us: float = 0.0


@dataclass(frozen=True, slots=True)
class Verdict:
    status: VerdictStatus
    verified: bool
    lower_bound_us: float
    upper_bound_us: float
    gap_ratio: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WaitVerdict:
    status: WaitStatus
    checked_pairs: int
    races: tuple[tuple[str, str, str], ...] = ()
    reasons: tuple[str, ...] = ()


from .cert_codec import (  # noqa: E402
    certificate_from_json as certificate_from_json,
    certificate_to_json as certificate_to_json,
)
