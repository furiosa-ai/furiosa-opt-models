"""Search coverage, additive resource floors, scoped gap splits, and step-scope audits."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from .interval import validate_finite_number

SERIAL_RATIO_LIMIT = 1.20


class CoverageAxis(StrEnum):
    """Optimization dimensions separating leaf choices from step-level graph structure."""

    LEAF_TILING = "leaf_tiling"
    RESIDENCY_FUSION = "residency_fusion"
    PARALLELISM = "parallelism"
    STEP_OVERLAP = "step_overlap"


SearchAxis = CoverageAxis
GRAPH_AXES = frozenset((CoverageAxis.PARALLELISM, CoverageAxis.STEP_OVERLAP))


@dataclass(frozen=True, slots=True)
class SearchCoverage:
    """Explicit set of search axes open during a bound or schedule solve."""

    axes: frozenset[CoverageAxis]

    def __post_init__(self) -> None:
        if not all(isinstance(axis, CoverageAxis) for axis in self.axes):
            raise TypeError(
                "SearchCoverage.axes must contain CoverageAxis members (cost.coverage.CoverageAxis)"
            )

    @property
    def is_global(self) -> bool:
        return self.axes == frozenset(CoverageAxis)

    @property
    def missing_axes(self) -> frozenset[CoverageAxis]:
        return frozenset(CoverageAxis) - self.axes

    def has(self, axis: CoverageAxis) -> bool:
        if not isinstance(axis, CoverageAxis):
            raise TypeError(
                "SearchCoverage.has expects a CoverageAxis member (cost.coverage.CoverageAxis)"
            )
        return axis in self.axes

    @classmethod
    def single_stream(cls) -> SearchCoverage:
        return cls(frozenset((CoverageAxis.LEAF_TILING, CoverageAxis.RESIDENCY_FUSION)))

    @classmethod
    def full(cls) -> SearchCoverage:
        return cls(frozenset(CoverageAxis))


@dataclass(frozen=True, slots=True)
class ResourceFloor:
    """Additive per-engine work vector whose max defines the unconditional work floor."""

    main_us: float = 0.0
    sub_us: float = 0.0
    dma_us: float = 0.0
    collective_us: float = 0.0

    def __post_init__(self) -> None:
        for label in ("main_us", "sub_us", "dma_us", "collective_us"):
            value = float(getattr(self, label))
            validate_finite_number(value, label)
            if value < 0.0:
                raise ValueError(f"{label} must be nonnegative")

    def __add__(self, other: ResourceFloor) -> ResourceFloor:
        return ResourceFloor(
            self.main_us + other.main_us,
            self.sub_us + other.sub_us,
            self.dma_us + other.dma_us,
            self.collective_us + other.collective_us,
        )

    @property
    def total_us(self) -> float:
        return max(self.main_us, self.sub_us, self.dma_us, self.collective_us)

    @property
    def dominant_engine(self) -> str:
        pairs = (
            ("Main", self.main_us),
            ("Sub", self.sub_us),
            ("DMA", self.dma_us),
            ("Collective", self.collective_us),
        )
        return max(pairs, key=lambda pair: pair[1])[0]

    @classmethod
    def from_engine_lbs(cls, lbs: Mapping[str, float]) -> ResourceFloor:
        norm = {key.lower(): float(val) for key, val in lbs.items()}
        return cls(
            norm.get("main", 0.0),
            norm.get("sub", 0.0),
            norm.get("dma", 0.0),
            norm.get("collective", 0.0),
        )


@runtime_checkable
class OuterCertLike(Protocol):
    @property
    def outer_engine_lbs(self) -> Mapping[str, float]: ...

    @property
    def lower_bound_us(self) -> float: ...

    @property
    def upper_bound_us(self) -> float: ...


@runtime_checkable
class FlatCertLike(Protocol):
    @property
    def engine_lbs(self) -> Mapping[str, float]: ...

    @property
    def lower_bound_us(self) -> float: ...

    @property
    def upper_bound_us(self) -> float: ...


@dataclass(frozen=True, slots=True)
class GapSplit:
    """Exact three-way decomposition of measured latency above the unconditional work floor."""

    work_floor_us: float
    barrier_gap_us: float
    solver_gap_us: float
    impl_gap_us: float
    total_gap_us: float
    serial_ratio: float
    step_overlap_missing: bool


@dataclass(frozen=True, slots=True)
class ScopedBound:
    """Pairs an unconditional work floor with a coverage-scoped graph lower and upper bound."""

    floor: ResourceFloor
    graph_lb_us: float
    graph_ub_us: float
    coverage: SearchCoverage

    def __post_init__(self) -> None:
        validate_finite_number(self.graph_lb_us, "graph_lb_us")
        validate_finite_number(self.graph_ub_us, "graph_ub_us")
        if self.graph_lb_us < 0.0 or self.graph_ub_us < 0.0:
            raise ValueError("graph bounds must be nonnegative")
        if self.graph_ub_us + 1e-9 < self.graph_lb_us:
            raise ValueError(
                f"graph_lb_us ({self.graph_lb_us}) exceeds graph_ub_us ({self.graph_ub_us})"
            )

    @property
    def barrier_gap_us(self) -> float:
        return self.graph_lb_us - self.floor.total_us

    @property
    def solver_gap_us(self) -> float:
        return self.graph_ub_us - self.graph_lb_us

    @property
    def serial_ratio(self) -> float:
        work = self.floor.total_us
        if work > 0.0:
            return self.graph_lb_us / work
        return 1.0 if self.graph_lb_us == 0.0 else float("inf")

    @property
    def step_overlap_missing(self) -> bool:
        return self.serial_ratio > SERIAL_RATIO_LIMIT and not self.coverage.has(
            CoverageAxis.STEP_OVERLAP
        )

    def split(self, measured_us: float) -> GapSplit:
        validate_finite_number(measured_us, "measured_us")
        if measured_us < 0.0:
            raise ValueError("measured_us must be nonnegative")
        work = self.floor.total_us
        return GapSplit(
            work,
            self.barrier_gap_us,
            self.solver_gap_us,
            measured_us - self.graph_ub_us,
            measured_us - work,
            self.serial_ratio,
            self.step_overlap_missing,
        )

    def blocks_target(self, target_us: float) -> bool:
        validate_finite_number(target_us, "target_us")
        if target_us < 0.0:
            raise ValueError("target_us must be nonnegative")
        closed_graph = bool(self.coverage.missing_axes & GRAPH_AXES)
        return (
            closed_graph
            and self.barrier_gap_us > 0.0
            and self.floor.total_us <= target_us < self.graph_lb_us
        )

    @classmethod
    def from_certificate(
        cls, cert: OuterCertLike | FlatCertLike, coverage: SearchCoverage
    ) -> ScopedBound:
        lbs = cert.outer_engine_lbs if isinstance(cert, OuterCertLike) else cert.engine_lbs
        return cls(
            ResourceFloor.from_engine_lbs(lbs), cert.lower_bound_us, cert.upper_bound_us, coverage
        )


class ScopeVerdict(StrEnum):
    """Whether modeled operators cover the observed whole-step execution."""

    FULL_STEP = "full_step"
    PARTIAL_SCOPE = "partial_scope"


@dataclass(frozen=True, slots=True)
class StepCoverage:
    """Whole-step operator coverage audit comparing modeled ops against observed step ops."""

    modeled_ops: frozenset[str]
    uncovered_ops: frozenset[str]
    covered_us: float
    uncovered_us: float
    total_us: float
    uncovered_ratio: float
    max_uncovered_ratio: float = 0.05
    verdict: ScopeVerdict = ScopeVerdict.FULL_STEP

    @classmethod
    def audit(
        cls,
        modeled_ops: Iterable[str],
        step_ops: Mapping[str, float],
        max_uncovered_ratio: float = 0.05,
    ) -> StepCoverage:
        validate_finite_number(max_uncovered_ratio, "max_uncovered_ratio")
        if max_uncovered_ratio < 0.0 or max_uncovered_ratio > 1.0:
            raise ValueError("max_uncovered_ratio must lie in [0.0, 1.0]")
        if not step_ops:
            raise ValueError("step_ops must be non-empty")
        for name, duration in step_ops.items():
            validate_finite_number(duration, f"step_ops[{name!r}]")
            if duration < 0.0:
                raise ValueError(f"step_ops[{name!r}] must be nonnegative")
        modeled = frozenset(modeled_ops)
        uncovered = frozenset(op for op in step_ops if op not in modeled)
        covered_us = sum(val for op, val in step_ops.items() if op in modeled)
        uncovered_us = sum(val for op, val in step_ops.items() if op not in modeled)
        total_us = covered_us + uncovered_us
        ratio = uncovered_us / total_us if total_us > 0.0 else 0.0
        verdict = (
            ScopeVerdict.FULL_STEP
            if not uncovered or ratio <= max_uncovered_ratio
            else ScopeVerdict.PARTIAL_SCOPE
        )
        return cls(
            modeled,
            uncovered,
            covered_us,
            uncovered_us,
            total_us,
            ratio,
            max_uncovered_ratio,
            verdict,
        )
