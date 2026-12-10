"""Cancellation-free per-window, wait-free span, and uninstrumented ABBA refutation ADTs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ..ir.program import Engine
from ..ir.rlir import RlirGraph, command_engine
from .interval import DeltaInterval, Interval, validate_finite_number


class LawStatus(StrEnum):
    CONSISTENT = "consistent"
    LOWER_LAW_REFUTED = "lower_law_refuted"
    UPPER_LAW_REFUTED = "upper_law_refuted"
    DELTA_REFUTED = "delta_refuted"


@dataclass(frozen=True, slots=True)
class WindowSample:
    """One barrier-delimited step window with interval prediction and measured latency."""

    name: str
    predicted: Interval
    measured_us: float
    noise_us: float = 0.0

    def __post_init__(self) -> None:
        validate_finite_number(self.measured_us, "measured_us")
        validate_finite_number(self.noise_us, "noise_us")
        if self.measured_us < 0.0 or self.noise_us < 0.0:
            raise ValueError("measured_us and noise_us must be nonnegative")


@dataclass(frozen=True, slots=True)
class WindowViolation:
    name: str
    status: LawStatus
    predicted: Interval
    measured_us: float
    noise_us: float
    signed_miss_us: float


@dataclass(frozen=True, slots=True)
class WindowCheck:
    """Cancellation-free per-window enclosure check with L1 residual and WAPE."""

    status: LawStatus
    windows: tuple[WindowSample, ...]
    violations: tuple[WindowViolation, ...]
    l1_abs_residual_us: float
    total_measured_us: float
    wape: float

    @property
    def passed(self) -> bool:
        return self.status == LawStatus.CONSISTENT

    @classmethod
    def evaluate(cls, windows: Sequence[WindowSample]) -> WindowCheck:
        items = tuple(windows)
        if not items:
            raise ValueError("WindowCheck requires at least one window")
        viols: list[WindowViolation] = []
        l1 = 0.0
        tot = 0.0
        for w in items:
            l1 += abs(w.predicted.mid - w.measured_us)
            tot += w.measured_us
            if w.measured_us < w.predicted.lo - w.noise_us:
                viols.append(
                    WindowViolation(
                        w.name,
                        LawStatus.LOWER_LAW_REFUTED,
                        w.predicted,
                        w.measured_us,
                        w.noise_us,
                        w.measured_us - w.predicted.lo,
                    )
                )
            elif w.measured_us > w.predicted.hi + w.noise_us:
                viols.append(
                    WindowViolation(
                        w.name,
                        LawStatus.UPPER_LAW_REFUTED,
                        w.predicted,
                        w.measured_us,
                        w.noise_us,
                        w.measured_us - w.predicted.hi,
                    )
                )
        if any(v.status == LawStatus.LOWER_LAW_REFUTED for v in viols):
            st = LawStatus.LOWER_LAW_REFUTED
        elif viols:
            st = LawStatus.UPPER_LAW_REFUTED
        else:
            st = LawStatus.CONSISTENT
        return cls(st, items, tuple(viols), l1, tot, l1 / tot if tot > 0.0 else 0.0)


@dataclass(frozen=True, slots=True)
class SpanCheck:
    """Wait-free span check: raw spans only check lower bound; wait_free enables upper check."""

    name: str
    predicted: Interval
    span_us: float
    noise_us: float
    wait_free: bool
    status: LawStatus
    lower_margin_us: float
    upper_margin_us: float | None

    @property
    def passed(self) -> bool:
        return self.status == LawStatus.CONSISTENT

    @classmethod
    def evaluate(
        cls,
        name: str,
        predicted: Interval,
        span_us: float,
        *,
        noise_us: float = 0.0,
        wait_free: bool = False,
    ) -> SpanCheck:
        validate_finite_number(span_us, "span_us")
        validate_finite_number(noise_us, "noise_us")
        if span_us < 0.0 or noise_us < 0.0:
            raise ValueError("span_us and noise_us must be nonnegative")
        lo_m = span_us - (predicted.lo - noise_us)
        hi_m = (predicted.hi + noise_us) - span_us if wait_free else None
        if lo_m < 0.0:
            st = LawStatus.LOWER_LAW_REFUTED
        elif hi_m is not None and hi_m < 0.0:
            st = LawStatus.UPPER_LAW_REFUTED
        else:
            st = LawStatus.CONSISTENT
        return cls(name, predicted, span_us, noise_us, wait_free, st, lo_m, hi_m)


@dataclass(frozen=True, slots=True)
class DifferentialCheck:
    """Uninstrumented ABBA differential soundness check against a predicted delta interval."""

    predicted_delta: DeltaInterval
    delta_silicon_us: float
    abba_noise_us: float
    status: LawStatus
    signed_residual_us: float

    @property
    def passed(self) -> bool:
        return self.status == LawStatus.CONSISTENT

    @classmethod
    def evaluate(
        cls,
        predicted_delta: DeltaInterval | Interval,
        delta_silicon_us: float,
        abba_noise_us: float,
    ) -> DifferentialCheck:
        validate_finite_number(delta_silicon_us, "delta_silicon_us")
        validate_finite_number(abba_noise_us, "abba_noise_us")
        if abba_noise_us < 0.0:
            raise ValueError("abba_noise_us must be nonnegative")
        pd = (
            predicted_delta
            if isinstance(predicted_delta, DeltaInterval)
            else DeltaInterval(predicted_delta.lo, predicted_delta.hi)
        )
        ok = pd.contains(delta_silicon_us, tol=abba_noise_us)
        st = LawStatus.CONSISTENT if ok else LawStatus.DELTA_REFUTED
        return cls(pd, delta_silicon_us, abba_noise_us, st, delta_silicon_us - pd.mid)

    @classmethod
    def from_abba(
        cls,
        predicted_delta: DeltaInterval | Interval,
        abba_samples: tuple[float, float, float, float],
    ) -> DifferentialCheck:
        a0, b0, b1, a1 = abba_samples
        delta_us = 0.5 * ((b0 + b1) - (a0 + a1))
        noise_us = max(abs(a1 - a0), abs(b1 - b0))
        return cls.evaluate(predicted_delta, delta_us, noise_us)


class CompFloorStatus(StrEnum):
    VALID = "valid"
    DCE_DETECTED = "dce_detected"


@dataclass(frozen=True, slots=True)
class CompFloorCheck:
    """DCE guard checking standalone compute-floor Main cycles preserve baseline Main cycles."""

    name: str
    baseline_main_cycles: float
    compfloor_main_cycles: float
    preserved_ratio: float
    min_preserved_ratio: float
    status: CompFloorStatus

    @property
    def passed(self) -> bool:
        return self.status == CompFloorStatus.VALID

    @classmethod
    def evaluate(
        cls,
        name: str,
        baseline_main_cycles: float,
        compfloor_main_cycles: float,
        *,
        min_preserved_ratio: float = 0.95,
    ) -> CompFloorCheck:
        validate_finite_number(baseline_main_cycles, "baseline_main_cycles")
        validate_finite_number(compfloor_main_cycles, "compfloor_main_cycles")
        validate_finite_number(min_preserved_ratio, "min_preserved_ratio")
        if baseline_main_cycles <= 0.0 or compfloor_main_cycles < 0.0:
            raise ValueError("baseline_main_cycles must be positive and compfloor nonnegative")
        if not (0.0 < min_preserved_ratio <= 1.0):
            raise ValueError("min_preserved_ratio must lie in (0.0, 1.0]")
        ratio = compfloor_main_cycles / baseline_main_cycles
        st = (
            CompFloorStatus.VALID
            if ratio + 1e-12 >= min_preserved_ratio
            else CompFloorStatus.DCE_DETECTED
        )
        return cls(
            name, baseline_main_cycles, compfloor_main_cycles, ratio, min_preserved_ratio, st
        )

    @classmethod
    def from_rlir(
        cls,
        name: str,
        baseline: RlirGraph,
        compfloor: RlirGraph,
        *,
        min_preserved_ratio: float = 0.95,
    ) -> CompFloorCheck:
        base_c = float(
            sum(
                max(0, c.end - c.begin)
                for c in baseline.commands
                if command_engine(c) == Engine.MAIN
            )
        )
        cf_c = float(
            sum(
                max(0, c.end - c.begin)
                for c in compfloor.commands
                if command_engine(c) == Engine.MAIN
            )
        )
        return cls.evaluate(name, base_c, cf_c, min_preserved_ratio=min_preserved_ratio)
