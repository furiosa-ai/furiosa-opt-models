"""Proof-carrying Interval(lo, hi) max-plus physics semiring and end-to-end bound ADT."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def validate_finite_number(value: float, label: str) -> None:
    if isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number")


@dataclass(frozen=True, slots=True)
class DeltaInterval:
    """Signed differential interval [lo, hi] produced by Interval.diff(baseline)."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        validate_finite_number(self.lo, "lo")
        validate_finite_number(self.hi, "hi")
        if self.lo > self.hi:
            raise ValueError(f"DeltaInterval requires lo <= hi, got [{self.lo}, {self.hi}]")

    @property
    def width(self) -> float:
        return self.hi - self.lo

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    def contains(self, value: float, tol: float = 0.0) -> bool:
        validate_finite_number(tol, "tol")
        if tol < 0.0:
            raise ValueError("tol must be nonnegative")
        if isinstance(value, bool) or not isfinite(value):
            return False
        return (self.lo - tol) <= value <= (self.hi + tol)


@dataclass(frozen=True, slots=True)
class Interval:
    """Nonnegative latency interval [lo, hi] closed under the monotone max-plus semiring."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        validate_finite_number(self.lo, "lo")
        validate_finite_number(self.hi, "hi")
        if self.lo < 0.0 or self.lo > self.hi:
            raise ValueError(f"Interval requires 0.0 <= lo <= hi, got [{self.lo}, {self.hi}]")

    @classmethod
    def point(cls, value: float) -> Interval:
        return cls(value, value)

    @classmethod
    def around(cls, value: float, rel: float) -> Interval:
        validate_finite_number(value, "value")
        validate_finite_number(rel, "rel")
        if value < 0.0 or not (0.0 <= rel < 1.0):
            raise ValueError("around requires value >= 0.0 and rel in [0.0, 1.0)")
        return cls(value * (1.0 - rel), value * (1.0 + rel))

    def add(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def max_with(self, other: Interval) -> Interval:
        return Interval(max(self.lo, other.lo), max(self.hi, other.hi))

    def scale(self, factor: float) -> Interval:
        validate_finite_number(factor, "factor")
        if factor < 0.0:
            raise ValueError("scale factor must be nonnegative")
        return Interval(self.lo * factor, self.hi * factor)

    @property
    def width(self) -> float:
        return self.hi - self.lo

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    @property
    def relative_width(self) -> float:
        return 0.0 if self.hi == 0.0 else (self.hi - self.lo) / self.mid

    def contains(self, value: float, tol: float = 0.0) -> bool:
        validate_finite_number(tol, "tol")
        if tol < 0.0:
            raise ValueError("tol must be nonnegative")
        if isinstance(value, bool) or not isfinite(value):
            return False
        return (self.lo - tol) <= value <= (self.hi + tol)

    def diff(self, baseline: Interval) -> DeltaInterval:
        return DeltaInterval(self.lo - baseline.hi, self.hi - baseline.lo)


@dataclass(frozen=True, slots=True)
class IntervalBound:
    """End-to-end physical enclosure l_phys <= min_x T_silicon(x) <= T_silicon(x*) <= u_phys."""

    program_name: str
    l_phys_us: float
    u_phys_us: float
    nominal_lb_us: float
    nominal_ub_us: float
    x_interval: Interval
    physical_envelope: Interval
    verified: bool

    @property
    def suboptimality_bound_us(self) -> float:
        return self.physical_envelope.width

    @property
    def gap_ratio(self) -> float:
        return self.u_phys_us / self.l_phys_us if self.l_phys_us > 1e-12 else 1.0
