"""Unit-safe physical time quantities, intervals, rates, and overheads."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

__all__ = ["Duration", "Interval", "Overhead", "Rate"]

UNIT_TO_MICROSECONDS: tuple[tuple[str, float], ...] = (
    ("ns", 1e-3),
    ("us", 1.0),
    ("ms", 1e3),
    ("s", 1e6),
)


@dataclass(frozen=True, slots=True)
class Duration:
    """Nonnegative physical time quantity stored in microseconds."""

    ZERO: ClassVar[Duration]

    microseconds: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.microseconds) or self.microseconds < 0.0:
            raise ValueError(f"duration must be finite and nonnegative, got {self.microseconds!r}")

    @classmethod
    def parse(cls, text: str) -> Duration:
        """Parses a duration literal such as `'5s'`, `'250ms'`, `'40us'`, or `'12ns'`."""
        stripped = text.strip()
        for unit, scale in UNIT_TO_MICROSECONDS:
            if stripped.endswith(unit):
                number = stripped.removesuffix(unit).strip()
                try:
                    value = float(number)
                except ValueError as exc:
                    raise ValueError(f"invalid duration literal: {text!r}") from exc
                return cls(value * scale)
        raise ValueError(f"invalid duration literal: {text!r}")

    @classmethod
    def from_nanoseconds(cls, value: float) -> Duration:
        return cls(value * 1e-3)

    @classmethod
    def from_microseconds(cls, value: float) -> Duration:
        return cls(value)

    @classmethod
    def from_milliseconds(cls, value: float) -> Duration:
        return cls(value * 1e3)

    @classmethod
    def from_ticks(cls, ticks: int) -> Duration:
        """Converts integer nanosecond solver ticks back to `Duration`."""
        return cls(ticks / 1000)

    def to_ticks(self) -> int:
        """Converts `Duration` to integer nanosecond solver ticks."""
        return int(round(self.microseconds * 1000))

    @property
    def nanoseconds(self) -> float:
        return self.microseconds * 1e3

    @property
    def milliseconds(self) -> float:
        return self.microseconds * 1e-3

    def __add__(self, other: Duration) -> Duration:
        return Duration(self.microseconds + other.microseconds)

    def __sub__(self, other: Duration) -> Duration:
        if self.microseconds < other.microseconds:
            raise ValueError(
                f"duration subtraction underflow: {self.microseconds}us < {other.microseconds}us"
            )
        return Duration(self.microseconds - other.microseconds)

    def __mul__(self, scale: float) -> Duration:
        return Duration(self.microseconds * scale)

    def __rmul__(self, scale: float) -> Duration:
        return self * scale

    def __truediv__(self, other: Duration) -> float:
        return self.microseconds / other.microseconds

    def __lt__(self, other: Duration) -> bool:
        return self.microseconds < other.microseconds

    def __le__(self, other: Duration) -> bool:
        return self.microseconds <= other.microseconds

    def __gt__(self, other: Duration) -> bool:
        return self.microseconds > other.microseconds

    def __ge__(self, other: Duration) -> bool:
        return self.microseconds >= other.microseconds


Duration.ZERO = Duration(0.0)


@dataclass(frozen=True, slots=True)
class Interval:
    """Time interval `[lower, upper]` (`lower <= upper`) closed under max-plus arithmetic."""

    ZERO: ClassVar[Interval]

    lower: Duration
    upper: Duration

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            lo, hi = self.lower.microseconds, self.upper.microseconds
            raise ValueError(f"interval lower ({lo}us) > upper ({hi}us)")

    @property
    def midpoint(self) -> Duration:
        return Duration(0.5 * (self.lower.microseconds + self.upper.microseconds))

    def __add__(self, other: Interval) -> Interval:
        return Interval(self.lower + other.lower, self.upper + other.upper)

    def __sub__(self, other: Interval) -> Interval:
        # Clamps negative endpoints to zero because Duration is nonnegative.
        lo = max(0.0, self.lower.microseconds - other.upper.microseconds)
        hi = max(0.0, self.upper.microseconds - other.lower.microseconds)
        return Interval(Duration(lo), Duration(hi))

    def __mul__(self, scale: float) -> Interval:
        return Interval(self.lower * scale, self.upper * scale)

    def __rmul__(self, scale: float) -> Interval:
        return self * scale

    def __contains__(self, value: Duration) -> bool:
        return self.lower <= value <= self.upper

    def add(self, other: Interval) -> Interval:
        return self + other

    def max(self, other: Interval) -> Interval:
        return Interval(max(self.lower, other.lower), max(self.upper, other.upper))

    def sub(self, other: Interval) -> Interval:
        return self - other

    def max_abs(self, other: Interval) -> Duration:
        d1 = abs(self.upper.microseconds - other.lower.microseconds)
        d2 = abs(other.upper.microseconds - self.lower.microseconds)
        return Duration(max(d1, d2))

    def contains(self, value: Duration) -> bool:
        return value in self


Interval.ZERO = Interval(Duration.ZERO, Duration.ZERO)


@dataclass(frozen=True, slots=True)
class Rate:
    """Throughput in units per second paired with relative uncertainty tolerance."""

    nominal: float
    tolerance: float
    peak: float | None = None

    def capped(self, ceiling: float) -> Rate:
        """Returns a copy whose upper rate bound is capped at physical `ceiling`."""
        return replace(self, peak=ceiling)

    def time(self, work: float, *, cap: float | None = None) -> Interval:
        """Converts `work` volume at this bounded rate into a microsecond `Interval`."""
        if work <= 0.0:
            return Interval.ZERO
        ceiling = cap if cap is not None else self.peak
        hi_rate = self.nominal * (1.0 + self.tolerance)
        hi_rate = min(hi_rate, ceiling) if ceiling is not None else hi_rate
        lo_rate = max(1e-9, self.nominal * (1.0 - self.tolerance))
        return Interval(Duration((work / hi_rate) * 1e6), Duration((work / lo_rate) * 1e6))

    def __mul__(self, factor: float) -> Rate:
        return Rate(self.nominal * factor, self.tolerance, self.peak)

    def __rmul__(self, factor: float) -> Rate:
        return self * factor

    def __rtruediv__(self, work: float) -> Interval:
        return self.time(work)


@dataclass(frozen=True, slots=True)
class Overhead:
    """Fixed latency paired with symmetric uncertainty half-width."""

    nominal: Duration
    tolerance: Duration

    @property
    def interval(self) -> Interval:
        """Converts symmetric fixed latency into a nonnegative microsecond `Interval`."""
        lo = max(0.0, self.nominal.microseconds - self.tolerance.microseconds)
        hi = self.nominal.microseconds + self.tolerance.microseconds
        return Interval(Duration(lo), Duration(hi))

    def __mul__(self, count: float) -> Interval:
        return self.interval * count

    def __rmul__(self, count: float) -> Interval:
        return self.interval * count
