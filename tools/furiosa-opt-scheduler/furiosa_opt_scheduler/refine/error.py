"""Interval residuals, suboptimality bounds, per-window refutation, and error summaries."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ..cost import Shape, Span, Timeline
from ..ir.rl import RlIr
from ..machine import Duration, Interval
from ..result import Err, Ok, Result
from .measure import Measurement, Refutation

__all__ = [
    "RefutationScope",
    "SignedInterval",
    "Summary",
    "delta_error",
    "ranking_accuracy",
    "refute",
    "residual",
    "suboptimality",
    "summarize",
    "window_interval",
    "window_mismatch",
]


class RefutationScope(StrEnum):
    """Refutation site scope (`total` timeline or per-barrier `window`)."""

    TOTAL = "total"
    WINDOW = "window"


@dataclass(frozen=True, slots=True)
class SignedInterval:
    """Signed microsecond interval `[lower, upper]` for stage residuals `lower - upper`."""

    lower: float
    upper: float

    @property
    def max_abs(self) -> Duration:
        return Duration(max(abs(self.lower), abs(self.upper)))


@dataclass(frozen=True, slots=True)
class Summary:
    """Four-metric fidelity summary pairing weighted, median, and max error with worst shape."""

    weighted: float
    median: float
    max: float
    worst_shape: Shape


def residual(upper: Interval, lower: Interval) -> SignedInterval:
    """Computes the exact interval residual `lower - upper` without clamping negative deltas."""
    return SignedInterval(
        lower=lower.lower.microseconds - upper.upper.microseconds,
        upper=lower.upper.microseconds - upper.lower.microseconds,
    )


def suboptimality(
    solver_gap: Duration,
    residuals: Sequence[SignedInterval | Interval],
) -> Duration:
    """Bounds worst-case device suboptimality via `solver_gap + 2 * sum(max_abs(r))`."""
    total_abs = sum(
        r.max_abs.microseconds
        if isinstance(r, SignedInterval)
        else max(abs(r.lower.microseconds), abs(r.upper.microseconds))
        for r in residuals
    )
    return Duration(solver_gap.microseconds + 2.0 * total_abs)


def refute(
    measured: Measurement,
    predicted: Timeline[RlIr],
    *,
    trips: int = 1,
) -> Result[Measurement, tuple[Refutation, ...]]:
    """Checks every barrier-delimited window and total interval against `predicted +- noise`."""
    if trips < 1:
        raise ValueError(f"trips must be >= 1: {trips!r}")
    total_fail = check_interval(
        RefutationScope.TOTAL, measured.device, predicted.total * trips, measured.noise
    )
    win_fails = tuple(
        fail
        for win in measured.windows
        if (
            fail := (
                Refutation(
                    f"window {win.name!r} absent from predicted timeline",
                    f"{RefutationScope.WINDOW}:{win.name}",
                )
                if (pred_win := window_interval(win.name, predicted.spans)) is None
                else check_interval(
                    f"{RefutationScope.WINDOW}:{win.name}",
                    win.elapsed,
                    pred_win * trips,
                    measured.noise,
                )
            )
        )
        is not None
    )
    failures = (*((total_fail,) if total_fail is not None else ()), *win_fails)
    return Err(failures) if failures else Ok(measured)


def summarize(samples: Sequence[tuple[Interval, Measurement]]) -> Summary:
    """Computes `(weighted, median, max, worst_shape)` over a non-empty sequence of samples."""
    if not samples:
        raise ValueError("samples must be non-empty")

    errors = tuple(
        (
            abs_err,
            actual,
            abs_err / actual if actual > 0.0 else (0.0 if abs_err == 0.0 else float("inf")),
            measured.shape,
        )
        for predicted, measured in samples
        for actual in (measured.device.microseconds,)
        for abs_err in (abs(actual - predicted.midpoint.microseconds),)
    )
    total_abs = sum(err for err, _, _, _ in errors)
    total_actual = sum(actual for _, actual, _, _ in errors)
    rel_errors = tuple(rel for _, _, rel, _ in errors)
    _, _, max_rel, worst_shape = max(errors, key=lambda entry: entry[2])
    weighted = (
        total_abs / total_actual
        if total_actual > 0.0
        else (0.0 if total_abs == 0.0 else float("inf"))
    )
    return Summary(
        weighted=weighted,
        median=float(statistics.median(rel_errors)),
        max=max_rel,
        worst_shape=worst_shape,
    )


def ranking_accuracy(pairs: Sequence[tuple[Duration, Duration, Duration, Duration]]) -> float:
    """Fraction of `(pred_a, pred_b, meas_a, meas_b)` pairs with matching ordering direction."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    hits = sum(
        sign(pa.microseconds - pb.microseconds) == sign(ma.microseconds - mb.microseconds)
        for pa, pb, ma, mb in pairs
    )
    return hits / len(pairs)


def delta_error(pred_delta: float, meas_delta: float) -> float:
    """Relative counterfactual delta error `|pred_delta - meas_delta| / |meas_delta|`."""
    err = abs(pred_delta - meas_delta)
    denom = abs(meas_delta)
    if denom > 0.0:
        return err / denom
    return 0.0 if err == 0.0 else float("inf")


def window_mismatch(measured: Measurement, spans: tuple[Span, ...]) -> bool:
    """Returns `True` if any barrier window in `measured` falls outside `spans +- noise`."""
    return any(
        (pred_win := window_interval(win.name, spans)) is None
        or check_interval(
            f"{RefutationScope.WINDOW}:{win.name}", win.elapsed, pred_win, measured.noise
        )
        is not None
        for win in measured.windows
    )


def check_interval(
    site: str,
    observed: Duration,
    predicted: Interval,
    noise: Duration,
) -> Refutation | None:
    """Verifies `observed` falls within `predicted` widened symmetrically by `noise`."""
    band = Interval(
        Duration(max(0.0, predicted.lower.microseconds - noise.microseconds)),
        predicted.upper + noise,
    )
    if observed in band:
        return None
    return Refutation(
        f"observed {observed.microseconds:.3f}us outside "
        f"[{band.lower.microseconds:.3f}, {band.upper.microseconds:.3f}]us",
        site,
    )


def window_interval(name: str, spans: tuple[Span, ...]) -> Interval | None:
    """Computes the predicted `[lower, upper]` duration interval for `name` across `spans`."""
    matched = tuple(s for s in spans if s.origin == name)
    if not matched:
        return None
    start = Interval(
        min(s.start.lower for s in matched),
        min(s.start.upper for s in matched),
    )
    end = Interval(
        max(s.end.lower for s in matched),
        max(s.end.upper for s in matched),
    )
    return end - start


def sign(val: float) -> int:
    """Returns `-1`, `0`, or `1` matching the sign of `val`."""
    return -1 if val < 0.0 else (1 if val > 0.0 else 0)
