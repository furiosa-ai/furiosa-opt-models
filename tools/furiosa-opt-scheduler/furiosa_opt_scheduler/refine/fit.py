"""Bounded physical rate calibration and edited-schedule classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from .. import cost
from ..cost import Timeline
from ..ir.rl import RlIr
from ..ir.schedule import ScheduleIr, SsaSchedule, to_schedule_ir
from ..ir.visa import VisaIr
from ..machine import Duration, Interval, Machine
from ..optimization import minimize_box
from ..result import Err
from ..search import Bounded, ModelInvalid, Optimal, Outcome, ProvenInfeasible, Unknown
from . import error
from .measure import Measurement

__all__ = [
    "Classification", "EditComparison", "FitResult", "Verdict", "classify", "fit", "rolled_trips",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class FitResult:
    """Calibrated `Machine` plus residual refutations or admission rejection diagnostics."""

    machine: Machine
    explained: bool
    remaining_windows: tuple[str, ...]
    rejected_reasons: tuple[str, ...] = ()


class Classification(StrEnum):
    """Exhaustive diagnosis for an edited schedule that outperforms the baseline."""

    WITHIN_NOISE = "within_noise"
    MACHINE_ERROR = "machine_error"
    COVERAGE_GAP = "coverage_gap"
    SOLVER_GAP = "solver_gap"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class EditComparison:
    """Pairs an edited schedule and its lowered VISA with edited and baseline measurements."""

    edited: ScheduleIr | SsaSchedule
    edited_visa: VisaIr
    edited_measurement: Measurement
    base_measurement: Measurement


@dataclass(frozen=True, slots=True)
class Verdict:
    """Classification verdict, predicted timeline, and follow-up guidance for an edit."""

    classification: Classification
    edited_timeline: Timeline[ScheduleIr]
    detail: str
    hypotheses: tuple[str, ...] = ()
    suggested_experiment: str = ""


def fit(
    samples: Sequence[tuple[RlIr, Measurement]],
    machine: Machine,
    *,
    loop_axis: str | None = None,
    trips: int | None = None,
) -> FitResult:
    """Admits verified RLIR samples and recalibrates `Machine` rates under physical ceilings."""
    rejected = tuple(
        reason
        for rlir, _ in samples
        if isinstance(checked := rlir.require_complete(), Err)
        for reason in checked.error
    )
    if rejected:
        return FitResult(
            machine=machine, explained=False, remaining_windows=(), rejected_reasons=rejected
        )

    scaled = tuple(
        (rlir, meas, rolled_trips(rlir, meas, loop_axis, trips)) for rlir, meas in samples
    )

    def sample_loss(candidate: Machine) -> float:
        def one_loss(rlir: RlIr, meas: Measurement, mult: int) -> float:
            timeline = cost.estimate(rlir, meas.shape, candidate)
            obs = meas.device.microseconds
            total_err = (((timeline.total * mult).midpoint.microseconds - obs) / max(obs, 1.0)) ** 2
            win_err = sum(
                (((win_iv * mult).midpoint.microseconds - w_obs) / max(w_obs, 1.0)) ** 2
                for win in meas.windows
                if (win_iv := error.window_interval(win.name, timeline.spans)) is not None
                for w_obs in (win.elapsed.microseconds,)
            )
            return total_err + win_err

        return sum(one_loss(rlir, meas, mult) for rlir, meas, mult in scaled)

    if scaled:
        best = minimize_box(
            lambda vec: sample_loss(machine.with_rates(vec)),
            tuple(rate.nominal for rate in machine.rates()),
            machine.rate_bounds(),
            rounds=3,
        )
        current = machine.with_rates(best)
    else:
        current = machine

    remaining = tuple(
        dict.fromkeys(
            ref.site
            for rlir, meas, mult in scaled
            if isinstance(
                res := error.refute(meas, cost.estimate(rlir, meas.shape, current), trips=mult),
                Err,
            )
            for ref in res.error
        )
    )
    return FitResult(machine=current, explained=not remaining, remaining_windows=remaining)


def rolled_trips(
    rlir: RlIr, meas: Measurement, loop_axis: str | None = None, trips: int | None = None
) -> int:
    """Resolves the rolled loop multiplier from explicit trips, `loop_axis`, or `RlIr`."""
    if trips is not None:
        if trips < 1:
            raise ValueError(f"trips must be >= 1: {trips!r}")
        return trips
    if loop_axis is not None:
        axes = dict(meas.shape.axes)
        if loop_axis in axes:
            return max(1, axes[loop_axis])
    if rlir.loop_trips is None:
        raise ValueError(f"unsupported loop structure in {rlir.function!r}")
    return rlir.loop_trips


def classify(
    outcome: Outcome,
    comparison: EditComparison,
    machine: Machine,
) -> Verdict:
    """Classifies a faster manually edited schedule into an exhaustive verdict."""
    edited_m = comparison.edited_measurement
    base_m = comparison.base_measurement
    edited_ir = (
        to_schedule_ir(comparison.edited)
        if isinstance(comparison.edited, SsaSchedule)
        else comparison.edited
    )
    timeline = cost.estimate(edited_ir, edited_m.shape, machine, visa=comparison.edited_visa)
    speedup = base_m.device.microseconds - edited_m.device.microseconds
    noise_band = (base_m.noise + edited_m.noise).microseconds
    if speedup <= noise_band:
        return Verdict(
            Classification.WITHIN_NOISE,
            timeline,
            f"speedup {speedup:.3f}us <= combined noise {noise_band:.3f}us",
        )

    band = Interval(
        Duration(max(0.0, timeline.total.lower.microseconds - edited_m.noise.microseconds)),
        timeline.total.upper + edited_m.noise,
    )
    obs = edited_m.device
    if obs not in band:
        return Verdict(
            Classification.MACHINE_ERROR,
            timeline,
            f"observed {obs.microseconds:.3f}us outside predicted "
            f"[{band.lower.microseconds:.3f}, {band.upper.microseconds:.3f}]us",
        )

    is_bnd = isinstance(outcome, Bounded | Unknown)
    alt = "solver_gap: Bounded dual-primal gap" if is_bnd else "coverage_gap: beats solver optimum"
    if obs not in timeline.total:
        hyps = (
            "machine_error: observed time lies in noise fringe outside model interval",
            alt,
            *(("coverage_gap: edit may lie outside modeled choices",) if is_bnd else ()),
        )
        return Verdict(
            Classification.AMBIGUOUS,
            timeline,
            f"observed {obs.microseconds:.3f}us lies in noise fringe of "
            f"[{timeline.total.lower.microseconds:.3f}, {timeline.total.upper.microseconds:.3f}]us",
            hypotheses=hyps,
            suggested_experiment=(
                "Repeat ABBA with >= 4x samples to shrink noise below model boundary."
            ),
        )
    if speedup <= 1.5 * noise_band:
        return Verdict(
            Classification.AMBIGUOUS,
            timeline,
            f"speedup {speedup:.3f}us is marginal vs noise band {noise_band:.3f}us",
            hypotheses=("within_noise: speedup overlaps 1.5x measurement noise", alt),
            suggested_experiment="Repeat ABBA with >= 4x iterations to exceed 2x noise.",
        )
    if edited_m.windows and error.window_mismatch(edited_m, timeline.spans):
        return Verdict(
            Classification.AMBIGUOUS,
            timeline,
            "per-window residuals fail despite matching whole-step total",
            hypotheses=("machine_error: opposing window errors cancel in total", alt),
            suggested_experiment="Run `refiner diff` and benchmark failing barrier windows.",
        )

    match outcome:
        case Optimal():
            msg = "solver proved Optimal in modeled space, yet valid edit is faster"
            return Verdict(Classification.COVERAGE_GAP, timeline, msg)
        case ProvenInfeasible():
            msg = "solver proved ProvenInfeasible, yet valid edit ran faster on device"
            return Verdict(Classification.COVERAGE_GAP, timeline, msg)
        case Bounded():
            msg = "solver stopped Bounded before closing dual-primal gap"
            return Verdict(Classification.SOLVER_GAP, timeline, msg)
        case Unknown():
            msg = "solver exhausted budget (Unknown) without finding a feasible schedule"
            return Verdict(Classification.SOLVER_GAP, timeline, msg)
        case ModelInvalid():
            return Verdict(
                Classification.AMBIGUOUS,
                timeline,
                f"solver rejected model as invalid: {outcome.reason}",
                hypotheses=("solver_bug: CP-SAT model construction failed",),
                suggested_experiment="Fix the invalid CP-SAT model before attributing speedup.",
            )
