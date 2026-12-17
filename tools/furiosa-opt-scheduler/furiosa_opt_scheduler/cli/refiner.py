"""Stages 2-4 CLI subapp (`refiner {refine, diff, fit, classify}`) for residuals and CEGIS."""

from __future__ import annotations

from cyclopts import App

from .. import cost, search
from ..ir import rl, visa
from ..ir.schedule import ScheduleIr
from ..machine import Duration, Interval, Machine
from ..refine import diff as refine_diff
from ..refine import error as refine_error
from ..refine import fit as refine_fit
from ..result import Err, Ok, Result
from .inputs import (
    Budget,
    CliError,
    CliOutput,
    ExitCode,
    IrInput,
    ProfileInput,
    RefineOutcome,
    RlInput,
    ScheduleInput,
    VisaInput,
    resolve_schedule,
)

__all__ = ["app", "classify", "diff", "fit", "refine"]

app = App(
    name="refiner",
    help="Diagnose stage residuals, calibrate machine parameters, and classify edits.",
)


@app.command
def refine(
    source: ScheduleInput,
    *,
    visa: VisaInput,
    rlir: RlInput,
    profile: ProfileInput,
    budget: Budget | None = None,
) -> Result[CliOutput, CliError]:
    """Runs Stages 2-4 structural diff, interval residuals, bounded fit, and optional re-solve."""
    if isinstance(loaded_res := resolve_schedule(source), Err):
        return loaded_res
    if isinstance(checked := rlir.require_complete(), Err):
        sample = "; ".join(checked.error[:3])
        msg = f"incomplete RLIR ({len(rlir.unsupported)} unsupported command(s)): {sample}"
        return Err(CliError(ExitCode.INPUT_ERROR, msg))

    sched_ir = loaded_res.value.schedule
    machine = Machine(chips=rlir.chips)
    structural = refine_diff.diff(sched_ir, visa, machine).combine(
        refine_diff.diff(visa, rlir, machine)
    )
    fit_res = refine_fit.fit(((rlir, profile),), machine)
    cal = fit_res.machine
    tl_sched = cost.estimate(sched_ir, profile.shape, cal, visa=visa)
    tl_visa = cost.estimate(visa, profile.shape, cal)
    tl_rl = cost.estimate(rlir, profile.shape, cal)
    r2 = refine_error.residual(tl_sched.total, tl_visa.total)
    r3 = refine_error.residual(tl_visa.total, tl_rl.total)
    meas_iv = Interval(
        Duration(max(0.0, profile.device.microseconds - profile.noise.microseconds)),
        profile.device + profile.noise,
    )
    trips = refine_fit.rolled_trips(rlir, profile)
    r4 = refine_error.residual(tl_rl.total * trips, meas_iv)

    re_solved, floor_ratio, solver_gap = False, None, Duration.ZERO
    if budget is not None:
        env = search.Envelope(())
        out = search.solve(sched_ir, visa, env, cal, budget)
        if isinstance(out, search.Optimal | search.Bounded):
            re_solved = True
            if isinstance(cert := search.certify(out, sched_ir, visa, env, cal), Ok):
                floor_ratio = cert.value.floor_ratio
            gap_ratio = max(0.0, out.certificate.primal_upper - out.certificate.dual_lower)
            solver_gap = Duration(gap_ratio * tl_sched.total.midpoint.microseconds)

    return Ok(
        RefineOutcome(
            diff=structural,
            fit=fit_res,
            stage2_residual=r2,
            stage3_residual=r3,
            stage4_residual=r4,
            suboptimality=refine_error.suboptimality(solver_gap, (r2, r3, r4)),
            re_solved=re_solved,
            floor_ratio=floor_ratio,
        )
    )


@app.command
def diff(*, upper: IrInput, lower: IrInput) -> Result[CliOutput, CliError]:
    """Computes origin-grouped structural conservation diffs between adjacent IRs."""
    match (upper, lower):
        case (ScheduleIr(), visa.VisaIr()):
            return Ok(refine_diff.diff(upper, lower, Machine(chips=lower.chips)))
        case (visa.VisaIr(), rl.RlIr()):
            checked = lower.require_complete().map(
                lambda _: refine_diff.diff(upper, lower, Machine(chips=lower.chips))
            )
            match checked:
                case Ok(result):
                    return Ok(result)
                case Err(unsupported):
                    sample = "; ".join(unsupported[:3])
                    count = len(lower.unsupported)
                    msg = f"incomplete RLIR ({count} unsupported command(s)): {sample}"
                    return Err(CliError(ExitCode.INPUT_ERROR, msg))
        case _:
            msg = (
                f"non-adjacent IR pair: ({type(upper).__name__}, {type(lower).__name__}); "
                "expected (ScheduleIr, VisaIr) or (VisaIr, RlIr)"
            )
            return Err(CliError(ExitCode.INPUT_ERROR, msg))


@app.command
def fit(*, rlir: RlInput, profile: ProfileInput) -> Result[CliOutput, CliError]:
    """Checks RLIR admission and per-window refutation, then fits `Machine` rates under ceilings."""
    return Ok(refine_fit.fit(((rlir, profile),), Machine(chips=rlir.chips)))


@app.command
def classify(
    *,
    base: ScheduleInput,
    edited: ScheduleInput,
    visa: VisaInput,
    base_profile: ProfileInput,
    edited_profile: ProfileInput,
) -> Result[CliOutput, CliError]:
    """Classifies a faster manually edited schedule (v1 SSA or legacy) into a CEGIS verdict."""
    if isinstance(base_res := resolve_schedule(base), Err):
        return base_res
    if isinstance(edit_res := resolve_schedule(edited), Err):
        return edit_res
    base_ir, edit_ir = base_res.value.schedule, edit_res.value.schedule
    envelope, machine = search.Envelope(()), Machine(chips=edit_ir.chips)
    outcome = search.solve(base_ir, visa, envelope, machine, Duration(5_000_000.0))
    comparison = refine_fit.EditComparison(edit_ir, visa, edited_profile, base_profile)
    return Ok(refine_fit.classify(outcome, comparison, machine))
