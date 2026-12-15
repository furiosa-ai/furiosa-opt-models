"""Stages 2-4 CLI subapp (`refiner {diff, fit, classify}`) for residuals and CEGIS."""

from __future__ import annotations

from cyclopts import App

from .. import search
from ..ir import rl, visa
from ..ir.schedule import ScheduleIr
from ..machine import Duration, Machine
from ..refine import diff as refine_diff
from ..refine import fit as refine_fit
from ..result import Err, Ok, Result
from .inputs import (
    CliError,
    CliOutput,
    ExitCode,
    IrInput,
    ProfileInput,
    RlInput,
    ScheduleInput,
    VisaInput,
)

__all__ = ["app", "classify", "diff", "fit"]

app = App(
    name="refiner",
    help="Diagnose stage residuals, calibrate machine parameters, and classify edits.",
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
    """Classifies a faster manually edited `ScheduleIr` into a CEGIS verdict."""
    envelope, machine = search.Envelope(()), Machine(chips=edited.chips)
    outcome = search.solve(base, visa, envelope, machine, Duration(5_000_000.0))
    comparison = refine_fit.EditComparison(edited, visa, edited_profile, base_profile)
    return Ok(refine_fit.classify(outcome, comparison, machine))
