"""Command-line interface registering symmetric `scheduler` and `refiner` subapps."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from cyclopts import App
from cyclopts.exceptions import CycloptsError

from ..refine.diff import StructuralDiff
from ..refine.fit import FitResult, Verdict
from ..result import Err, Ok
from . import inputs, refiner, scheduler
from .inputs import (
    AnalysisOutcome,
    CertifiedOutcome,
    CliError,
    CliOutput,
    ExitCode,
    LoadedSchedule,
    RefineOutcome,
    RenderedSchedule,
    serialize_json,
)
from .refiner import classify, diff, fit, refine
from .scheduler import analyze, certify, optimize, solve

__all__ = [
    "AnalysisOutcome",
    "CertifiedOutcome",
    "CliError",
    "CliOutput",
    "ExitCode",
    "LoadedSchedule",
    "RefineOutcome",
    "RenderedSchedule",
    "analyze",
    "certify",
    "classify",
    "cli",
    "diff",
    "fit",
    "inputs",
    "main",
    "optimize",
    "refine",
    "refiner",
    "scheduler",
    "solve",
]


def main(argv: Sequence[str] | None = None) -> ExitCode:
    """Entry point registered as `furiosa-opt-scheduler` and `furiosa-opt-schedule`."""
    tokens = list(argv) if argv is not None else None
    try:
        outcome: object = cli(
            tokens, exit_on_error=False, print_error=False, result_action="return_value"
        )
    except CycloptsError as exc:
        print(str(exc), file=sys.stderr)
        return ExitCode.INPUT_ERROR
    match outcome:
        case Ok(RenderedSchedule() as rendered):
            sys.stdout.write(rendered.text)
            if rendered.floor_ratio is not None:
                print(
                    f"floor_scope={rendered.floor_scope.value} "
                    f"floor_ratio={rendered.floor_ratio:.4f}",
                    file=sys.stderr,
                )
            return ExitCode.OK
        case Ok(StructuralDiff() as diff_res):
            sys.stdout.write(serialize_json(diff_res))
            return ExitCode.DRIFT_DETECTED if diff_res.has_drift else ExitCode.OK
        case Ok(FitResult() as fit_res):
            sys.stdout.write(serialize_json(fit_res))
            if fit_res.rejected_reasons:
                return ExitCode.INPUT_ERROR
            return ExitCode.OK if fit_res.explained else ExitCode.DRIFT_DETECTED
        case Ok(RefineOutcome() as ref_res):
            sys.stdout.write(serialize_json(ref_res))
            if ref_res.fit.rejected_reasons:
                return ExitCode.INPUT_ERROR
            has_gap = ref_res.diff.has_drift or not ref_res.fit.explained
            return ExitCode.DRIFT_DETECTED if has_gap else ExitCode.OK
        case Ok((AnalysisOutcome() | CertifiedOutcome() | Verdict()) as payload):
            sys.stdout.write(serialize_json(payload))
            return ExitCode.OK
        case Err(CliError() as err):
            print(err.message, file=sys.stderr)
            return err.code
        case _:
            return ExitCode.OK


cli = App(
    name="furiosa-opt-scheduler",
    help="Global schedule search and four-stage CEGIS refinement for RNGD.",
)
cli.command(scheduler.app)
cli.command(refiner.app)
