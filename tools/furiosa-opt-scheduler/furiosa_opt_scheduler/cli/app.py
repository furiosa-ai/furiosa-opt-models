"""Cyclopts CLI wiring and top-level dispatcher over `ScheduleCommands` and `RefineCommands`."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from cyclopts import App
from cyclopts.exceptions import CycloptsError

from ..result import Err, Ok, Result
from .commands import (
    DEFAULT_OUTS,
    DEFAULT_RUN,
    CliResult,
    OptOutputs,
    RefineCommands,
    RunOpts,
    ScheduleCommands,
)
from .direct import optimize_visa
from .io import CliError, ExitCode

__all__ = [
    "CliResult",
    "OptOutputs",
    "RefineCommands",
    "RunOpts",
    "ScheduleCommands",
    "analyze",
    "app",
    "certify",
    "compare",
    "diagnose",
    "diff",
    "optimize",
    "optimize_visa",
    "run_cli",
]

app = App(
    name="furiosa-opt-scheduler",
    help="Global schedule search, inductive certification, floor analysis, and trace diff.",
)


@app.command
def optimize(
    *, schedule: Path, visa: Path, opts: RunOpts = DEFAULT_RUN, outputs: OptOutputs = DEFAULT_OUTS
) -> Result[CliResult, CliError]:
    """Runs `solve -> certify -> emit_rust`, optionally writing `--rust-out` and `--ir-out`."""
    return ScheduleCommands.optimize(schedule=schedule, visa=visa, opts=opts, outputs=outputs)


app.command(optimize_visa)


@app.command
def certify(
    *, schedule: Path, visa: Path, candidate: Path | None = None, opts: RunOpts = DEFAULT_RUN
) -> Result[CliResult, CliError]:
    """Independently certifies solved schedule (or `--candidate`) via TCB `certify`."""
    return ScheduleCommands.certify(schedule=schedule, visa=visa, candidate=candidate, opts=opts)


@app.command
def analyze(
    *, schedule: Path, visa: Path, dm_scale: float = 1.0, opts: RunOpts = DEFAULT_RUN
) -> Result[CliResult, CliError]:
    """Computes `F0..F4` floor hierarchy and optional counterfactual DM relaxation."""
    return ScheduleCommands.analyze(schedule=schedule, visa=visa, dm_scale=dm_scale, opts=opts)


@app.command
def compare(
    *, schedule: Path, visa: Path, trace: Path, opts: RunOpts = DEFAULT_RUN
) -> Result[CliResult, CliError]:
    """Joins predicted `Timeline` spans against a silicon `Trace` TSV by `OpId`."""
    return RefineCommands.compare(schedule=schedule, visa=visa, trace=trace, opts=opts)


@app.command
def diff(*, upper: Path, lower: Path, chips: int = 1) -> Result[CliResult, CliError]:
    """Runs `OpId`-keyed physical conservation diff across adjacent IR stages."""
    return RefineCommands.diff(upper=upper, lower=lower, chips=chips)


@app.command
def diagnose(
    *, trace: Path, floor_us: float = 0.0, cluster: int = 0
) -> Result[CliResult, CliError]:
    """Emits 100%-conserved critical-path errors and lock-step witnesses from a silicon trace."""
    return RefineCommands.diagnose(trace=trace, floor_us=floor_us, cluster=cluster)


def run_cli(argv: Sequence[str] | None = None) -> ExitCode:
    """Dispatches CLI `argv`, prints stdout/stderr, and returns `ExitCode`."""
    try:
        res: object = app(
            list(argv) if argv is not None else None,
            exit_on_error=False,
            print_error=False,
            result_action="return_value",
        )
    except CycloptsError as exc:
        print(str(exc), file=sys.stderr)
        return ExitCode.INPUT_ERROR
    match res:
        case Ok(CliResult() as val):
            sys.stdout.write(val.text)
            return val.code
        case Err(CliError() as err):
            print(f"error: {err.message}", file=sys.stderr)
            return err.code
        case _:
            return ExitCode.OK
