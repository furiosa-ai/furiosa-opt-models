"""Command-line interface (`optimize`, `optimize-visa`, `certify`, `analyze`, `compare`, `diff`)."""

from __future__ import annotations

from collections.abc import Sequence

from . import app as app_mod
from . import commands, io, schemas
from .app import (
    CliResult,
    OptOutputs,
    RefineCommands,
    RunOpts,
    ScheduleCommands,
    analyze,
    app,
    certify,
    compare,
    diff,
    optimize,
    optimize_visa,
    run_cli,
)
from .io import CliError, ExitCode, RunContext
from .schemas import AnalyzeReport, CertifyReport, CompareReport, DiffReport

__all__ = [
    "AnalyzeReport",
    "CertifyReport",
    "CliError",
    "CliResult",
    "CompareReport",
    "DiffReport",
    "ExitCode",
    "OptOutputs",
    "RefineCommands",
    "RunContext",
    "RunOpts",
    "ScheduleCommands",
    "analyze",
    "app",
    "app_mod",
    "certify",
    "commands",
    "compare",
    "diff",
    "io",
    "main",
    "optimize",
    "optimize_visa",
    "run_cli",
    "schemas",
]


def main(argv: Sequence[str] | None = None) -> ExitCode:
    """Entry point registered as `furiosa-opt-scheduler` and `furiosa-opt-schedule`."""
    return run_cli(argv)
