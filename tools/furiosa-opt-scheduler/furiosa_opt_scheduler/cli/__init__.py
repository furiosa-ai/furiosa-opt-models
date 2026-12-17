"""Command-line interface (`optimize`, `certify`, `analyze`, `compare`, `diff`)."""

from __future__ import annotations

from collections.abc import Sequence

from . import app as app_mod
from . import io
from .app import (
    CliResult,
    OptOutputs,
    RunOpts,
    analyze,
    app,
    certify,
    compare,
    diff,
    optimize,
    run_cli,
)
from .io import CliError, ExitCode, RunContext

__all__ = [
    "CliError", "CliResult", "ExitCode", "OptOutputs", "RunContext", "RunOpts",
    "analyze", "app", "app_mod", "certify", "compare", "diff", "io", "main",
    "optimize", "run_cli",
]  # fmt: skip


def main(argv: Sequence[str] | None = None) -> ExitCode:
    """Entry point registered as `furiosa-opt-scheduler` and `furiosa-opt-schedule`."""
    return run_cli(argv)
