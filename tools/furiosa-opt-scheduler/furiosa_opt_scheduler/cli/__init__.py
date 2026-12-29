from __future__ import annotations

from collections.abc import Sequence

from .app import run_cli
from .io import ExitCode

__all__ = ["main", "ExitCode", "run_cli"]


def main(argv: Sequence[str] | None = None) -> ExitCode:
    return run_cli(argv)
