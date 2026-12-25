from dataclasses import dataclass
from enum import IntEnum

__all__ = ["CliError", "ExitCode", "CliResult"]


class ExitCode(IntEnum):
    """Process exit codes returned by the CLI."""

    OK, INPUT_ERROR, INFEASIBLE, VERIFICATION_FAILED = 0, 1, 2, 3


@dataclass(frozen=True, slots=True)
class CliError:
    """Typed CLI error pairing an `ExitCode` with a human-readable message."""

    code: ExitCode
    message: str


@dataclass(frozen=True, slots=True)
class CliResult:
    """Rendered CLI text paired with its process `ExitCode`."""

    text: str
    code: ExitCode = ExitCode.OK
