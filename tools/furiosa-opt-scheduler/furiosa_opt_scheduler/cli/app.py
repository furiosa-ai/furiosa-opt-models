from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, assert_never

from cyclopts import App, Parameter
from cyclopts.exceptions import CycloptsError
from pydantic import ValidationError

from ..ir.graph import Graph
from ..ir.plan import Plan, Undecided
from ..optimization.csp.benders import SearchError
from ..result import Err, Ok
from ..search.curve import Curve
from ..search.solve import solve
from .direct import price, verify
from .io import CliError, CliResult, ExitCode

__all__ = ["app", "run_cli", "solve_plan"]
app = App(name="furiosa-opt-scheduler")
app.command(price)
app.command(verify)


@app.command(name="solve")
def solve_plan(
    *, source: Annotated[Path, Parameter(name="--in")], out: Path
) -> Ok[CliResult] | Err[CliError]:
    """Choose legal placements and write the decided plan with its finite-domain certificate."""
    try:
        data = source.read_bytes()
        try:
            plan = Plan[Undecided].model_validate_json(data)
        except ValidationError:
            plan = Graph.model_validate_json(data)
        result = solve(plan)
        out.write_text(result.model_dump_json(indent=2) + "\n")
    except (OSError, ValueError) as exc:
        return Err(CliError(ExitCode.INPUT_ERROR, str(exc)))
    except SearchError as exc:
        return Err(CliError(ExitCode.INFEASIBLE, str(exc)))
    if isinstance(result, Curve):
        return Ok(CliResult(f"{result.axis}: crossings {result.crossings}\n"))
    return Ok(CliResult(f"{result.proof.lower_us} <= OPT <= {result.proof.upper_us} us\n"))


def run_cli(argv: Sequence[str] | None = None) -> ExitCode:
    """Dispatches CLI `argv`, prints stdout/stderr, and returns `ExitCode`."""
    try:
        res: Ok[CliResult] | Err[CliError] | None = app(
            list(argv) if argv is not None else None,
            exit_on_error=False,
            print_error=False,
            result_action="return_value",
        )
    except CycloptsError as exc:
        print(str(exc), file=sys.stderr)
        return ExitCode.INPUT_ERROR
    match res:
        case Ok(val):
            sys.stdout.write(val.text)
            return val.code
        case Err(err):
            print(f"error: {err.message}", file=sys.stderr)
            return err.code
        case None:
            return ExitCode.OK
    assert_never(res)
