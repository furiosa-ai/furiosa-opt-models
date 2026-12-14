"""Stage 1 CLI subapp (`scheduler {solve, analyze}`) for synthesis and floor analysis."""

from __future__ import annotations

import math

from cyclopts import App

from .. import search
from ..cost import Shape
from ..ir import schedule
from ..machine import Compiler, Duration, Machine
from ..result import Err, Ok, Result
from .inputs import (
    DEFAULT_SCOPE,
    AnalysisOutcome,
    AxisSpec,
    Budget,
    CliError,
    CliOutput,
    ExitCode,
    RenderedSchedule,
    RunScope,
    ScheduleInput,
    VisaInput,
    resolve_schedule,
)

__all__ = ["analyze", "app", "solve"]

app = App(
    name="scheduler",
    help="Synthesize verified Rust schedules and analyze floor bottlenecks.",
)


def resolve_target(chips: int, sram_reserve: float) -> Result[Machine | search.Target, CliError]:
    """Validates `sram_reserve` in `[0, 1)` and returns `Machine` or `(Machine, Compiler)`."""
    if not math.isfinite(sram_reserve) or not (0.0 <= sram_reserve < 1.0):
        return Err(CliError(ExitCode.INPUT_ERROR, f"invalid sram_reserve: {sram_reserve!r}"))
    machine = Machine(chips=chips)
    if sram_reserve > 0.0:
        return Ok(search.Target(machine, Compiler(sram_reserve=sram_reserve)))
    return Ok(machine)


@app.command
def solve(
    source: ScheduleInput | None = None,
    *,
    visa: VisaInput,
    budget: Budget | None = None,
    axis: AxisSpec = (),
    sram_reserve: float = 0.0,
) -> Result[CliOutput, CliError]:
    """Reads `ScheduleIr` (stdin or `source`) + `--visa` and returns rendered Rust `forward`."""
    match resolve_schedule(source):
        case Err() as err:
            return err
        case Ok(sched_ir):
            pass
    match resolve_target(sched_ir.chips, sram_reserve):
        case Err() as err:
            return err
        case Ok(target):
            pass
    envelope = search.Envelope(axis)
    time_budget = budget or Duration(5_000_000.0)
    outcome = search.solve(sched_ir, visa, envelope, target, time_budget)
    match outcome:
        case search.ProvenInfeasible():
            msg = f"infeasible: {', '.join(outcome.constraints)}"
            return Err(CliError(ExitCode.INFEASIBLE, msg))
        case search.Unknown():
            msg = f"unknown: budget exhausted (lower_bound={outcome.lower_bound:.4f})"
            return Err(CliError(ExitCode.UNKNOWN, msg))
        case search.ModelInvalid():
            return Err(CliError(ExitCode.MODEL_INVALID, f"model invalid: {outcome.reason}"))
        case search.Optimal() | search.Bounded():
            match search.verify(outcome, sched_ir, visa, envelope, target):
                case Err(err):
                    msg = f"verification failed ({err.site}): {err.reason}"
                    return Err(CliError(ExitCode.VERIFICATION_FAILED, msg))
                case Ok(certified):
                    return Ok(RenderedSchedule(text=schedule.render(certified.schedule)))


@app.command
def analyze(
    source: ScheduleInput | None = None,
    *,
    visa: VisaInput,
    budget: Budget | None = None,
    dm_scale: float = 1.0,
    scope: RunScope = DEFAULT_SCOPE,
) -> Result[CliOutput, CliError]:
    """Computes `F0..F4` floor hierarchy intervals and optional DM counterfactual relaxation."""
    match resolve_schedule(source):
        case Err() as err:
            return err
        case Ok(sched_ir):
            pass
    if not math.isfinite(dm_scale) or dm_scale < 1.0:
        return Err(CliError(ExitCode.INPUT_ERROR, f"invalid dm_scale: {dm_scale!r}"))
    match resolve_target(sched_ir.chips, scope.sram_reserve):
        case Err() as err:
            return err
        case Ok(target):
            pass
    env = search.Envelope(scope.axis)
    shape = Shape(tuple((entry.axis, entry.span.stop - 1) for entry in env.axes))
    time_budget = budget or Duration(5_000_000.0)
    ladder: search.FloorHierarchy | None = None
    match search.hierarchy(sched_ir, visa, shape, target, time_budget):
        case Err(err):
            if dm_scale == 1.0 or err.kind is not search.ViolationKind.INFEASIBLE:
                code = (
                    ExitCode.INFEASIBLE
                    if err.kind is search.ViolationKind.INFEASIBLE
                    else ExitCode.VERIFICATION_FAILED
                )
                return Err(CliError(code, f"hierarchy error ({err.site}): {err.reason}"))
        case Ok(ok_ladder):
            ladder = ok_ladder
    counterfactual: search.Counterfactual | None = None
    if dm_scale != 1.0:
        spec = search.RelaxSpec("dm_scale", dm_scale, (), time_budget)
        try:
            counterfactual = search.relax(sched_ir, visa, env, target, spec)
        except ValueError as exc:
            return Err(CliError(ExitCode.INFEASIBLE, str(exc)))
    return Ok(AnalysisOutcome(hierarchy=ladder, counterfactual=counterfactual))
