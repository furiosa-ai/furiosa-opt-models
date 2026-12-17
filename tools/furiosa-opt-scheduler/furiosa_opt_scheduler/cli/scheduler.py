"""Stage 1 CLI subapp (`scheduler {optimize, solve, certify, analyze}`) for synthesis and floors."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

from cyclopts import App, Parameter

from .. import search
from ..cost import Shape
from ..ir import schedule
from ..ir import visa as visa_mod
from ..machine import Compiler, Duration, Machine
from ..result import Err, Ok, Result
from . import inputs as inp
from .inputs import AxisSpec, Budget, RunScope, ScheduleInput, VisaInput

__all__ = ["DEFAULT_EMIT", "EmitTargets", "analyze", "app", "certify", "optimize", "solve"]

app = App(
    name="scheduler",
    help="Synthesize verified Rust schedules, certify witnesses, and analyze floor bottlenecks.",
)


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class EmitTargets:
    """Optional output file paths for certified v1 SSA JSON and unquoted Rust."""

    ssa_out: Path | None = None
    rust_out: Path | None = None


DEFAULT_EMIT = EmitTargets()


def resolve_target(
    chips: int, sram_reserve: float
) -> Result[Machine | search.Target, inp.CliError]:
    """Validates `sram_reserve` in `[0, 1)` and returns `Machine` or `(Machine, Compiler)`."""
    if not math.isfinite(sram_reserve) or not (0.0 <= sram_reserve < 1.0):
        return Err(
            inp.CliError(inp.ExitCode.INPUT_ERROR, f"invalid sram_reserve: {sram_reserve!r}")
        )
    machine = Machine(chips=chips)
    if sram_reserve > 0.0:
        return Ok(search.Target(machine, Compiler(sram_reserve=sram_reserve)))
    return Ok(machine)


def solve_outcome(
    loaded: inp.LoadedSchedule,
    visa_ir: visa_mod.VisaIr,
    envelope: search.Envelope,
    target: Machine | search.Target,
    budget: Duration,
) -> Result[search.Optimal | search.Bounded, inp.CliError]:
    """Runs `search.solve`, validating scoped `visa.Profile` on v1 SSA inputs."""
    if loaded.ssa is not None:
        visa_mod.Profile.from_visa(visa_ir)
    match search.solve(loaded.schedule, visa_ir, envelope, target, budget):
        case search.ProvenInfeasible(constraints=cons):
            return Err(inp.CliError(inp.ExitCode.INFEASIBLE, f"infeasible: {', '.join(cons)}"))
        case search.Unknown(lower_bound=lb):
            msg = f"unknown: budget exhausted (lower_bound={lb:.4f})"
            return Err(inp.CliError(inp.ExitCode.UNKNOWN, msg))
        case search.ModelInvalid(reason=reason):
            return Err(inp.CliError(inp.ExitCode.MODEL_INVALID, f"model invalid: {reason}"))
        case (search.Optimal() | search.Bounded()) as outcome:
            return Ok(outcome)


@app.command
def optimize(
    source: ScheduleInput | None = None,
    *,
    visa: VisaInput,
    budget: Budget | None = None,
    scope: RunScope = inp.DEFAULT_SCOPE,
    outputs: EmitTargets = DEFAULT_EMIT,
) -> Result[inp.CliOutput, inp.CliError]:
    """Synthesizes and certifies a schedule, emitting v1 SSA JSON + 4-method `Sequencer` Rust."""
    envelope = search.Envelope(scope.axis)
    time_budget = budget or Duration(5_000_000.0)

    def emit(
        certified: search.Certified, loaded: inp.LoadedSchedule
    ) -> Result[inp.CliOutput, inp.CliError]:
        if loaded.ssa is not None:
            emitted_ssa = schedule.to_ssa(certified.schedule, loaded.ssa)
            ssa_json: str | None = emitted_ssa.model_dump_json(indent=2) + "\n"
            rust_text = schedule.unquote_ssa(emitted_ssa)
        else:
            ssa_json, rust_text = None, schedule.unquote(certified.schedule)
        try:
            if outputs.ssa_out is not None:
                if ssa_json is None:
                    return Err(inp.CliError(inp.ExitCode.INPUT_ERROR, "--ssa-out needs v1 SSA"))
                outputs.ssa_out.write_text(ssa_json, encoding="utf-8")
            if outputs.rust_out is not None:
                outputs.rust_out.write_text(rust_text, encoding="utf-8")
        except OSError as exc:
            return Err(inp.CliError(inp.ExitCode.INPUT_ERROR, f"output write error: {exc}"))
        return Ok(
            inp.RenderedSchedule(rust_text, certified.floor_scope, certified.floor_ratio, ssa_json)
        )

    def run_opt(
        loaded: inp.LoadedSchedule, target: Machine | search.Target
    ) -> Result[inp.CliOutput, inp.CliError]:
        def check_emit(
            outcome: search.Optimal | search.Bounded,
        ) -> Result[inp.CliOutput, inp.CliError]:
            match search.certify(outcome, loaded.schedule, visa, envelope, target):
                case Err(err):
                    msg = f"verification failed ({err.site}): {err.reason}"
                    return Err(inp.CliError(inp.ExitCode.VERIFICATION_FAILED, msg))
                case Ok(certified):
                    return emit(certified, loaded)

        return solve_outcome(loaded, visa, envelope, target, time_budget).bind(check_emit)

    return inp.resolve_schedule(source).bind(
        lambda loaded: resolve_target(loaded.schedule.chips, scope.sram_reserve).bind(
            lambda target: run_opt(loaded, target)
        )
    )


@app.command
def solve(
    source: ScheduleInput | None = None,
    *,
    visa: VisaInput,
    budget: Budget | None = None,
    axis: AxisSpec = (),
    sram_reserve: float = 0.0,
) -> Result[inp.CliOutput, inp.CliError]:
    """Reads schedule JSON (v1 SSA or legacy) + `--visa` and returns rendered Rust `forward`."""
    return optimize(
        source, visa=visa, budget=budget, scope=RunScope(axis=axis, sram_reserve=sram_reserve)
    )


@app.command
def certify(
    source: ScheduleInput | None = None,
    *,
    visa: VisaInput,
    candidate: ScheduleInput | None = None,
    budget: Budget | None = None,
    scope: RunScope = inp.DEFAULT_SCOPE,
) -> Result[inp.CliOutput, inp.CliError]:
    """Runs independent TCB `search.certify()` on `source` or `--candidate`; non-zero on `Err`."""
    envelope = search.Envelope(scope.axis)
    time_budget = budget or Duration(5_000_000.0)

    def run_cert(
        loaded: inp.LoadedSchedule,
        cand: inp.LoadedSchedule | None,
        target: Machine | search.Target,
    ) -> Result[inp.CliOutput, inp.CliError]:
        def check_out(
            outcome: search.Optimal | search.Bounded,
        ) -> Result[inp.CliOutput, inp.CliError]:
            checked = replace(outcome, schedule=cand.schedule) if cand is not None else outcome
            match search.certify(checked, loaded.schedule, visa, envelope, target):
                case Err(err):
                    msg = f"verification failed ({err.site}): {err.reason}"
                    return Err(inp.CliError(inp.ExitCode.VERIFICATION_FAILED, msg))
                case Ok(cert):
                    bd = cert.solver_bound
                    out = inp.CertifiedOutcome(
                        cert.optimal, cert.floor_scope, cert.floor_ratio, bd.lower, bd.upper
                    )
                    return Ok(out)

        return solve_outcome(loaded, visa, envelope, target, time_budget).bind(check_out)

    cand_res: Result[inp.LoadedSchedule | None, inp.CliError] = (
        Ok(None) if candidate is None else inp.resolve_schedule(candidate).map(lambda c: c)
    )
    return inp.resolve_schedule(source).bind(
        lambda loaded: cand_res.bind(
            lambda cand: resolve_target(loaded.schedule.chips, scope.sram_reserve).bind(
                lambda target: run_cert(loaded, cand, target)
            )
        )
    )


@app.command
def analyze(
    source: ScheduleInput | None = None,
    *,
    visa: VisaInput,
    budget: Budget | None = None,
    dm_scale: float = 1.0,
    scope: RunScope = inp.DEFAULT_SCOPE,
) -> Result[inp.CliOutput, inp.CliError]:
    """Computes `F0..F4` floor hierarchy intervals and optional DM counterfactual relaxation."""
    env = search.Envelope(scope.axis)
    shape = Shape(tuple((entry.axis, entry.span.stop - 1) for entry in env.axes))
    time_budget = budget or Duration(5_000_000.0)

    def run_analyze(
        loaded: inp.LoadedSchedule, target: Machine | search.Target
    ) -> Result[inp.CliOutput, inp.CliError]:
        sched_ir = loaded.schedule
        ladder: search.FloorHierarchy | None = None
        match search.hierarchy(sched_ir, visa, shape, target, time_budget):
            case Err(err):
                if dm_scale == 1.0 or err.kind is not search.ViolationKind.INFEASIBLE:
                    code = (
                        inp.ExitCode.INFEASIBLE
                        if err.kind is search.ViolationKind.INFEASIBLE
                        else inp.ExitCode.VERIFICATION_FAILED
                    )
                    return Err(inp.CliError(code, f"hierarchy error ({err.site}): {err.reason}"))
            case Ok(ok_ladder):
                ladder = ok_ladder
        counterfactual: search.Counterfactual | None = None
        if dm_scale != 1.0:
            spec = search.RelaxSpec("dm_scale", dm_scale, (), time_budget)
            try:
                counterfactual = search.relax(sched_ir, visa, env, target, spec)
            except ValueError as exc:
                return Err(inp.CliError(inp.ExitCode.INFEASIBLE, str(exc)))
        return Ok(inp.AnalysisOutcome(hierarchy=ladder, counterfactual=counterfactual))

    if not math.isfinite(dm_scale) or dm_scale < 1.0:
        return Err(inp.CliError(inp.ExitCode.INPUT_ERROR, f"invalid dm_scale: {dm_scale!r}"))
    return inp.resolve_schedule(source).bind(
        lambda loaded: resolve_target(loaded.schedule.chips, scope.sram_reserve).bind(
            lambda target: run_analyze(loaded, target)
        )
    )
