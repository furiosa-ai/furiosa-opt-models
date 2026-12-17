"""Native CLI (`optimize`, `certify`, `analyze`, `compare`, `diff`)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter
from cyclopts.exceptions import CycloptsError

from ..cost.events import Shape
from ..cost.timeline import estimate
from ..ir.rl import RlIr
from ..ir.schedule.ir import ScheduleIr
from ..ir.schedule.unquote import emit_rust
from ..ir.trace import parse_trace
from ..ir.visa.ir import VisaIr
from ..machine import Machine
from ..refine import compare as cmp_mod
from ..refine import diff as diff_mod
from ..result import Err, Ok, Result
from ..search import analyze as analyze_mod
from ..search import certificate as cert_t
from ..search import certify as check_cert
from ..search.certify import Certified
from ..search.program import BuildConfig, build_program
from ..search.solver import solve as run_solve
from . import io
from .io import CliError, ExitCode, RunContext

__all__ = [
    "CliResult", "OptOutputs", "RunOpts", "analyze", "app",
    "certify", "compare", "diff", "optimize", "run_cli",
]  # fmt: skip

app = App(
    name="furiosa-opt-scheduler",
    help="Global schedule search, inductive certification, floor analysis, and trace diff.",
)


@dataclass(frozen=True, slots=True)
class CliResult:
    """Rendered CLI text paired with its process `ExitCode`."""

    text: str
    code: ExitCode = ExitCode.OK


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class RunOpts:
    """Shared `--axis`, `--budget`, and `--sram-reserve` options across clean commands."""

    axis: tuple[str, ...] = ()
    budget: str = "5s"
    sram_reserve: float = 0.0


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class OptOutputs:
    """Optional output paths and extra Rust `--import` paths for `optimize`."""

    rust_out: Path | None = None
    ir_out: Path | None = None
    imports: Annotated[tuple[str, ...], Parameter(name="--import")] = ()


DEFAULT_RUN, DEFAULT_OUTS = RunOpts(), OptOutputs()


def solve_and_certify(
    ctx: RunContext, cand_ir: ScheduleIr | None = None
) -> Result[Certified, CliError]:
    """Runs `solve` and independent TCB `certify`, mapping failures to `CliError`."""
    outcome: cert_t.Outcome = run_solve(
        ctx.schedule, ctx.visa, ctx.envelope, ctx.target, ctx.budget
    )
    match outcome:
        case cert_t.ProvenInfeasible(reasons=rs):
            return Err(CliError(ExitCode.INFEASIBLE, f"infeasible: {', '.join(rs)}"))
        case cert_t.Unknown(lower_bound=lb):
            return Err(CliError(ExitCode.UNKNOWN, f"unknown: lower_bound={lb:.4f}"))
        case cert_t.ModelInvalid(reason=reason):
            return Err(CliError(ExitCode.MODEL_INVALID, f"model invalid: {reason}"))
        case cert_t.Optimal() | cert_t.Bounded():
            checked = replace(outcome, schedule=cand_ir) if cand_ir is not None else outcome
            match check_cert(checked, ctx.schedule, ctx.visa, ctx.envelope, ctx.target):
                case Err(viols):
                    msg = "; ".join(f"{v.rule}: {v.reason}" for v in viols.items[:3])
                    return Err(CliError(ExitCode.VERIFICATION_FAILED, msg))
                case Ok(certified):
                    return Ok(certified)


def load_ctx(schedule: Path, visa: Path, opts: RunOpts) -> Result[RunContext, CliError]:
    """Loads shared clean CLI inputs from `(schedule, visa, opts)`."""
    return io.load_run_context(schedule, visa, opts.axis, opts.budget, opts.sram_reserve)


@app.command
def optimize(
    *, schedule: Path, visa: Path, opts: RunOpts = DEFAULT_RUN, outputs: OptOutputs = DEFAULT_OUTS
) -> Result[CliResult, CliError]:
    """Runs `solve -> certify -> emit_rust`, optionally writing `--rust-out` and `--ir-out`."""
    if isinstance(ctx_r := load_ctx(schedule, visa, opts), Err):
        return ctx_r
    if isinstance(cert_r := solve_and_certify(ctx_r.value), Err):
        return cert_r
    rust_src = emit_rust(cert_r.value.schedule, imports=outputs.imports)
    try:
        if outputs.rust_out is not None:
            outputs.rust_out.write_text(rust_src, encoding="utf-8")
        if outputs.ir_out is not None:
            ir_txt = cert_r.value.schedule.model_dump_json(indent=2) + "\n"
            outputs.ir_out.write_text(ir_txt, encoding="utf-8")
    except OSError as exc:
        return Err(CliError(ExitCode.INPUT_ERROR, f"output write error: {exc}"))
    return Ok(CliResult(rust_src))


@app.command
def certify(
    *, schedule: Path, visa: Path, candidate: Path | None = None, opts: RunOpts = DEFAULT_RUN
) -> Result[CliResult, CliError]:
    """Independently certifies solved schedule (or `--candidate`) via TCB `certify`."""
    if isinstance(ctx_r := load_ctx(schedule, visa, opts), Err):
        return ctx_r
    cand_ir: ScheduleIr | None = None
    if candidate is not None:
        if isinstance(c_res := io.load_schedule(candidate), Err):
            return c_res
        cand_ir = c_res.value
    if isinstance(cert_r := solve_and_certify(ctx_r.value, cand_ir), Err):
        return cert_r
    c, bd = cert_r.value, cert_r.value.solver_bound
    payload = {
        "optimal": c.optimal, "floor_scope": c.floor_scope.value, "floor_ratio": c.floor_ratio,
        "dual_lower": bd.lower, "primal_upper": bd.upper,
    }  # fmt: skip
    return Ok(CliResult(io.dump_json(payload)))


@app.command
def analyze(
    *, schedule: Path, visa: Path, dm_scale: float = 1.0, opts: RunOpts = DEFAULT_RUN
) -> Result[CliResult, CliError]:
    """Computes `F0..F4` floor hierarchy and optional counterfactual DM relaxation."""
    if isinstance(ctx_r := load_ctx(schedule, visa, opts), Err):
        return ctx_r
    ctx = ctx_r.value
    h_res = analyze_mod.hierarchy(
        ctx.schedule, ctx.visa, ctx.envelope.corners()[0], ctx.target, ctx.budget
    )
    if isinstance(h_res, Err):
        return Err(CliError(ExitCode.INFEASIBLE, f"{h_res.error.site}: {h_res.error.reason}"))
    hier = h_res.value
    stages = [
        {
            "level": st.level.value, "lower_us": st.lower.microseconds,
            "upper_us": st.upper.microseconds if st.upper is not None else None,
            "optimal": st.optimal,
        }
        for st in hier.stages
    ]  # fmt: skip
    cf_out: dict[str, float | None] | None = None
    if dm_scale > 1.0:
        prog = build_program(
            ctx.schedule, ctx.visa, ctx.envelope, ctx.target.machine,
            BuildConfig(compiler=ctx.target.compiler),
        )  # fmt: skip
        r_res = analyze_mod.relax(prog, dm_scale, ctx.budget)
        if isinstance(r_res, Err):
            return Err(CliError(ExitCode.INPUT_ERROR, f"{r_res.error.site}: {r_res.error.reason}"))
        g = r_res.value.gain
        cf_out = {
            "gain_lower_us": g.lower.microseconds if g else None,
            "gain_upper_us": g.upper.microseconds if g else None,
        }
    body = {
        "floor_scope": hier.floor_scope.value,
        "primal_us": hier.primal.microseconds if hier.primal else None,
        "stages": stages, "counterfactual": cf_out,
    }  # fmt: skip
    return Ok(CliResult(io.dump_json(body)))


@app.command
def compare(
    *, schedule: Path, visa: Path, trace: Path, opts: RunOpts = DEFAULT_RUN
) -> Result[CliResult, CliError]:
    """Joins predicted `Timeline` spans against a silicon `Trace` TSV by `OpId`."""
    if isinstance(ctx_r := load_ctx(schedule, visa, opts), Err):
        return ctx_r
    ctx = ctx_r.value
    try:
        trace_raw = trace.read_text(encoding="utf-8")
    except OSError as exc:
        return Err(CliError(ExitCode.INPUT_ERROR, f"trace read error: {exc}"))
    if isinstance(p_res := parse_trace(trace_raw), Err):
        return Err(CliError(ExitCode.INPUT_ERROR, f"trace error: {p_res.error.reason}"))
    sh = Shape(ctx.envelope.corners()[0].axes)
    tl = estimate(ctx.schedule, sh, ctx.target.machine, visa=ctx.visa, compiler=ctx.target.compiler)
    if isinstance(c_res := cmp_mod.compare(tl, p_res.value), Err):
        return Err(CliError(ExitCode.INPUT_ERROR, f"{c_res.error.site}: {c_res.error.reason}"))
    return Ok(CliResult(io.format_comparison(c_res.value)))


@app.command
def diff(*, upper: Path, lower: Path, chips: int = 1) -> Result[CliResult, CliError]:
    """Runs `OpId`-keyed physical conservation diff across adjacent IR stages."""
    if chips < 1:
        return Err(CliError(ExitCode.INPUT_ERROR, f"chips must be >= 1, got {chips}"))
    if isinstance(u_r := io.load_stage(upper), Err):
        return u_r
    if isinstance(l_r := io.load_stage(lower), Err):
        return l_r
    if not isinstance(u_r.value, ScheduleIr | VisaIr) or not isinstance(l_r.value, VisaIr | RlIr):
        return Err(CliError(ExitCode.INPUT_ERROR, "diff expects (ScheduleIr|VisaIr, VisaIr|RlIr)"))
    match diff_mod.diff_stages(u_r.value, l_r.value, Machine(chips=chips)):
        case Err(derr):
            return Err(CliError(ExitCode.INPUT_ERROR, f"{derr.site}: {derr.reason}"))
        case Ok(sd):
            code = ExitCode.DRIFT_DETECTED if sd.has_drift else ExitCode.OK
            return Ok(CliResult(io.format_diff(sd), code))


def run_cli(argv: Sequence[str] | None = None) -> ExitCode:
    """Dispatches clean CLI `argv`, prints stdout/stderr, and returns `ExitCode`."""
    try:
        res: object = app(
            list(argv) if argv is not None else None,
            exit_on_error=False, print_error=False, result_action="return_value",
        )  # fmt: skip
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
