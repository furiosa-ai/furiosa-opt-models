"""Typed CLI command namespaces (`ScheduleCommands`, `RefineCommands`) and option records."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

from cyclopts import Parameter

from ..cost.events import Shape
from ..cost.timeline import estimate
from ..ir.rl import RlIr
from ..ir.schedule.ir import ScheduleIr
from ..ir.schedule.unquote import emit_rust
from ..ir.trace import parse_trace
from ..ir.visa.ir import VisaIr
from ..machine import Machine
from ..refine import compare as cmp_mod
from ..refine import diagnose as diag_mod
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
from .schemas import (
    AnalyzeReport,
    CertifyReport,
    CompareReport,
    DiagnoseReport,
    DiffReport,
    render_model,
)

__all__ = [
    "DEFAULT_OUTS",
    "DEFAULT_RUN",
    "CliResult",
    "OptOutputs",
    "RefineCommands",
    "RunOpts",
    "ScheduleCommands",
]


@dataclass(frozen=True, slots=True)
class CliResult:
    """Rendered CLI text paired with its process `ExitCode`."""

    text: str
    code: ExitCode = ExitCode.OK


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class RunOpts:
    """Shared `--axis`, `--budget`, and `--sram-reserve` options across commands."""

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


DEFAULT_RUN = RunOpts()
DEFAULT_OUTS = OptOutputs()


class ScheduleCommands:
    """Synthesis, certification, and floor-analysis command namespace."""

    @staticmethod
    def load_ctx(schedule: Path, visa: Path, opts: RunOpts) -> Result[RunContext, CliError]:
        return io.load_run_context(schedule, visa, opts.axis, opts.budget, opts.sram_reserve)

    @staticmethod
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

                def format_viols(vs: cert_t.Violations) -> CliError:
                    msg = "; ".join(f"{v.rule}: {v.reason}" for v in vs.items[:3])
                    return CliError(ExitCode.VERIFICATION_FAILED, msg)

                cert_res = check_cert(checked, ctx.schedule, ctx.visa, ctx.envelope, ctx.target)
                return cert_res.map_err(format_viols)

    @classmethod
    def optimize(
        cls, *, schedule: Path, visa: Path,
        opts: RunOpts = DEFAULT_RUN, outputs: OptOutputs = DEFAULT_OUTS,
    ) -> Result[CliResult, CliError]:  # fmt: skip
        """Runs `solve -> certify -> emit_rust`, optionally writing `--rust-out` and `--ir-out`."""

        def emit_and_write(cert: Certified) -> Result[CliResult, CliError]:
            rust_src = emit_rust(cert.schedule, imports=outputs.imports)
            try:
                if outputs.rust_out is not None:
                    outputs.rust_out.write_text(rust_src, encoding="utf-8")
                if outputs.ir_out is not None:
                    outputs.ir_out.write_text(render_model(cert.schedule), encoding="utf-8")
            except OSError as exc:
                return Err(CliError(ExitCode.INPUT_ERROR, f"output write error: {exc}"))
            return Ok(CliResult(rust_src))

        return cls.load_ctx(schedule, visa, opts).bind(cls.solve_and_certify).bind(emit_and_write)

    @classmethod
    def certify(
        cls, *, schedule: Path, visa: Path,
        candidate: Path | None = None, opts: RunOpts = DEFAULT_RUN,
    ) -> Result[CliResult, CliError]:  # fmt: skip
        """Independently certifies solved schedule (or `--candidate`) via TCB `certify`."""
        cand_res: Result[ScheduleIr | None, CliError] = (
            io.load_schedule(candidate) if candidate is not None else Ok(None)
        )
        return cls.load_ctx(schedule, visa, opts).bind(
            lambda ctx: cand_res.bind(
                lambda cand: cls.solve_and_certify(ctx, cand).map(
                    lambda cert: CliResult(render_model(CertifyReport.of(cert)))
                )
            )
        )

    @classmethod
    def analyze(
        cls, *, schedule: Path, visa: Path,
        dm_scale: float = 1.0, opts: RunOpts = DEFAULT_RUN,
    ) -> Result[CliResult, CliError]:  # fmt: skip
        """Computes `F0..F4` floor hierarchy and optional counterfactual DM relaxation."""

        def run(ctx: RunContext) -> Result[CliResult, CliError]:
            h_res = analyze_mod.hierarchy(
                ctx.schedule, ctx.visa, ctx.envelope.corners()[0], ctx.target, ctx.budget
            ).map_err(lambda e: CliError(ExitCode.INFEASIBLE, f"{e.site}: {e.reason}"))
            if dm_scale <= 1.0:
                return h_res.map(lambda hier: CliResult(render_model(AnalyzeReport.of(hier))))
            prog = build_program(
                ctx.schedule, ctx.visa, ctx.envelope, ctx.target.machine,
                BuildConfig(compiler=ctx.target.compiler),
            )  # fmt: skip
            r_res = analyze_mod.relax(prog, dm_scale, ctx.budget).map_err(
                lambda e: CliError(ExitCode.INPUT_ERROR, f"{e.site}: {e.reason}")
            )
            return h_res.bind(
                lambda hier: r_res.map(
                    lambda cf: CliResult(render_model(AnalyzeReport.of(hier, cf)))
                )
            )

        return cls.load_ctx(schedule, visa, opts).bind(run)


class RefineCommands:
    """Silicon trace comparison and cross-stage conservation diff command namespace."""

    @staticmethod
    def compare(
        *, schedule: Path, visa: Path, trace: Path, opts: RunOpts = DEFAULT_RUN
    ) -> Result[CliResult, CliError]:
        """Joins predicted `Timeline` spans against a silicon `Trace` TSV by `OpId`."""

        def run(ctx: RunContext) -> Result[CliResult, CliError]:
            try:
                trace_raw = trace.read_text(encoding="utf-8")
            except OSError as exc:
                return Err(CliError(ExitCode.INPUT_ERROR, f"trace read error: {exc}"))
            sh = Shape(ctx.envelope.corners()[0].axes)
            tl = estimate(
                ctx.schedule, sh, ctx.target.machine, visa=ctx.visa, compiler=ctx.target.compiler
            )
            return (
                parse_trace(trace_raw)
                .map_err(lambda e: CliError(ExitCode.INPUT_ERROR, f"trace error: {e.reason}"))
                .bind(
                    lambda tr: cmp_mod.compare(tl, tr, ctx.schedule).map_err(
                        lambda e: CliError(ExitCode.INPUT_ERROR, f"{e.site}: {e.reason}")
                    )
                )
                .map(lambda comp: CliResult(render_model(CompareReport.of(comp))))
            )

        return ScheduleCommands.load_ctx(schedule, visa, opts).bind(run)

    @staticmethod
    def diff(*, upper: Path, lower: Path, chips: int = 1) -> Result[CliResult, CliError]:
        """Runs `OpId`-keyed physical conservation diff across adjacent IR stages."""
        if chips < 1:
            return Err(CliError(ExitCode.INPUT_ERROR, f"chips must be >= 1, got {chips}"))

        def run_pair(
            up: ScheduleIr | VisaIr | RlIr, lo: ScheduleIr | VisaIr | RlIr
        ) -> Result[CliResult, CliError]:
            if not isinstance(up, ScheduleIr | VisaIr) or not isinstance(lo, VisaIr | RlIr):
                msg = "diff expects (ScheduleIr|VisaIr, VisaIr|RlIr)"
                return Err(CliError(ExitCode.INPUT_ERROR, msg))
            return (
                diff_mod.diff_stages(up, lo, Machine(chips=chips))
                .map_err(lambda e: CliError(ExitCode.INPUT_ERROR, f"{e.site}: {e.reason}"))
                .map(
                    lambda sd: CliResult(
                        render_model(DiffReport.of(sd)),
                        ExitCode.DRIFT_DETECTED if sd.has_drift else ExitCode.OK,
                    )
                )
            )

        return io.load_stage(upper).bind(
            lambda up: io.load_stage(lower).bind(lambda lo: run_pair(up, lo))
        )

    @staticmethod
    def diagnose(
        *, trace: Path, floor_us: float = 0.0, cluster: int = 0
    ) -> Result[CliResult, CliError]:
        """Emits 100%-conserved critical-path errors and lock-step witnesses from a trace."""
        try:
            raw = trace.read_text(encoding="utf-8")
        except OSError as exc:
            return Err(CliError(ExitCode.INPUT_ERROR, f"trace read error: {exc}"))
        return (
            parse_trace(raw)
            .map_err(lambda e: CliError(ExitCode.INPUT_ERROR, f"trace error: {e.reason}"))
            .map(
                lambda tr: CliResult(
                    render_model(DiagnoseReport.of(diag_mod.diagnose_trace(tr, floor_us, cluster)))
                )
            )
        )
