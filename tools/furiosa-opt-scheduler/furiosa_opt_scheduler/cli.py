"""Cyclopts CLI entrypoint (estimate, bound, solve, verify, attribute, refine, diagnose, admit)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from cyclopts import App, Parameter

from . import api
from .cli_gates import (
    DEFAULT_EMIT_OPTS,
    EmitOpts,
    emit_out,
    ensure_rlir,
    format_attribution,
    format_rlir_solve,
    parse_trips,
    r4,
    run_admit,
    run_diagnose,
    write_solve_artifacts,
)
from .ir.program import Program, SsaError
from .ir.rlir import RlirGraph, load_rlir, rlir_to_program
from .ir.trace import TraceData, load_trace
from .machine.spec import Machine
from .search.proof import cert as ct

Flag = Annotated[bool, Parameter(negative="")]
InputPath = Annotated[str, Parameter(name="input")]


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class CommonOpts:
    chips: int | None = None
    machine: str | None = None
    trip_counts: str | None = None
    trace: str | None = None
    launch: int | None = None
    cell: str | None = None
    kernel: str | None = None
    as_json: Annotated[bool, Parameter(name="--json", negative="")] = False


DEFAULT_OPTS = CommonOpts()
app = App(name="furiosa-opt-schedule", result_action="return_value")


def load_spec(
    opts: CommonOpts, *, max_plans: int = 2000, max_expansions: int = 5000
) -> tuple[api.SearchSpec, TraceData | None]:
    mach = Machine.from_json(opts.machine) if opts.machine else Machine()
    spec = api.SearchSpec(
        mach, opts.chips, max_plans, max_expansions, parse_trips(opts.trip_counts)
    )
    tr = (
        load_trace(
            opts.trace,
            launch=opts.launch,
            cell=opts.cell,
            kernel=opts.kernel,
            clock_ghz=mach.clock_ghz,
        )
        if opts.trace
        else None
    )
    return spec, tr


@app.command
def estimate(
    input_path: InputPath, *, measured_us: float | None = None, opts: CommonOpts = DEFAULT_OPTS
) -> int:
    _ = measured_us
    spec, tr = load_spec(opts)
    r = api.estimate(api.load(api.Source(Path(input_path))), spec, tr)
    out: dict[str, Any] = {
        "kind": r.kind,
        "total_us": r4(r.total_us),
        "engine_us": r.engine_us.to_dict(),
    }
    if aud := r.rlir_audit:
        out |= {
            "walls": len(aud.walls),
            "bcast1_candidates": len(aud.bcast1_candidates),
            "warnings": list(aud.warnings),
        }
    emit_out(out, opts.as_json)
    return 0


@app.command
def bound(
    input_path: InputPath, *, measured_us: float | None = None, opts: CommonOpts = DEFAULT_OPTS
) -> int:
    spec, tr = load_spec(opts)
    rb = api.bound(api.load(api.Source(Path(input_path))), spec, tr)
    out: dict[str, Any] = {
        "lower_bound_us": r4(rb.lower_bound_us),
        "binding_engine": rb.binding_engine,
        "engine_lbs": rb.engine_lbs.to_dict(),
    }
    if measured_us:
        out["ratio_to_measured"] = r4(rb.lower_bound_us / measured_us)
    emit_out(out, opts.as_json)
    return 0


@app.command
def solve(
    input_path: InputPath,
    *,
    exact: Flag = False,
    step: Flag = False,
    max_plans: int = 2000,
    max_expansions: int = 5000,
    emit_rust: str | None = None,
    emit_cert: str | None = None,
    emit_schedule: str | None = None,
    emit_contractions: str | None = None,
    emit_visa: str | None = None,
    emit_opts: EmitOpts = DEFAULT_EMIT_OPTS,
    opts: CommonOpts = DEFAULT_OPTS,
) -> int:
    _ = step
    spec, tr = load_spec(opts, max_plans=max_plans, max_expansions=max_expansions)
    loaded = api.load(api.Source(Path(input_path)))
    if isinstance(loaded, RlirGraph):
        esol = api.solve(rlir_to_program(loaded), spec) if exact else None
        emit_out(format_rlir_solve(api.estimate(loaded, spec, tr), esol), opts.as_json)
        return 0
    sol = api.solve(loaded, spec)
    write_solve_artifacts(
        input_path,
        loaded,
        sol,
        emit_rust=emit_rust,
        emit_schedule=emit_schedule,
        emit_contractions=emit_contractions,
        emit_cert=emit_cert,
        emit_visa=emit_visa,
        spec=spec,
        emit_opts=emit_opts,
    )
    out = {
        "program": sol.program_name,
        "lower_bound_us": r4(sol.lower_bound_us),
        "active_lower_bound_us": r4(sol.active_lower_bound_us),
        "upper_bound_us": r4(sol.upper_bound_us),
        "gap_ratio": r4(sol.verdict.gap_ratio),
        "status": str(sol.verdict.status),
        "verified": sol.verdict.verified,
    }
    emit_out(out, opts.as_json)
    return 0 if sol.verdict.verified else 1


@app.command
def verify(
    input_path: InputPath,
    *,
    cert: str | None = None,
    wait_elision: Flag = False,
    opts: CommonOpts = DEFAULT_OPTS,
) -> int:
    spec, _ = load_spec(opts)
    loaded = api.load(api.Source(Path(input_path)))
    if wait_elision or isinstance(loaded, RlirGraph):
        wv = api.verify(ensure_rlir(loaded), None, spec)
        assert isinstance(wv, ct.WaitVerdict)
        out: dict[str, Any] = {
            "wait_status": str(wv.status),
            "checked_pairs": wv.checked_pairs,
            "races": len(wv.races),
            "reasons": list(wv.reasons),
        }
        emit_out(out, opts.as_json)
        return 0 if wv.status in (ct.WaitStatus.SAFE, ct.WaitStatus.INCOMPLETE) else 1
    if not cert:
        raise SsaError("verify on a Program requires --cert <path>")
    v = api.verify(loaded, ct.certificate_from_json(Path(cert).read_text(encoding="utf-8")), spec)
    assert isinstance(v, ct.Verdict)
    out = {
        "status": str(v.status),
        "verified": v.verified,
        "lower_bound_us": r4(v.lower_bound_us),
        "upper_bound_us": r4(v.upper_bound_us),
        "reasons": list(v.reasons),
    }
    emit_out(out, opts.as_json)
    ok_s = (ct.VerdictStatus.PROVEN_OPTIMAL, ct.VerdictStatus.VALID_GAP)
    return 0 if v.verified and v.status in ok_s else 1


@app.command
def attribute(
    rlir: str,
    *,
    visa: str | None = None,
    untraced_us: float | None = None,
    host_wall_us: float | None = None,
    opts: CommonOpts = DEFAULT_OPTS,
) -> int:
    spec, tr = load_spec(opts)
    if tr is None:
        raise SsaError("attribute requires --trace <spans.tsv|spans.jsonl>")
    prog = api.load(api.Source(Path(visa))) if visa else None
    if prog is not None and not isinstance(prog, Program):
        raise SsaError("--visa must point to a seq-ssa/1 or --dump-visa JSON")
    a = api.attribute(
        load_rlir(rlir),
        tr,
        prog,
        spec,
        api.AttributionOptions(untraced_us, host_wall_us, expected_kernel=opts.kernel),
    )
    emit_out(format_attribution(a), opts.as_json)
    return 0


@app.command
def refine(input_path: InputPath, *, edited: str, opts: CommonOpts = DEFAULT_OPTS) -> int:
    spec, _ = load_spec(opts)
    prog = api.load(api.Source(Path(input_path)))
    if not isinstance(prog, Program):
        raise SsaError("refine requires a vISA or seq-ssa/1 Program JSON")
    rf = api.refine(
        prog, api.solve(prog, spec).chosen, Path(edited).read_text(encoding="utf-8"), spec
    )
    out = {
        "verdict": str(rf.verdict),
        "baseline_us": r4(rf.baseline_us),
        "edited_us": r4(rf.edited_us) if rf.edited_us is not None else None,
        "changed_ops": list(rf.changed_ops),
        "violated_guards": list(rf.violated_guards),
        "missing_ops": list(rf.missing_ops),
        "guidance": rf.guidance,
    }
    emit_out(out, opts.as_json)
    return 0


@app.command
def diagnose(input_path: InputPath, *, tol: float = 0.10, opts: CommonOpts = DEFAULT_OPTS) -> int:
    _ = opts
    return run_diagnose(input_path, tol)


@app.command
def admit(
    input_path: InputPath,
    *,
    targets: str | None = None,
    claimed: float | None = None,
    tol: float = 0.10,
    opts: CommonOpts = DEFAULT_OPTS,
) -> int:
    _ = opts
    return run_admit(input_path, targets, claimed, tol)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        res = app(list(argv) if argv is not None else None)
    except SsaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return int(res) if isinstance(res, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
