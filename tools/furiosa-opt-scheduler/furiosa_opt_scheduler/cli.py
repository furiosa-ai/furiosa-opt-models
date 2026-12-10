"""CLI entrypoint (estimate, bound, solve, verify, attribute, refine, diagnose, admit)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import api
from .cli_gates import register_gates, run_admit, run_diagnose
from .ir.program import FrozenMapping, Program, SsaError
from .ir.rlir import RlirGraph, load_rlir, rlir_to_program
from .ir.trace import TraceData, load_trace
from .machine.spec import Machine
from .search.proof import cert as ct

COMMON_OPTS = (
    ("--chips", int),
    ("--machine", str),
    ("--trip-counts", str),
    ("--trace", str),
    ("--launch", int),
    ("--cell", str),
    ("--kernel", str),
)


def parse_trips(raw: str | None) -> FrozenMapping[str, float]:
    if not raw:
        return FrozenMapping()
    p = Path(raw)
    obj: Any = json.loads(p.read_text(encoding="utf-8")) if p.exists() else json.loads(raw)
    if not isinstance(obj, dict):
        raise SsaError("--trip-counts must be a JSON object")
    return FrozenMapping({str(k): float(v) for k, v in obj.items()})


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="furiosa-opt-schedule")
    sub = root.add_subparsers(dest="verb", required=True)
    com = argparse.ArgumentParser(add_help=False)
    for fl, ty in COMMON_OPTS:
        com.add_argument(fl, type=ty, default=None)
    com.add_argument("--json", action="store_true")
    for v in ("estimate", "bound"):
        sp = sub.add_parser(v, parents=[com])
        sp.add_argument("input")
        sp.add_argument("--measured-us", type=float, default=None)
    s = sub.add_parser("solve", parents=[com])
    s.add_argument("input")
    for fl in ("--exact", "--step"):
        s.add_argument(fl, action="store_true")
    s.add_argument("--max-plans", type=int, default=2000)
    s.add_argument("--max-expansions", type=int, default=5000)
    for fl in (
        "--emit-rust",
        "--emit-cert",
        "--emit-schedule",
        "--emit-contractions",
        "--emit-visa",
    ):
        s.add_argument(fl, type=str, default=None)
    v_p = sub.add_parser("verify", parents=[com])
    v_p.add_argument("input")
    v_p.add_argument("--cert", type=str, default=None)
    v_p.add_argument("--wait-elision", action="store_true")
    a_p = sub.add_parser("attribute", parents=[com])
    a_p.add_argument("rlir")
    for fl, ty in (("--visa", str), ("--untraced-us", float), ("--host-wall-us", float)):
        a_p.add_argument(fl, type=ty, default=None)
    r_p = sub.add_parser("refine", parents=[com])
    r_p.add_argument("input")
    r_p.add_argument("--edited", type=str, required=True)
    register_gates(sub, com)
    return root


def emit_out(obj: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2))
    else:
        print("\n".join(f"{k}: {v}" for k, v in obj.items()))


def run_solve(args: argparse.Namespace, spec: api.SearchSpec, trace: TraceData | None) -> int:
    loaded = api.load(api.Source(Path(args.input)))
    if isinstance(loaded, RlirGraph):
        exact_sol = api.solve(rlir_to_program(loaded), spec) if args.exact else None
        res = api.estimate(loaded, spec, trace)
        aud = res.rlir_audit
        ws = [
            {"category": w.category, "path": w.path, "source": w.source, "us": round(w.us, 3)}
            for w in (aud.walls[:10] if aud else ())
        ]
        b1 = [
            {"path": w.path, "source": w.source, "us": round(w.us, 3), "detail": w.detail}
            for w in (aud.bcast1_candidates if aud else ())
        ]
        eng = res.engine_us.to_dict()
        out: dict[str, Any] = dict(
            mode="factual_rlir_audit", schedule_us=round(res.total_us, 4), engine_us=eng
        )
        out.update(top_walls=ws, bcast1_candidates=b1)
        if exact_sol is not None:
            out.update(
                exact_lower_bound_us=round(exact_sol.lower_bound_us, 4),
                exact_upper_bound_us=round(exact_sol.upper_bound_us, 4),
                exact_verified=exact_sol.verdict.verified,
                exact_status=str(exact_sol.verdict.status),
            )
        emit_out(out, args.json)
        return 0
    sol = api.solve(loaded, spec)
    if args.emit_rust:
        Path(args.emit_rust).write_text(sol.generated_rust, encoding="utf-8")
    if args.emit_schedule:
        Path(args.emit_schedule).write_text(sol.tagless_schedule_rust, encoding="utf-8")
    if args.emit_contractions:
        Path(args.emit_contractions).write_text(sol.contraction_table, encoding="utf-8")
    if args.emit_cert:
        Path(args.emit_cert).write_text(ct.certificate_to_json(sol.certificate), encoding="utf-8")
    if args.emit_visa:
        raw_in: Any = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw_in, dict) or not isinstance(raw_in.get("functions"), dict):
            raise SsaError("--emit-visa requires a --dump-visa Program JSON")
        fn_obj = raw_in["functions"].get(loaded.name)
        n_stmts = (
            len(fn_obj["body"])
            if isinstance(fn_obj, dict) and isinstance(fn_obj.get("body"), list)
            else 0
        )
        transformed = api.transform_visa(raw_in, fn_name=loaded.name, op_order=list(range(n_stmts)))
        Path(args.emit_visa).write_text(json.dumps(transformed, indent=2), encoding="utf-8")
    lb, ub = round(sol.lower_bound_us, 4), round(sol.upper_bound_us, 4)
    out = dict(program=sol.program_name, lower_bound_us=lb, upper_bound_us=ub)
    out.update(
        gap_ratio=round(sol.verdict.gap_ratio, 4),
        status=str(sol.verdict.status),
        verified=sol.verdict.verified,
    )
    emit_out(out, args.json)
    return 0 if sol.verdict.verified else 1


def run_verify(args: argparse.Namespace, spec: api.SearchSpec) -> int:
    loaded = api.load(api.Source(Path(args.input)))
    if args.wait_elision or isinstance(loaded, RlirGraph):
        if not isinstance(loaded, RlirGraph):
            raise SsaError("--wait-elision requires an RLIR structure JSON")
        wv = api.verify(loaded, None, spec)
        assert isinstance(wv, ct.WaitVerdict)
        out: dict[str, Any] = dict(wait_status=str(wv.status), checked_pairs=wv.checked_pairs)
        out.update(races=len(wv.races), reasons=list(wv.reasons))
        emit_out(out, args.json)
        return 0 if wv.status in (ct.WaitStatus.SAFE, ct.WaitStatus.INCOMPLETE) else 1
    if not args.cert:
        raise SsaError("verify on a Program requires --cert <path>")
    cert = ct.certificate_from_json(Path(args.cert).read_text(encoding="utf-8"))
    v = api.verify(loaded, cert, spec)
    assert isinstance(v, ct.Verdict)
    lb, ub = round(v.lower_bound_us, 4), round(v.upper_bound_us, 4)
    out = dict(status=str(v.status), verified=v.verified, lower_bound_us=lb, upper_bound_us=ub)
    out["reasons"] = list(v.reasons)
    emit_out(out, args.json)
    ok_s = (ct.VerdictStatus.PROVEN_OPTIMAL, ct.VerdictStatus.VALID_GAP)
    return 0 if v.verified and v.status in ok_s else 1


def run_attr(args: argparse.Namespace, spec: api.SearchSpec, trace: TraceData | None) -> int:
    if trace is None:
        raise SsaError("attribute requires --trace <spans.tsv|spans.jsonl>")
    prog = api.load(api.Source(Path(args.visa))) if args.visa else None
    if prog is not None and not isinstance(prog, Program):
        raise SsaError("--visa must point to a seq-ssa/1 or --dump-visa JSON")
    opts = api.AttributionOptions(args.untraced_us, args.host_wall_us, expected_kernel=args.kernel)
    a = api.attribute(load_rlir(args.rlir), trace, prog, spec, opts)
    e = a.envelope
    out: dict[str, Any] = dict(status=str(a.status), floor_l_us=round(a.floor_l_us, 4))
    out.update(u_visa_us=round(a.u_visa_us, 4), w_wall_us=round(a.w_wall_us, 4))
    out.update(t_rlir_us=round(a.t_rlir_us, 4), t_image_us=round(a.t_image_us, 4))
    out.update(lost_hits=e.lost_hits, blind_spot_us=round(e.blind_spot_us, 4))
    out.update(kernel_mismatch=e.kernel_mismatch, warnings=list(a.warnings))
    emit_out(out, args.json)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        mach = Machine.from_json(args.machine) if args.machine else Machine()
        mp, me = getattr(args, "max_plans", 2000), getattr(args, "max_expansions", 5000)
        spec = api.SearchSpec(mach, args.chips, mp, me, parse_trips(args.trip_counts))
        tr = (
            load_trace(
                args.trace,
                launch=args.launch,
                cell=args.cell,
                kernel=args.kernel,
                clock_ghz=mach.clock_ghz,
            )
            if args.trace
            else None
        )
        if args.verb == "estimate":
            r = api.estimate(api.load(api.Source(Path(args.input))), spec, tr)
            eng = r.engine_us.to_dict()
            out: dict[str, Any] = dict(kind=r.kind, total_us=round(r.total_us, 4), engine_us=eng)
            if r.rlir_audit:
                aud = r.rlir_audit
                out.update(walls=len(aud.walls), bcast1_candidates=len(aud.bcast1_candidates))
                out["warnings"] = list(aud.warnings)
            emit_out(out, args.json)
            return 0
        if args.verb == "bound":
            rb = api.bound(api.load(api.Source(Path(args.input))), spec, tr)
            lb, elbs = round(rb.lower_bound_us, 4), rb.engine_lbs.to_dict()
            out = dict(lower_bound_us=lb, binding_engine=rb.binding_engine, engine_lbs=elbs)
            if args.measured_us:
                out["ratio_to_measured"] = round(rb.lower_bound_us / args.measured_us, 4)
            emit_out(out, args.json)
            return 0
        if args.verb == "solve":
            return run_solve(args, spec, tr)
        if args.verb == "verify":
            return run_verify(args, spec)
        if args.verb == "attribute":
            return run_attr(args, spec, tr)
        if args.verb == "diagnose":
            return run_diagnose(args)
        if args.verb == "admit":
            return run_admit(args)
        if args.verb == "refine":
            prog = api.load(api.Source(Path(args.input)))
            if not isinstance(prog, Program):
                raise SsaError("refine requires a vISA or seq-ssa/1 Program JSON")
            ed = Path(args.edited).read_text(encoding="utf-8")
            rf = api.refine(prog, api.solve(prog, spec).chosen, ed, spec)
            eu = round(rf.edited_us, 4) if rf.edited_us is not None else None
            out = dict(verdict=str(rf.verdict), baseline_us=round(rf.baseline_us, 4), edited_us=eu)
            out.update(changed_ops=list(rf.changed_ops), violated_guards=list(rf.violated_guards))
            out.update(missing_ops=list(rf.missing_ops), guidance=rf.guidance)
            emit_out(out, args.json)
            return 0
    except SsaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
