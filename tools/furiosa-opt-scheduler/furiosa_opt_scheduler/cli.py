"""Layer 5: six-verb CLI entrypoint (estimate, bound, solve, verify, attribute, refine)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .api import (
    AttributionOptions,
    SearchSpec,
    Source,
    attribute,
    bound,
    estimate,
    load,
    refine,
    solve,
    verify,
)
from .ir.program import FrozenMapping, Program, SsaError
from .ir.rlir import RlirGraph, load_rlir, rlir_to_program
from .ir.trace import TraceData, load_trace
from .machine.spec import Machine
from .search.proof.cert import (
    Verdict,
    VerdictStatus,
    WaitStatus,
    WaitVerdict,
    certificate_from_json,
    certificate_to_json,
)


def _parse_trips(raw: str | None) -> FrozenMapping[str, float]:
    if not raw:
        return FrozenMapping()
    p = Path(raw)
    obj: Any = json.loads(p.read_text(encoding="utf-8")) if p.exists() else json.loads(raw)
    if not isinstance(obj, dict):
        raise SsaError("--trip-counts must be a JSON object")
    return FrozenMapping({str(k): float(v) for k, v in obj.items()})


def _build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="furiosa-opt-schedule")
    sub = root.add_subparsers(dest="verb", required=True)
    common = argparse.ArgumentParser(add_help=False)
    for flag, kw in (
        ("--chips", {"type": int, "default": None}),
        ("--machine", {"type": str, "default": None}),
        ("--trip-counts", {"type": str, "default": None}),
        ("--trace", {"type": str, "default": None}),
        ("--launch", {"type": int, "default": None}),
        ("--cell", {"type": str, "default": None}),
        ("--kernel", {"type": str, "default": None}),
        ("--json", {"action": "store_true"}),
    ):
        common.add_argument(flag, **kw)  # type: ignore[arg-type]

    for verb in ("estimate", "bound"):
        sp = sub.add_parser(verb, parents=[common])
        sp.add_argument("input")
        sp.add_argument("--measured-us", type=float, default=None)
    sp_s = sub.add_parser("solve", parents=[common])
    sp_s.add_argument("input")
    sp_s.add_argument("--exact", action="store_true")
    sp_s.add_argument("--step", action="store_true")
    sp_s.add_argument("--max-plans", type=int, default=2000)
    sp_s.add_argument("--max-expansions", type=int, default=5000)
    sp_s.add_argument("--emit-rust", type=str, default=None)
    sp_s.add_argument("--emit-cert", type=str, default=None)
    sp_v = sub.add_parser("verify", parents=[common])
    sp_v.add_argument("input")
    sp_v.add_argument("--cert", type=str, default=None)
    sp_v.add_argument("--wait-elision", action="store_true")
    sp_a = sub.add_parser("attribute", parents=[common])
    sp_a.add_argument("rlir")
    sp_a.add_argument("--visa", type=str, default=None)
    sp_a.add_argument("--untraced-us", type=float, default=None)
    sp_a.add_argument("--host-wall-us", type=float, default=None)
    sp_r = sub.add_parser("refine", parents=[common])
    sp_r.add_argument("input")
    sp_r.add_argument("--edited", type=str, required=True)
    return root


def _emit(obj: dict[str, Any], as_json: bool) -> None:
    print(json.dumps(obj, indent=2) if as_json else "\n".join(f"{k}: {v}" for k, v in obj.items()))


def _run_solve(args: argparse.Namespace, spec: SearchSpec, trace: TraceData | None) -> int:
    loaded = load(Source(Path(args.input)))
    if isinstance(loaded, RlirGraph):
        if args.exact:
            solve(rlir_to_program(loaded), spec)
        res = estimate(loaded, spec, trace)
        aud = res.rlir_audit
        top_w = [
            {"category": w.category, "path": w.path, "source": w.source, "us": round(w.us, 3)}
            for w in (aud.walls[:10] if aud else ())
        ]
        b1 = [
            {"path": w.path, "source": w.source, "us": round(w.us, 3), "detail": w.detail}
            for w in (aud.bcast1_candidates if aud else ())
        ]
        _emit(
            {
                "mode": "factual_rlir_audit",
                "schedule_us": round(res.total_us, 4),
                "engine_us": res.engine_us.to_dict(),
                "top_walls": top_w,
                "bcast1_candidates": b1,
            },
            args.json,
        )
        return 0
    sol = solve(loaded, spec)
    if args.emit_rust:
        Path(args.emit_rust).write_text(sol.generated_rust, encoding="utf-8")
    if args.emit_cert:
        Path(args.emit_cert).write_text(certificate_to_json(sol.certificate), encoding="utf-8")
    _emit(
        {
            "program": sol.program_name,
            "lower_bound_us": round(sol.lower_bound_us, 4),
            "upper_bound_us": round(sol.upper_bound_us, 4),
            "gap_ratio": round(sol.verdict.gap_ratio, 4),
            "status": str(sol.verdict.status),
            "verified": sol.verdict.verified,
        },
        args.json,
    )
    return 0 if sol.verdict.verified else 1


def _run_verify(args: argparse.Namespace, spec: SearchSpec) -> int:
    loaded = load(Source(Path(args.input)))
    if args.wait_elision or isinstance(loaded, RlirGraph):
        if not isinstance(loaded, RlirGraph):
            raise SsaError("--wait-elision requires an RLIR structure JSON")
        wv = verify(loaded, None, spec)
        assert isinstance(wv, WaitVerdict)
        out = {
            "wait_status": str(wv.status),
            "checked_pairs": wv.checked_pairs,
            "races": len(wv.races),
            "reasons": list(wv.reasons),
        }
        _emit(out, args.json)
        return 0 if wv.status in (WaitStatus.SAFE, WaitStatus.INCOMPLETE) else 1
    if not args.cert:
        raise SsaError("verify on a Program requires --cert <path>")
    cert = certificate_from_json(Path(args.cert).read_text(encoding="utf-8"))
    v = verify(loaded, cert, spec)
    assert isinstance(v, Verdict)
    out = {
        "status": str(v.status),
        "verified": v.verified,
        "lower_bound_us": round(v.lower_bound_us, 4),
        "upper_bound_us": round(v.upper_bound_us, 4),
        "reasons": list(v.reasons),
    }
    _emit(out, args.json)
    return (
        0
        if v.verified and v.status in (VerdictStatus.PROVEN_OPTIMAL, VerdictStatus.VALID_GAP)
        else 1
    )


def _run_attr(args: argparse.Namespace, spec: SearchSpec, trace: TraceData | None) -> int:
    if trace is None:
        raise SsaError("attribute requires --trace <spans.tsv|spans.jsonl>")
    rlir = load_rlir(args.rlir)
    prog = load(Source(Path(args.visa))) if args.visa else None
    if prog is not None and not isinstance(prog, Program):
        raise SsaError("--visa must point to a seq-ssa/1 or --dump-visa JSON")
    opts = AttributionOptions(args.untraced_us, args.host_wall_us, expected_kernel=args.kernel)
    att = attribute(rlir, trace, prog, spec, opts)
    out = {
        "status": str(att.status),
        "floor_l_us": round(att.floor_l_us, 4),
        "u_visa_us": round(att.u_visa_us, 4),
        "w_wall_us": round(att.w_wall_us, 4),
        "t_rlir_us": round(att.t_rlir_us, 4),
        "t_image_us": round(att.t_image_us, 4),
        "lost_hits": att.envelope.lost_hits,
        "blind_spot_us": round(att.envelope.blind_spot_us, 4),
        "kernel_mismatch": att.envelope.kernel_mismatch,
        "warnings": list(att.warnings),
    }
    _emit(out, args.json)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        mach = Machine.from_json(args.machine) if args.machine else Machine()
        spec = SearchSpec(
            mach,
            args.chips,
            getattr(args, "max_plans", 2000),
            getattr(args, "max_expansions", 5000),
            _parse_trips(args.trip_counts),
        )
        trace = (
            load_trace(args.trace, launch=args.launch, cell=args.cell, kernel=args.kernel)
            if args.trace
            else None
        )
        if args.verb == "estimate":
            res = estimate(load(Source(Path(args.input))), spec, trace)
            out: dict[str, Any] = {
                "kind": res.kind,
                "total_us": round(res.total_us, 4),
                "engine_us": res.engine_us.to_dict(),
            }
            if res.rlir_audit:
                out["walls"] = len(res.rlir_audit.walls)
                out["bcast1_candidates"] = len(res.rlir_audit.bcast1_candidates)
                out["warnings"] = list(res.rlir_audit.warnings)
            _emit(out, args.json)
            return 0
        if args.verb == "bound":
            rb = bound(load(Source(Path(args.input))), spec, trace)
            out = {
                "lower_bound_us": round(rb.lower_bound_us, 4),
                "binding_engine": rb.binding_engine,
                "engine_lbs": rb.engine_lbs.to_dict(),
            }
            if args.measured_us:
                out["ratio_to_measured"] = round(rb.lower_bound_us / args.measured_us, 4)
            _emit(out, args.json)
            return 0
        if args.verb == "solve":
            return _run_solve(args, spec, trace)
        if args.verb == "verify":
            return _run_verify(args, spec)
        if args.verb == "attribute":
            return _run_attr(args, spec, trace)
        if args.verb == "refine":
            prog = load(Source(Path(args.input)))
            if not isinstance(prog, Program):
                raise SsaError("refine requires a vISA or seq-ssa/1 Program JSON")
            sol = solve(prog, spec)
            ref = refine(prog, sol.chosen, Path(args.edited).read_text(encoding="utf-8"), spec)
            out = {
                "verdict": str(ref.verdict),
                "baseline_us": round(ref.baseline_us, 4),
                "edited_us": round(ref.edited_us, 4) if ref.edited_us is not None else None,
                "changed_ops": list(ref.changed_ops),
                "violated_guards": list(ref.violated_guards),
                "missing_ops": list(ref.missing_ops),
                "guidance": ref.guidance,
            }
            _emit(out, args.json)
            return 0
    except SsaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1
