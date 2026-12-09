"""CLI subcommand handlers for phase diagnosis and Amdahl proposal gating."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .cost import diagnose
from .ir.program import SsaError


def load_json(path_text: str) -> Any:
    path = Path(path_text)
    if not path.exists():
        raise SsaError(f"input JSON file not found: {path_text}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SsaError(f"invalid JSON in {path_text}: {exc}") from exc


def parse_phases(raw: Any) -> list[diagnose.Phase]:
    items = raw.get("phases") if isinstance(raw, Mapping) else raw
    if not isinstance(items, list) or not items:
        raise SsaError("diagnose input requires a non-empty 'phases' list")
    phases: list[diagnose.Phase] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise SsaError(f"phases[{idx}] must be a JSON object")
        try:
            phases.append(
                diagnose.Phase(
                    name=str(entry["name"]),
                    floor=float(entry["floor"]),
                    opt=float(entry["opt"]),
                    cur=float(entry["cur"]),
                    rlir=float(entry["rlir"]),
                    silicon=float(entry["silicon"]),
                    noise=float(entry.get("noise", 0.0)),
                    trusted=bool(entry.get("trusted", True)),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SsaError(f"invalid phases[{idx}]: {exc}") from exc
    return phases


def register_gates(subparsers: Any, parent: argparse.ArgumentParser) -> None:
    d_p = subparsers.add_parser("diagnose", parents=[parent])
    d_p.add_argument("input")
    d_p.add_argument("--tol", type=float, default=0.10)
    a_p = subparsers.add_parser("admit", parents=[parent])
    a_p.add_argument("input")
    a_p.add_argument("--targets", type=str, default=None)
    a_p.add_argument("--claimed", type=float, default=None)
    a_p.add_argument("--tol", type=float, default=0.10)


def run_diagnose(args: argparse.Namespace) -> int:
    raw = load_json(args.input)
    phases = parse_phases(raw)
    try:
        step = diagnose.Step.run(phases, tol=args.tol)
    except ValueError as exc:
        raise SsaError(str(exc)) from exc
    totals = step.totals
    out: dict[str, Any] = {
        "contradicted": step.contradicted,
        "totals": {
            "silicon": round(totals.silicon, 4),
            "floor": round(totals.floor, 4),
            "kernel": round(totals.kernel, 4),
            "compiler": round(totals.compiler, 4),
            "law": round(totals.law, 4),
        },
        "targets": [
            {
                "name": f.name,
                "action": str(f.action),
                "gain": round(f.gain, 4),
                "reason": f.reason,
            }
            for f in step.targets
        ],
        "findings": [
            {
                "name": f.name,
                "action": str(f.action),
                "gain": round(f.gain, 4),
                "reason": f.reason,
                "gap": {
                    "solver": round(f.gap.solver, 4),
                    "kernel": round(f.gap.kernel, 4),
                    "compiler": round(f.gap.compiler, 4),
                    "law": round(f.gap.law, 4),
                    "residual": round(f.gap.residual(f.phase), 9),
                },
            }
            for f in step.findings
        ],
    }
    print(json.dumps(out, indent=2))
    return 2 if step.contradicted else 0


def run_admit(args: argparse.Namespace) -> int:
    raw = load_json(args.input)
    if not isinstance(raw, Mapping):
        raise SsaError("admit input must be a JSON object")
    phases = parse_phases(raw)
    if args.targets is not None:
        targets = [s.strip() for s in args.targets.split(",") if s.strip()]
    else:
        raw_targets = raw.get("targets")
        if not isinstance(raw_targets, list):
            raise SsaError("admit requires 'targets' list or --targets")
        targets = [str(x) for x in raw_targets]
    if args.claimed is not None:
        claimed = float(args.claimed)
    elif "claimed" in raw:
        claimed = float(raw["claimed"])
    else:
        raise SsaError("admit requires 'claimed' or --claimed")
    try:
        step = diagnose.Step.run(phases, tol=args.tol)
        proposal = step.admit(targets, claimed)
    except ValueError as exc:
        raise SsaError(str(exc)) from exc
    out: dict[str, Any] = {
        "admitted": proposal.admitted,
        "status": str(proposal.status),
        "targets": list(proposal.targets),
        "claimed": round(proposal.claimed, 4),
        "ceiling": round(proposal.ceiling, 4),
        "reason": proposal.reason,
    }
    print(json.dumps(out, indent=2))
    return 0 if proposal.admitted else 2
