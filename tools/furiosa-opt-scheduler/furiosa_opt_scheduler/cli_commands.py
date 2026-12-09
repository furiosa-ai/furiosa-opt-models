"""CLI subcommand handlers for phase diagnosis and Amdahl proposal gating."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .cost.diagnose import PhaseEvidence, admit_proposal, diagnose_step
from .ir.program import SsaError


def load_json_payload(path_text: str) -> Any:
    path = Path(path_text)
    if not path.exists():
        raise SsaError(f"input JSON file not found: {path_text}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SsaError(f"invalid JSON in {path_text}: {exc}") from exc


def parse_phase_evidences(raw: Any) -> list[PhaseEvidence]:
    items = raw.get("phases") if isinstance(raw, Mapping) else raw
    if not isinstance(items, list) or not items:
        raise SsaError("diagnose input requires a non-empty 'phases' list")
    evidences: list[PhaseEvidence] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise SsaError(f"phases[{idx}] must be a JSON object")
        try:
            evidences.append(
                PhaseEvidence(
                    phase=str(entry["phase"]),
                    floor_l_us=float(entry["floor_l_us"]),
                    u_opt_us=float(entry["u_opt_us"]),
                    u_cur_us=float(entry["u_cur_us"]),
                    t_rlir_us=float(entry["t_rlir_us"]),
                    t_silicon_us=float(entry["t_silicon_us"]),
                    noise_us=float(entry.get("noise_us", 0.0)),
                    trusted=bool(entry.get("trusted", True)),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SsaError(f"invalid phases[{idx}]: {exc}") from exc
    return evidences


def register_gate_subcommands(subparsers: Any, common_parent: argparse.ArgumentParser) -> None:
    d_p = subparsers.add_parser("diagnose", parents=[common_parent])
    d_p.add_argument("input")
    d_p.add_argument("--law-rel-tol", type=float, default=0.10)
    p_p = subparsers.add_parser("admit-proposal", parents=[common_parent])
    p_p.add_argument("input")
    p_p.add_argument("--target-phases", type=str, default=None)
    p_p.add_argument("--claimed-saving-us", type=float, default=None)
    p_p.add_argument("--law-rel-tol", type=float, default=0.10)


def run_diagnose(args: argparse.Namespace) -> int:
    raw = load_json_payload(args.input)
    evidences = parse_phase_evidences(raw)
    try:
        step = diagnose_step(evidences, law_rel_tol=args.law_rel_tol)
    except ValueError as exc:
        raise SsaError(str(exc)) from exc
    out: dict[str, Any] = {
        "has_contradiction": step.has_contradiction,
        "total_silicon_us": round(step.total_silicon_us, 4),
        "total_floor_us": round(step.total_floor_us, 4),
        "total_kernel_headroom_us": round(step.total_kernel_headroom_us, 4),
        "total_compiler_leak_us": round(step.total_compiler_leak_us, 4),
        "total_law_miss_us": round(step.total_law_miss_us, 4),
        "ranked_targets": [
            {
                "phase": p.phase,
                "action": str(p.action),
                "recoverable_us": round(p.recoverable_us, 4),
                "reason": p.reason,
            }
            for p in step.ranked_targets
        ],
        "phases": [
            {
                "phase": p.phase,
                "action": str(p.action),
                "recoverable_us": round(p.recoverable_us, 4),
                "reason": p.reason,
                "solver_gap_us": round(p.decomp.solver_gap_us, 4),
                "kernel_headroom_us": round(p.decomp.kernel_headroom_us, 4),
                "compiler_leak_us": round(p.decomp.compiler_leak_us, 4),
                "law_miss_us": round(p.decomp.law_miss_us, 4),
                "telescoping_residual_us": round(p.decomp.telescoping_residual_us(p.evidence), 9),
            }
            for p in step.phases
        ],
    }
    print(json.dumps(out, indent=2))
    return 2 if step.has_contradiction else 0


def run_admit_proposal(args: argparse.Namespace) -> int:
    raw = load_json_payload(args.input)
    if not isinstance(raw, Mapping):
        raise SsaError("admit-proposal input must be a JSON object")
    evidences = parse_phase_evidences(raw)
    if args.target_phases is not None:
        targets = [s.strip() for s in args.target_phases.split(",") if s.strip()]
    else:
        raw_targets = raw.get("target_phases")
        if not isinstance(raw_targets, list):
            raise SsaError("admit-proposal requires 'target_phases' list or --target-phases")
        targets = [str(x) for x in raw_targets]
    if args.claimed_saving_us is not None:
        claimed = float(args.claimed_saving_us)
    elif "claimed_saving_us" in raw:
        claimed = float(raw["claimed_saving_us"])
    else:
        raise SsaError("admit-proposal requires 'claimed_saving_us' or --claimed-saving-us")
    try:
        step = diagnose_step(evidences, law_rel_tol=args.law_rel_tol)
        verdict = admit_proposal(step, targets, claimed)
    except ValueError as exc:
        raise SsaError(str(exc)) from exc
    out: dict[str, Any] = {
        "admitted": verdict.admitted,
        "status": str(verdict.status),
        "target_phases": list(verdict.target_phases),
        "claimed_saving_us": round(verdict.claimed_saving_us, 4),
        "max_physical_saving_us": round(verdict.max_physical_saving_us, 4),
        "reason": verdict.reason,
    }
    print(json.dumps(out, indent=2))
    return 0 if verdict.admitted else 2
