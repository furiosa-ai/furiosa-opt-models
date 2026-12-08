"""Frozen proof certificates, verdicts, and strict JSON codec (TCB: zero solver imports)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

from ...ir.program import FrozenMapping, SsaError, StrEnum
from ..space.cuts import DominanceWitness


class VerdictStatus(StrEnum):
    PROVEN_OPTIMAL = "proven_optimal"
    VALID_GAP = "valid_gap"
    CONTRADICTION = "contradiction"
    INVALID = "invalid"


class WaitStatus(StrEnum):
    SAFE = "safe"
    RACE = "race"
    INCOMPLETE = "incomplete"
    INVALID_GRAPH = "invalid_graph"


@dataclass(frozen=True, slots=True)
class DualProof:
    mode: str
    claimed_lb_us: float
    potentials: tuple[tuple[str, str, FrozenMapping[str, float]], ...] = ()
    path_ops: tuple[str, ...] = ()
    path_ports: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class LeafRecord:
    prefix: tuple[tuple[str, str], ...]
    lb_us: float
    status: str


@dataclass(frozen=True, slots=True)
class ProofCertificate:
    program_name: str
    chosen: FrozenMapping[str, str]
    lower_bound_us: float
    upper_bound_us: float
    engine_lbs: FrozenMapping[str, float]
    dual_proofs: tuple[DualProof, ...] = ()
    leaves: tuple[LeafRecord, ...] = ()
    dominance_witnesses: tuple[DominanceWitness, ...] = ()
    domain_bounded: bool = False
    chips: int = 1


@dataclass(frozen=True, slots=True)
class RegionCertificate:
    region_name: str
    kind: str
    count: int
    active_arm: int | None
    cert: ProofCertificate


@dataclass(frozen=True, slots=True)
class HierarchicalCertificate:
    program_name: str
    chosen: FrozenMapping[str, str]
    lower_bound_us: float
    upper_bound_us: float
    outer_engine_lbs: FrozenMapping[str, float]
    regions: tuple[RegionCertificate, ...] = ()
    dominance_witnesses: tuple[DominanceWitness, ...] = ()
    domain_bounded: bool = False
    chips: int = 1


@dataclass(frozen=True, slots=True)
class Verdict:
    status: VerdictStatus
    verified: bool
    lower_bound_us: float
    upper_bound_us: float
    gap_ratio: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WaitVerdict:
    status: WaitStatus
    checked_pairs: int
    races: tuple[tuple[str, str, str], ...] = ()
    reasons: tuple[str, ...] = ()


def _reject_nonfinite(token: str) -> Any:
    raise SsaError(f"non-finite JSON constant: {token}")


def _int(val: Any, name: str) -> int:
    if isinstance(val, bool) or type(val) is not int:
        raise SsaError(f"{name} must be int, got {type(val).__name__}")
    return val


def _flt(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SsaError(f"{name} must be finite number, got {type(val).__name__}")
    try:
        out = float(val)
    except OverflowError as exc:
        raise SsaError(f"{name} overflows IEEE-754 float") from exc
    if not isfinite(out):
        raise SsaError(f"{name} must be finite")
    return out


def _bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise SsaError(f"{name} must be bool, got {type(val).__name__}")
    return val


def _wits_out(wits: tuple[DominanceWitness, ...]) -> list[dict[str, Any]]:
    return [
        {"op_name": w.op_name, "loser": w.loser, "winner": w.winner, "step_map": list(w.step_map)}
        for w in wits
    ]


def _wits_in(raw: Any) -> tuple[DominanceWitness, ...]:
    return tuple(
        DominanceWitness(
            str(w["op_name"]),
            str(w["loser"]),
            str(w["winner"]),
            tuple(_int(x, "step_map") for x in w["step_map"]),
        )
        for w in raw
    )


def _cert_out(c: ProofCertificate) -> dict[str, Any]:
    duals = [
        {
            "mode": d.mode,
            "claimed_lb_us": d.claimed_lb_us,
            "potentials": [[u, v, m.to_dict()] for u, v, m in d.potentials],
            "path_ops": list(d.path_ops),
            "path_ports": [list(p) for p in d.path_ports],
        }
        for d in c.dual_proofs
    ]
    leaves = [
        {"prefix": [list(p) for p in lf.prefix], "lb_us": lf.lb_us, "status": lf.status}
        for lf in c.leaves
    ]
    return {
        "kind": "flat",
        "program_name": c.program_name,
        "chosen": c.chosen.to_dict(),
        "lower_bound_us": c.lower_bound_us,
        "upper_bound_us": c.upper_bound_us,
        "engine_lbs": c.engine_lbs.to_dict(),
        "dual_proofs": duals,
        "leaves": leaves,
        "dominance_witnesses": _wits_out(c.dominance_witnesses),
        "domain_bounded": c.domain_bounded,
        "chips": c.chips,
    }


def _cert_in(raw: Mapping[str, Any]) -> ProofCertificate:
    if not isinstance(raw.get("chosen"), Mapping) or not isinstance(raw.get("engine_lbs"), Mapping):
        raise SsaError("certificate missing chosen or engine_lbs object")
    duals = tuple(
        DualProof(
            str(d["mode"]),
            _flt(d["claimed_lb_us"], "claimed_lb_us"),
            tuple(
                (str(u), str(v), FrozenMapping({str(k): _flt(x, "phi") for k, x in m.items()}))
                for u, v, m in d.get("potentials", ())
            ),
            tuple(str(x) for x in d.get("path_ops", ())),
            tuple((_int(a, "in_port"), _int(b, "out_port")) for a, b in d.get("path_ports", ())),
        )
        for d in raw.get("dual_proofs", ())
    )
    leaves = tuple(
        LeafRecord(
            tuple((str(k), str(v)) for k, v in lf["prefix"]),
            _flt(lf["lb_us"], "leaf.lb_us"),
            str(lf["status"]),
        )
        for lf in raw.get("leaves", ())
    )
    return ProofCertificate(
        str(raw["program_name"]),
        FrozenMapping({str(k): str(v) for k, v in raw["chosen"].items()}),
        _flt(raw["lower_bound_us"], "lower_bound_us"),
        _flt(raw["upper_bound_us"], "upper_bound_us"),
        FrozenMapping({str(k): _flt(v, f"engine_lbs.{k}") for k, v in raw["engine_lbs"].items()}),
        duals,
        leaves,
        _wits_in(raw.get("dominance_witnesses", ())),
        _bool(raw.get("domain_bounded", False), "domain_bounded"),
        _int(raw.get("chips", 1), "chips"),
    )


def certificate_to_json(cert: ProofCertificate | HierarchicalCertificate) -> str:
    if isinstance(cert, ProofCertificate):
        return json.dumps(_cert_out(cert), indent=2, allow_nan=False)
    regs = [
        {
            "region_name": r.region_name,
            "kind": r.kind,
            "count": r.count,
            "active_arm": r.active_arm,
            "cert": _cert_out(r.cert),
        }
        for r in cert.regions
    ]
    payload: dict[str, Any] = {
        "kind": "hierarchical",
        "program_name": cert.program_name,
        "chosen": cert.chosen.to_dict(),
        "lower_bound_us": cert.lower_bound_us,
        "upper_bound_us": cert.upper_bound_us,
        "outer_engine_lbs": cert.outer_engine_lbs.to_dict(),
        "regions": regs,
        "dominance_witnesses": _wits_out(cert.dominance_witnesses),
        "domain_bounded": cert.domain_bounded,
        "chips": cert.chips,
    }
    return json.dumps(payload, indent=2, allow_nan=False)


def certificate_from_json(text: str) -> ProofCertificate | HierarchicalCertificate:
    try:
        raw: Any = json.loads(text, parse_constant=_reject_nonfinite)
    except json.JSONDecodeError as exc:
        raise SsaError(f"invalid certificate JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise SsaError("certificate JSON must be an object")
    kind = raw.get("kind", "flat")
    if kind == "flat":
        return _cert_in(raw)
    if kind != "hierarchical":
        raise SsaError(f"unknown certificate kind: {kind!r}")
    regs = tuple(
        RegionCertificate(
            str(r["region_name"]),
            str(r["kind"]),
            _int(r["count"], "region.count"),
            _int(r["active_arm"], "region.active_arm") if r.get("active_arm") is not None else None,
            _cert_in(r["cert"]),
        )
        for r in raw.get("regions", ())
    )
    outer = FrozenMapping(
        {str(k): _flt(v, f"outer_engine_lbs.{k}") for k, v in raw["outer_engine_lbs"].items()}
    )
    return HierarchicalCertificate(
        str(raw["program_name"]),
        FrozenMapping({str(k): str(v) for k, v in raw["chosen"].items()}),
        _flt(raw["lower_bound_us"], "lower_bound_us"),
        _flt(raw["upper_bound_us"], "upper_bound_us"),
        outer,
        regs,
        _wits_in(raw.get("dominance_witnesses", ())),
        _bool(raw.get("domain_bounded", False), "domain_bounded"),
        _int(raw.get("chips", 1), "chips"),
    )
