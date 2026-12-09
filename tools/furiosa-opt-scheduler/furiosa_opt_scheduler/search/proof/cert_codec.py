"""Strict JSON codec for frozen proof certificates (TCB: zero solver imports)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isfinite
from typing import Any

from ...ir.program import FrozenMapping, SsaError
from ..space.cuts import DominanceWitness
from .cert import (
    DualProof,
    HierarchicalCertificate,
    LeafRecord,
    ProofCertificate,
    RegionCertificate,
)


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


def _opt_order(val: Any) -> tuple[str, ...] | None:
    if val is None:
        return None
    if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
        raise SsaError("op_order must be list of strings or null")
    return tuple(val)


def _omode(val: Any) -> str:
    s = "dag" if val is None else str(val)
    if s not in ("dag", "fixed"):
        raise SsaError(f"unknown order_mode: {s!r}")
    return s


def _map_flt(raw: Mapping[str, Any], prefix: str) -> FrozenMapping[str, float]:
    return FrozenMapping({str(k): _flt(v, f"{prefix}.{k}") for k, v in raw.items()})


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


def _base_out(c: ProofCertificate | HierarchicalCertificate, kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "program_name": c.program_name,
        "chosen": c.chosen.to_dict(),
        "lower_bound_us": c.lower_bound_us,
        "upper_bound_us": c.upper_bound_us,
        "dominance_witnesses": _wits_out(c.dominance_witnesses),
        "domain_bounded": c.domain_bounded,
        "chips": c.chips,
        "op_order": None if c.op_order is None else list(c.op_order),
        "order_mode": c.order_mode,
    }


def _cert_out(c: ProofCertificate) -> dict[str, Any]:
    return {
        **_base_out(c, "flat"),
        "engine_lbs": c.engine_lbs.to_dict(),
        "dual_proofs": [
            {
                "mode": d.mode,
                "claimed_lb_us": d.claimed_lb_us,
                "potentials": [[u, v, m.to_dict()] for u, v, m in d.potentials],
                "path_ops": list(d.path_ops),
                "path_ports": [list(p) for p in d.path_ports],
            }
            for d in c.dual_proofs
        ],
        "leaves": [
            {"prefix": [list(p) for p in lf.prefix], "lb_us": lf.lb_us, "status": lf.status}
            for lf in c.leaves
        ],
    }


def _tail_in(
    raw: Mapping[str, Any],
) -> tuple[tuple[DominanceWitness, ...], bool, int, tuple[str, ...] | None, str]:
    return (
        _wits_in(raw.get("dominance_witnesses", ())),
        _bool(raw.get("domain_bounded", False), "domain_bounded"),
        _int(raw.get("chips", 1), "chips"),
        _opt_order(raw.get("op_order")),
        _omode(raw.get("order_mode")),
    )


def _cert_in(raw: Mapping[str, Any]) -> ProofCertificate:
    if not isinstance(raw.get("chosen"), Mapping) or not isinstance(raw.get("engine_lbs"), Mapping):
        raise SsaError("certificate missing chosen or engine_lbs object")
    duals = tuple(
        DualProof(
            str(d["mode"]),
            _flt(d["claimed_lb_us"], "claimed_lb_us"),
            tuple((str(u), str(v), _map_flt(m, "phi")) for u, v, m in d.get("potentials", ())),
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
        _map_flt(raw["engine_lbs"], "engine_lbs"),
        duals,
        leaves,
        *_tail_in(raw),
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
    return json.dumps(
        {
            **_base_out(cert, "hierarchical"),
            "outer_engine_lbs": cert.outer_engine_lbs.to_dict(),
            "regions": regs,
        },
        indent=2,
        allow_nan=False,
    )


def certificate_from_json(text: str) -> ProofCertificate | HierarchicalCertificate:
    def _no_nf(tok: str) -> Any:
        raise SsaError(f"non-finite JSON constant: {tok}")

    try:
        raw: Any = json.loads(text, parse_constant=_no_nf)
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
    return HierarchicalCertificate(
        str(raw["program_name"]),
        FrozenMapping({str(k): str(v) for k, v in raw["chosen"].items()}),
        _flt(raw["lower_bound_us"], "lower_bound_us"),
        _flt(raw["upper_bound_us"], "upper_bound_us"),
        _map_flt(raw["outer_engine_lbs"], "outer_engine_lbs"),
        regs,
        *_tail_in(raw),
    )
