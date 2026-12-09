"""Strict JSON codec for frozen proof certificates (TCB: zero solver imports)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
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


def to_plain(obj: Any) -> Any:
    if isinstance(obj, FrozenMapping):
        return {k: to_plain(v) for k, v in obj.items()}
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return [to_plain(x) for x in obj]
    return obj


def s_int(v: Any, nm: str) -> int:
    if isinstance(v, bool) or type(v) is not int:
        raise SsaError(f"{nm} must be int, got {type(v).__name__}")
    return v


def s_flt(v: Any, nm: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SsaError(f"{nm} must be finite number, got {type(v).__name__}")
    try:
        out = float(v)
    except OverflowError as exc:
        raise SsaError(f"{nm} overflows IEEE-754 float") from exc
    if not isfinite(out):
        raise SsaError(f"{nm} must be finite")
    return out


def s_bool(v: Any, nm: str) -> bool:
    if not isinstance(v, bool):
        raise SsaError(f"{nm} must be bool, got {type(v).__name__}")
    return v


def flt_map(raw: Mapping[str, Any], pfx: str) -> FrozenMapping[str, float]:
    return FrozenMapping({str(k): s_flt(v, f"{pfx}.{k}") for k, v in raw.items()})


def decode_tail(
    raw: Mapping[str, Any],
) -> tuple[
    tuple[DominanceWitness, ...],
    bool,
    int,
    tuple[str, ...] | None,
    str,
    FrozenMapping[str, str] | None,
]:
    wits = tuple(
        DominanceWitness(
            str(w["op_name"]),
            str(w["loser"]),
            str(w["winner"]),
            tuple(s_int(x, "step_map") for x in w["step_map"]),
        )
        for w in raw.get("dominance_witnesses", ())
    )
    oo = raw.get("op_order")
    if oo is not None and (not isinstance(oo, list) or any(not isinstance(x, str) for x in oo)):
        raise SsaError("op_order must be list of strings or null")
    eb = raw.get("edge_bridges")
    if eb is not None:
        if not isinstance(eb, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in eb.items()
        ):
            raise SsaError("edge_bridges must be object of string pairs or null")
    md = "dag" if raw.get("order_mode") is None else str(raw["order_mode"])
    if md not in ("dag", "fixed"):
        raise SsaError(f"unknown order_mode: {md!r}")
    bm = None if eb is None else FrozenMapping({str(k): str(v) for k, v in eb.items()})
    return (
        wits,
        s_bool(raw.get("domain_bounded", False), "domain_bounded"),
        s_int(raw.get("chips", 1), "chips"),
        None if oo is None else tuple(oo),
        md,
        bm,
    )


def decode_flat(raw: Mapping[str, Any]) -> ProofCertificate:
    if not isinstance(raw.get("chosen"), Mapping) or not isinstance(raw.get("engine_lbs"), Mapping):
        raise SsaError("certificate missing chosen or engine_lbs object")
    duals = [
        DualProof(
            str(d["mode"]),
            s_flt(d["claimed_lb_us"], "claimed_lb_us"),
            tuple((str(u), str(v), flt_map(mp, "phi")) for u, v, mp in d.get("potentials", ())),
            tuple(str(x) for x in d.get("path_ops", ())),
            tuple((s_int(a, "in_port"), s_int(b, "out_port")) for a, b in d.get("path_ports", ())),
        )
        for d in raw.get("dual_proofs", ())
    ]
    lvs = tuple(
        LeafRecord(
            tuple((str(k), str(v)) for k, v in lf["prefix"]),
            s_flt(lf["lb_us"], "leaf.lb_us"),
            str(lf["status"]),
        )
        for lf in raw.get("leaves", ())
    )
    ch = FrozenMapping({str(k): str(v) for k, v in raw["chosen"].items()})
    lb, ub = (
        s_flt(raw["lower_bound_us"], "lower_bound_us"),
        s_flt(raw["upper_bound_us"], "upper_bound_us"),
    )
    return ProofCertificate(
        str(raw["program_name"]),
        ch,
        lb,
        ub,
        flt_map(raw["engine_lbs"], "engine_lbs"),
        tuple(duals),
        lvs,
        *decode_tail(raw),
    )


def certificate_to_json(cert: ProofCertificate | HierarchicalCertificate) -> str:
    kind = "flat" if isinstance(cert, ProofCertificate) else "hierarchical"
    payload = {"kind": kind, **to_plain(cert)}
    if kind == "hierarchical":
        for reg in payload["regions"]:
            reg["cert"]["kind"] = "flat"
    return json.dumps(payload, indent=2, allow_nan=False)


def certificate_from_json(text: str) -> ProofCertificate | HierarchicalCertificate:
    def reject(tok: str) -> Any:
        raise SsaError(f"non-finite JSON constant: {tok}")

    try:
        raw: Any = json.loads(text, parse_constant=reject)
    except json.JSONDecodeError as exc:
        raise SsaError(f"invalid certificate JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise SsaError("certificate JSON must be an object")
    kind = raw.get("kind", "flat")
    if kind == "flat":
        return decode_flat(raw)
    if kind != "hierarchical":
        raise SsaError(f"unknown certificate kind: {kind!r}")
    regs = tuple(
        RegionCertificate(
            str(r["region_name"]),
            str(r["kind"]),
            s_int(r["count"], "region.count"),
            s_int(r["active_arm"], "region.active_arm")
            if r.get("active_arm") is not None
            else None,
            decode_flat(r["cert"]),
        )
        for r in raw.get("regions", ())
    )
    ch = FrozenMapping({str(k): str(v) for k, v in raw["chosen"].items()})
    lb, ub = (
        s_flt(raw["lower_bound_us"], "lower_bound_us"),
        s_flt(raw["upper_bound_us"], "upper_bound_us"),
    )
    return HierarchicalCertificate(
        str(raw["program_name"]),
        ch,
        lb,
        ub,
        flt_map(raw["outer_engine_lbs"], "outer_engine_lbs"),
        regs,
        *decode_tail(raw),
    )
