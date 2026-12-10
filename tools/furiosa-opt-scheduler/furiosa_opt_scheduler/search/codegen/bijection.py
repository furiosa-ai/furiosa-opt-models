"""Single-source-of-truth Rust schema verifier and Trace(emit(ast)) == ast bijection prover."""

from __future__ import annotations

import json
from collections.abc import Mapping as PyMapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from ...ir.program import SsaError, StrEnum
from . import algebra as alg

EnumT = TypeVar("EnumT", bound=StrEnum)
ValT = TypeVar("ValT")


@dataclass(frozen=True, slots=True)
class SchemaDiff:
    type_name: str
    missing: Sequence[str] = ()
    extra: Sequence[str] = ()
    order_mismatch: bool = False


@dataclass(frozen=True, slots=True)
class SchemaCheckResult:
    matched: bool
    missing_types: Sequence[str] = ()
    extra_types: Sequence[str] = ()
    diffs: Sequence[SchemaDiff] = ()
    reason: str = ""


@dataclass(frozen=True, slots=True)
class BijectionCheckResult:
    matched: bool
    mismatch_path: str = ""
    expected_value: str = ""
    actual_value: str = ""
    reason: str = ""


def parse_json_object(raw_json: str, label: str) -> dict[str, Any]:
    try:
        parsed: Any = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SsaError(f"invalid {label} JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SsaError(f"{label} JSON root must be an object")
    return parsed


def req(obj: PyMapping[str, Any], key: str, typ: type[ValT], path: str) -> ValT:
    val = obj.get(key)
    if not isinstance(val, typ) or (typ is int and isinstance(val, bool)):
        raise SsaError(f"expected {typ.__name__} at {path}.{key}")
    return val


def parse_enum(enum_cls: type[EnumT], raw: str, path: str) -> EnumT:
    try:
        return enum_cls(raw)
    except ValueError as exc:
        raise SsaError(f"unknown {enum_cls.__name__} variant {raw!r} at {path}") from exc


def parse_mapping(o: PyMapping[str, Any], p: str) -> alg.Mapping:
    s = req(o, "sequence", PyMapping, p)
    seq = alg.SequenceMapping(
        req(s, "tile_rows", int, f"{p}.seq"), req(s, "depth", int, f"{p}.seq")
    )
    mem = parse_enum(alg.MemoryLevel, req(o, "memory", str, p), f"{p}.memory")
    c, cl, pe = req(o, "chip", int, p), req(o, "cluster", int, p), req(o, "pe", int, p)
    sf, sp = req(o, "slice_factor", int, p), req(o, "sram_pages", int, p)
    return alg.validate_mapping(alg.Mapping(mem, c, cl, pe, sf, seq, sp))


def parse_stmt(raw: Any, p: str) -> alg.ScheduleStmt:
    if not isinstance(raw, PyMapping):
        raise SsaError(f"statement at {p} must be an object")
    if isinstance(k := raw.get("kind"), str):
        tag, b = k, raw
    elif (
        len(raw) == 1
        and isinstance(tag := next(iter(raw)), str)
        and isinstance(raw[tag], PyMapping)
    ):
        b = raw[tag]
    else:
        raise SsaError(f"unrecognized statement tag encoding at {p}")
    bind = req(b, "bind", str, p)
    if tag == "Run":
        args = req(b, "args", list, p)
        if not all(isinstance(a, str) for a in args):
            raise SsaError(f"Run.args must contain only strings at {p}")
        mo = req(b, "method", PyMapping, p)
        eng = parse_enum(alg.Engine, req(mo, "engine", str, f"{p}.method"), f"{p}.method.engine")
        qt = parse_enum(
            alg.Quantization, req(mo, "quantization", str, f"{p}.method"), f"{p}.method.q"
        )
        mp = parse_mapping(req(b, "mapping", PyMapping, p), f"{p}.mapping")
        return alg.RunStmt(bind, req(b, "op", str, p), mp, alg.Method(eng, qt), tuple(args))
    if tag == "Convert":
        mp = parse_mapping(req(b, "to_mapping", PyMapping, p), f"{p}.to_mapping")
        tr = parse_enum(alg.Transfer, req(b, "transfer", str, p), f"{p}.transfer")
        return alg.ConvertStmt(bind, mp, tr, req(b, "arg", str, p))
    if tag == "Each":
        ax, cnt, init = req(b, "axis", str, p), req(b, "count", int, p), req(b, "init", str, p)
        iv, cv = req(b, "index_var", str, p), req(b, "carry_var", str, p)
        return alg.EachStmt(
            bind, ax, cnt, init, iv, cv, parse_block(req(b, "body", PyMapping, p), f"{p}.body")
        )
    raise SsaError(f"unknown Schedule statement kind {tag!r} at {p}")


def parse_block(obj: PyMapping[str, Any], p: str) -> alg.ScheduleBlock:
    params: list[alg.ParamBinding] = []
    for i, item in enumerate(req(obj, "params", list, p)):
        if not isinstance(item, PyMapping):
            raise SsaError(f"param at {p}.params[{i}] must be an object")
        pp = f"{p}.params[{i}]"
        mp = parse_mapping(req(item, "mapping", PyMapping, pp), f"{pp}.mapping")
        params.append(alg.ParamBinding(req(item, "name", str, pp), mp))
    stmts = tuple(
        parse_stmt(s, f"{p}.stmts[{i}]") for i, s in enumerate(req(obj, "stmts", list, p))
    )
    return alg.ScheduleBlock(
        req(obj, "fn_name", str, p), tuple(params), stmts, req(obj, "result", str, p)
    )


def mismatch(path: str, exp: object, act: object) -> BijectionCheckResult:
    msg = f"AST mismatch at {path}: expected {exp!r}, got {act!r}"
    return BijectionCheckResult(False, path, repr(exp), repr(act), msg)


def cmp_attrs(
    exp: object, act: object, attrs: Sequence[str], p: str
) -> BijectionCheckResult | None:
    for a in attrs:
        if (ev := getattr(exp, a)) != (av := getattr(act, a)):
            return mismatch(f"{p}.{a}", ev, av)
    return None


def compare_blocks(
    exp: alg.ScheduleBlock, act: alg.ScheduleBlock, pfx: str = ""
) -> BijectionCheckResult | None:
    jn = (lambda f: f"{pfx}.{f}") if pfx else (lambda f: f)
    if exp.fn_name != act.fn_name:
        return mismatch(jn("fn_name"), exp.fn_name, act.fn_name)
    if len(exp.params) != len(act.params):
        return mismatch(jn("params.length"), len(exp.params), len(act.params))
    for i, (ep, ap) in enumerate(zip(exp.params, act.params, strict=True)):
        if (d := cmp_attrs(ep, ap, ("name", "mapping"), jn(f"params[{i}]"))) is not None:
            return d
    if len(exp.stmts) != len(act.stmts):
        return mismatch(jn("stmts.length"), len(exp.stmts), len(act.stmts))
    for i, (es, as_) in enumerate(zip(exp.stmts, act.stmts, strict=True)):
        sp = jn(f"stmts[{i}]")
        if type(es) is not type(as_):
            return mismatch(f"{sp}.kind", type(es).__name__, type(as_).__name__)
        match es:
            case alg.RunStmt():
                d = cmp_attrs(es, as_, ("bind", "op", "mapping", "method", "args"), sp)
            case alg.ConvertStmt():
                d = cmp_attrs(es, as_, ("bind", "to_mapping", "transfer", "arg"), sp)
            case alg.EachStmt():
                assert isinstance(as_, alg.EachStmt)
                ec = ("bind", "axis", "count", "init", "index_var", "carry_var")
                d = cmp_attrs(es, as_, ec, sp) or compare_blocks(es.body, as_.body, f"{sp}.body")
        if d is not None:
            return d
    return mismatch(jn("result"), exp.result, act.result) if exp.result != act.result else None


def verify_rust_schema(rust_schema_json: str) -> SchemaCheckResult:
    raw = parse_json_object(rust_schema_json, "Rust schema")
    miss_t = tuple(k for k in alg.SCHEMA_MANIFEST if k not in raw)
    extra_t = tuple(sorted(k for k in raw if k not in alg.SCHEMA_MANIFEST))
    diffs: list[SchemaDiff] = []
    for name, exp_items in alg.SCHEMA_MANIFEST.items():
        if name not in raw:
            continue
        act_raw = raw[name]
        if not isinstance(act_raw, list) or not all(isinstance(x, str) for x in act_raw):
            raise SsaError(f"Rust schema entry {name!r} must be a list of strings")
        et, at = tuple(exp_items), tuple(act_raw)
        if et != at:
            ms, ex = tuple(x for x in et if x not in at), tuple(x for x in at if x not in et)
            diffs.append(SchemaDiff(name, ms, ex, not ms and not ex))
    if not miss_t and not extra_t and not diffs:
        return SchemaCheckResult(matched=True)
    d_nms = tuple(d.type_name for d in diffs)
    parts = [
        f"{k}={v}" for k, v in (("missing", miss_t), ("extra", extra_t), ("diffs", d_nms)) if v
    ]
    return SchemaCheckResult(False, miss_t, extra_t, tuple(diffs), "; ".join(parts))


def verify_trace_bijection(expected: alg.ScheduleBlock, traced_json: str) -> BijectionCheckResult:
    traced = parse_block(parse_json_object(traced_json, "Trace AST"), "root")
    return compare_blocks(expected, traced) or BijectionCheckResult(matched=True)
