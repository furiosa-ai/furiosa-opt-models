"""Scalar expression evaluation, constant parsing, and binding helpers for vISA IR."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import program as pr

SCALAR_TYPES = frozenset("Bool I32 U32 I64 U64".split())
INT_CONST_TAGS = frozenset("Usize Isize I32 U32 I64 U64 I8 I16 I4".split())
BIN_OPS = frozenset("Add Sub Mul Div Rem Shl Eq Lt Le Ne Ge Gt".split())


def require_int(raw: Any, ctx: str, *, min_val: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_val:
        raise pr.SsaError(f"expected integer >= {min_val} for {ctx}, got {raw!r}")
    return raw


def require_mapping(raw: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise pr.SsaError(f"expected object for {ctx}, got {type(raw).__name__}")
    return raw


def require_list(raw: Any, ctx: str, *, non_empty: bool = False) -> list[Any]:
    if not isinstance(raw, list) or (non_empty and not raw):
        raise pr.SsaError(f"expected {'non-empty ' if non_empty else ''}list for {ctx}")
    return raw


def single_variant(raw: Any, ctx: str) -> list[Any]:
    if isinstance(raw, str):
        return [raw, None]
    obj = require_mapping(raw, ctx)
    if len(obj) != 1:
        raise pr.SsaError(f"expected single-variant enum for {ctx}, got {sorted(obj)}")
    return [str(k := next(iter(obj))), obj[k]]


def unwrap_tensor_var(raw: Any, ctx: str) -> int:
    if isinstance(raw, list) and len(raw) == 1:
        return unwrap_tensor_var(raw[0], ctx)
    if isinstance(raw, Mapping) and len(raw) == 1:
        k = str(next(iter(raw)))
        if k in ("TensorViewMutVar", "TensorVar"):
            return unwrap_tensor_var(raw[k], ctx)
    return require_int(raw, ctx)


def parse_const(raw: Any) -> int | bool | float | None:
    tag, val = single_variant(raw, "Const")
    if tag == "Unit" and val is None:
        return None
    if tag == "Bool" and isinstance(val, bool):
        return val
    if tag in ("Int", "Float"):
        it, iv = single_variant(val, tag)
        if tag == "Int" and it in INT_CONST_TAGS and type(iv) is int:
            return iv
        if tag == "Float" and it == "F32":
            if iv is None:
                return float("nan")
            if type(iv) in (int, float):
                return float(iv)
        if tag == "Float" and it == "Bf16" and type(iv) is int and 0 <= iv <= 65_535:
            return iv
        if tag == "Float" and it == "F8e4m3" and type(iv) is int and 0 <= iv <= 255:
            return iv
    raise pr.SsaError(f"invalid Const: {raw!r}")


def parse_scalar_key(raw: Any) -> int:
    s = str(raw)
    if not s.isdigit():
        raise pr.SsaError(f"invalid ScalarVar constant key: {raw!r}")
    return int(s)


def parse_spm_write_kind(raw: Any) -> None:
    kt, kp = single_variant(raw, "SpmWriteKind")
    if kt == "Zero" and kp is None:
        return
    if kt == "Store":
        st = require_mapping(kp, "SpmWriteKind::Store")
        require_int(st.get("index"), "SpmWriteKind::Store.index")
        require_int(st.get("value"), "SpmWriteKind::Store.value")
        return
    raise pr.SsaError(f"invalid SpmWriteKind: {raw!r}")


def parse_output_binding(raw: Any, ctx_name: str) -> list[int | None]:
    tag, payload = single_variant(raw, f"{ctx_name}.output")
    g = require_mapping(payload, f"OutputBinding::{tag}").get
    res = require_int(g("result"), f"{tag}.result")
    if tag in ("Fresh", "WriteView"):
        tgt = None if tag == "Fresh" else unwrap_tensor_var(g("target"), "WriteView.target")
        return [res, tgt]
    raise pr.SsaError(f"unknown OutputBinding variant: {tag!r}")


def parse_tu_inputs(raw: Any) -> list[int]:
    ti, ri = require_mapping(raw, "TensorUnitInputs"), require_int
    ins = [ri(ti.get("sram_input"), "sram_input")]
    ins += [ri(ti[k], k) for k in ("interleaved_input",) if ti.get(k) is not None]
    ins += [ri(v, "vrf") for v in require_list(ti.get("vrf_inputs"), "vrf_inputs")]
    return ins + [ri(ti[k], k) for k in ("trf_input",) if ti.get(k) is not None]


def parse_loop_hint(
    raw: Any, *, allow_shorthand: bool = False
) -> str | dict[str, dict[str, int]] | None:
    if raw is None:
        return None
    if allow_shorthand:
        if raw in ("Unroll", "unroll"):
            return "Unroll"
        if isinstance(raw, str) and raw.lower().startswith("bound(") and raw.endswith(")"):
            if (tok := raw[6:-1].strip()).isdigit() and int(tok) >= 1:
                return {"Bound": {"max": int(tok)}}
            raise pr.SsaError(f"unsupported loop_hint: {raw!r}")
        if type(raw) is int and raw >= 1:
            return {"Bound": {"max": raw}}
    ht, hp = single_variant(raw, "LoopHint")
    if ht == "Bound":
        mp = require_mapping(hp, "Bound")
        if set(mp) != {"max"}:
            raise pr.SsaError(f"invalid LoopHint::Bound: {raw!r}")
        return {"Bound": {"max": require_int(mp["max"], "Bound.max", min_val=1)}}
    if ht == "Unroll" and hp is None:
        return "Unroll"
    raise pr.SsaError(f"unknown LoopHint: {raw!r}")


def loop_hint_bound(raw: Any) -> int | None:
    hint = parse_loop_hint(raw)
    return hint["Bound"]["max"] if isinstance(hint, dict) else None


def apply_binop(op: str, lv: int, rv: int) -> int | bool | None:
    ops: dict[str, int | bool | None] = {
        "Add": lv + rv,
        "Sub": lv - rv,
        "Mul": lv * rv,
        "Div": int(lv / rv) if rv != 0 else None,
        "Rem": lv - int(lv / rv) * rv if rv != 0 else None,
        "Shl": (lv << rv) if 0 <= rv < 64 else None,
        "Eq": lv == rv,
        "Ne": lv != rv,
        "Lt": lv < rv,
        "Le": lv <= rv,
        "Gt": lv > rv,
        "Ge": lv >= rv,
    }
    return ops[op]


def eval_scalar_value(expr: Any, consts: Mapping[int, Any] | None = None) -> int | bool | None:
    cs = consts if consts is not None else {}
    if type(expr) is int:
        require_int(expr, "ScalarExpr")
        v = cs.get(expr)
        return v if isinstance(v, (int, bool)) else None
    tag, val = single_variant(expr, "ScalarExpr")
    if tag == "Var":
        v = cs.get(require_int(val, "ScalarExpr::Var"))
        return v if isinstance(v, (int, bool)) else None
    if tag == "Const":
        cv = parse_const(val)
        return cv if isinstance(cv, (int, bool)) else None
    if tag == "BinaryOp":
        items = require_list(val, "ScalarExpr::BinaryOp")
        if len(items) != 3 or not isinstance(items[0], str) or items[0] not in BIN_OPS:
            raise pr.SsaError(f"invalid ScalarExpr::BinaryOp: {val!r}")
        lv, rv = eval_scalar_value(items[1], cs), eval_scalar_value(items[2], cs)
        return apply_binop(items[0], lv, rv) if type(lv) is int and type(rv) is int else None
    if tag == "UnaryOp":
        items = require_list(val, "ScalarExpr::UnaryOp")
        if len(items) != 2 or not isinstance(items[0], str):
            raise pr.SsaError(f"invalid ScalarExpr::UnaryOp: {val!r}")
        eval_scalar_value(items[1], cs)
        return None
    if tag == "Cast":
        return eval_scalar_value(require_mapping(val, "ScalarExpr::Cast").get("operand"), cs)
    if tag == "Ternary":
        obj = require_mapping(val, "ScalarExpr::Ternary")
        cv = eval_scalar_value(obj.get("cond"), cs)
        tv = eval_scalar_value(obj.get("then_expr"), cs)
        ev = eval_scalar_value(obj.get("else_expr"), cs)
        return None if cv is None else (tv if bool(cv) else ev)
    raise pr.SsaError(f"unknown ScalarExpr variant: {tag!r}")


def eval_scalar_expr(expr: Any, consts: Mapping[int, Any] | None = None) -> int | None:
    v = eval_scalar_value(expr, consts)
    return v if type(v) is int else None


def parse_for_phis(pay: Mapping[str, Any]) -> list[list[int]]:
    if pay.get("loop_carried") is not None:
        ks = ("initial", "current", "next", "result")
        return [
            [require_int(require_mapping(x, "LC").get(k), k) for k in ks]
            for x in require_list(pay.get("loop_carried"), "lc")
        ]
    if pay.get("phi_functions") is not None:
        rows: list[list[int]] = []
        for x in require_list(pay.get("phi_functions"), "phi_functions"):
            pm = require_mapping(x, "PhiFunction")
            lhs, r1, r2 = (require_int(pm.get(k), k) for k in ("lhs", "rhs1", "rhs2"))
            rows.append([r1, lhs, r2, lhs])
        return rows
    require_list(pay.get("loop_carried"), "lc")
    return []


def parse_branch_phis(pay: Mapping[str, Any]) -> list[list[int]]:
    if pay.get("scalar_phis") is not None:
        require_list(pay.get("scalar_phis"), "sp")
    raw_ps = (
        pay.get("tensor_phis") if pay.get("tensor_phis") is not None else pay.get("phi_functions")
    )
    ps = require_list(raw_ps, "tensor_phis")
    return [
        [require_int(require_mapping(p, "Phi").get(k), k) for k in ("lhs", "rhs1", "rhs2")]
        for p in ps
    ]


def compute_fold_span(pay: Mapping[str, Any], consts: Mapping[int, Any]) -> int:
    bi = eval_scalar_expr(pay.get("begin"), consts)
    ei = eval_scalar_expr(pay.get("end"), consts)
    ext = eval_scalar_expr(pay["extent"], consts) if pay.get("extent") is not None else None
    b_max = loop_hint_bound(pay.get("loop_hint"))
    if ext is not None:
        raw = min(max(0, ei - bi), ext) if (bi is not None and ei is not None) else ext
        return max(0, raw)
    if bi is not None and ei is not None:
        return max(0, ei - bi)
    return max(1, (b_max or 1) - (bi or 0))


def is_dynamic_fold(pay: Mapping[str, Any], consts: Mapping[int, Any]) -> bool:
    bi = eval_scalar_expr(pay.get("begin"), consts)
    ei = eval_scalar_expr(pay.get("end"), consts)
    if bi is None or ei is None:
        return True
    if (ext := pay.get("extent")) is not None:
        return eval_scalar_expr(ext, consts) is None
    return False


def resolve_dma_role(pay: Mapping[str, Any], default_role: pr.OpRole) -> pr.OpRole:
    eng = pay.get("dma_engine_type")
    if eng is None or eng == "Tdma":
        return default_role
    if eng == "Pdma":
        return pr.OpRole.PCIE
    raise pr.SsaError(f"unknown Dma.dma_engine_type: {eng!r}")


def parse_rule_inputs(tag: str, pay: Mapping[str, Any], in_ks: Any) -> list[int]:
    if tag in ("StoTrf", "StoVrf") and pay.get("inputs") is not None:
        return [
            require_int(v, f"{tag}.inputs")
            for v in require_list(pay.get("inputs"), f"{tag}.inputs", non_empty=True)
        ]
    return [require_int(pay.get(k), k) for k in in_ks]


def parse_rule_output(tag: str, pay: Mapping[str, Any], bind: int) -> list[int | None]:
    if tag == "StoVrf" and pay.get("output") is None and pay.get("result") is not None:
        return [require_int(pay.get("result"), "StoVrf.result"), None]
    if bind:
        return parse_output_binding(pay.get("output"), tag)
    return [require_int(pay.get("result"), "res"), None]


def parse_buffer_source(raw: Any) -> list[int]:
    if isinstance(raw, list):
        return [
            require_int(v, "candidates") for v in require_list(raw, "candidates", non_empty=True)
        ]
    tag, val = single_variant(raw, "BufferSource")
    if tag == "Array":
        return [require_int(v, "Array") for v in require_list(val, "Array", non_empty=True)]
    if tag in ("Slice", "Bytes"):
        return [require_int(val, tag)]
    raise pr.SsaError(f"unknown BufferSource variant: {tag!r}")


def parse_buffer_select_out(pay: Mapping[str, Any]) -> list[Any]:
    if (od := pay.get("output")) is not None:
        d = require_mapping(od, "BufferSelect.output")
        return [require_int(d.get("var"), "var"), d.get("shape"), d.get("element_type")]
    return [require_int(pay.get("result"), "result"), None, None]
