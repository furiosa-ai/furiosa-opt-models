"""Compiler --dump-visa JSON parser, seq-ssa/1 serializer, and unified Program loader."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..machine.spec import format_pydantic_error
from . import program as pr, visa_mapping as vm, visa_scalar as vs
from .schemas import VisaDocIn, dump_ssa_json as dump_ssa_json
from .ssa import load_ssa_json
from .visa_ops import VisaCtx, parse_tensor_op

__all__ = ["dump_ssa_json", "load_program", "load_ssa_json", "load_visa_json"]


def parse_statements(raw_stmts: Any, ctx: VisaCtx) -> list[pr.Node]:
    nodes: list[pr.Node] = []
    ri, rm, rl = vs.require_int, vs.require_mapping, vs.require_list
    pm, pe = vm.parse_mapping_shape, vm.parse_element_type
    for st in rl(raw_stmts, "body"):
        so = rm(st, "Statement")
        mo = rm(so["metadata"], "Meta") if so.get("metadata") is not None else {}
        op_m = o if isinstance(o := mo.get("operator"), Mapping) else {}
        desc, sloc = str(op_m.get("description", "")), str(op_m.get("source", ""))
        r = mo.get("result")
        rnm = r["name"] if isinstance(r, Mapping) and isinstance(r.get("name"), str) else None
        tag, pay = (v := vs.single_variant(so.get("kind"), "Stmt"))[0], rm(v[1], v[0])
        if tag == "Decl":
            vid = ri(pay.get("var"), "var")
            ctx.reg(vid, rnm or f"v{vid}", pm(pay.get("shape")), pe(pay.get("element_type")))
        elif tag in ("Alias", "AliasMut"):
            vid = (
                vs.unwrap_tensor_var(pay.get("var"), "var")
                if tag == "AliasMut"
                else ri(pay.get("var"), "var")
            )
            src = ri(pay.get("src"), "src")
            if src not in ctx.sh:
                raise pr.SsaError(f"{tag} references unknown source tensor {src}")
            ctx.roots[vid], ctx.aliases[vid] = ctx.roots.get(src, src), ctx.resolve(src)
            sh = vm.apply_tiles(ctx.sh[src], pay.get("tiles"), ctx.bounds)
            ctx.reg(vid, rnm or f"v{vid}", sh, ctx.ts[src].dtype)
        elif tag == "ScalarOp":
            sv = ri(pay.get("result"), "result")
            if (val := vs.eval_scalar_value(pay.get("value"), ctx.consts)) is not None:
                ctx.consts[sv] = val
            if (bval := vs.eval_scalar_value(pay.get("value"), ctx.bounds)) is not None:
                ctx.bounds[sv] = bval
        elif tag == "ScalarFromTensor":
            sv, _ = ri(pay.get("var"), "var"), ri(pay.get("tensor"), "tensor")
            ctx.bounds[sv] = ri(pay.get("limit"), "limit")
        elif tag in ("ScalarLoad", "SpmLoad"):
            ks = ("var", "src", "index") if tag == "SpmLoad" else ("var", "src")
            _ = [ri(pay.get(k), k) for k in ks]
            if pay.get("ty") not in vs.SCALAR_TYPES:
                raise pr.SsaError(f"invalid ScalarType: {pay.get('ty')!r}")
        elif tag == "TensorOp":
            nodes.append(parse_tensor_op(pay, f"{desc} {rnm or ''}", rnm, ctx, sloc))
        elif tag == "For":
            v_id, span = ri(pay.get("variable"), "variable"), vs.compute_fold_span(pay, ctx.bounds)
            if pay.get("variable_type") not in vs.SCALAR_TYPES:
                raise pr.SsaError(f"invalid For.variable_type: {pay.get('variable_type')!r}")
            rows = vs.parse_for_phis(pay)
            _ = [ctx.copy(c, ctx.resolve(i)) for i, c, _, _ in rows if c not in ctx.ts]
            body = parse_statements(pay.get("inner"), ctx)
            _ = [
                ctx.copy(r, n if n in ctx.ts else ctx.resolve(i))
                for i, _, n, r in rows
                if r not in ctx.ts
            ]
            c0, c1 = tuple(ctx.resolve(r[0]) for r in rows), tuple(r[1] for r in rows)
            c2, c3 = tuple(ctx.resolve(r[2]) for r in rows), tuple(r[3] for r in rows)
            on_chip = any(
                ctx.ts[v].space != pr.Space.HBM for v in (*c0, *c1, *c2, *c3) if v in ctx.ts
            )
            back_pages = 256 if on_chip else 0
            dyn = vs.is_dynamic_fold(pay, ctx.consts)
            nm, ctx.seq = f"{ctx.fn}.for_{ctx.seq}", ctx.seq + 1
            nodes.append(
                pr.Fold(nm, f"for_{v_id}", span, c0, c1, c2, c3, tuple(body), back_pages, dyn)
            )
        elif tag == "Branch":
            cv = vs.eval_scalar_value(pay.get("condition"), ctx.consts)
            rows = vs.parse_branch_phis(pay)
            tb = parse_statements(pay.get("then_branch"), ctx)
            eb = parse_statements(pay.get("else_branch"), ctx)
            _ = [ctx.copy(a, b if b in ctx.ts else c) for a, b, c in rows if a not in ctx.ts]
            act = (0 if cv else 1) if isinstance(cv, bool) else None
            a0 = pr.BranchArm("then", tuple(tb), tuple(ctx.resolve(r[1]) for r in rows), act != 1)
            a1 = pr.BranchArm("else", tuple(eb), tuple(ctx.resolve(r[2]) for r in rows), act != 0)
            nm, ctx.seq = f"{ctx.fn}.branch_{ctx.seq}", ctx.seq + 1
            nodes.append(pr.Branch(nm, (a0, a1), tuple(r[0] for r in rows), act))
        elif tag == "PerCluster":
            nodes.extend(parse_statements(pay.get("inner"), ctx))
        elif tag == "Panic":
            if not isinstance(pay.get("message"), str):
                raise pr.SsaError("Panic.message must be a string")
        elif tag == "Return":
            ctx.rets = [ctx.resolve(ri(v, "ret")) for v in rl(pay.get("values"), "values")]
        else:
            raise pr.SsaError(f"unknown StatementKind variant: {tag!r}")
    return nodes


def load_visa_json(data: Mapping[str, Any]) -> pr.Program:
    try:
        doc = VisaDocIn.model_validate(data)
    except ValidationError as exc:
        raise pr.SsaError(f"invalid --dump-visa JSON: {format_pydantic_error(exc)}") from exc
    chips, fn_name = 1, next(iter(doc.functions))
    if doc.launches:
        fn_name, dev = doc.launches[0]
        if fn_name not in doc.functions:
            raise pr.SsaError(f"unknown launch function: {fn_name!r}")
        chips = dev.chip
    fn, ctx = doc.functions[fn_name], VisaCtx(fn_name)
    for k, cv in vs.require_mapping(fn.get("constants", {}), "constants").items():
        sk, val = vs.parse_scalar_key(k), vs.parse_const(cv)
        ctx.consts[sk] = ctx.bounds[sk] = val
    ins, pm, pe = [], vm.parse_mapping_shape, vm.parse_element_type
    for p in vs.require_list(fn.get("params"), "params"):
        pt, pp = vs.single_variant(p, "Param")
        if pt in ("Tensor", "TensorMut"):
            tp = vs.require_mapping(pp, pt)
            d = vs.require_mapping(tp.get("decl", tp), "TensorDecl")
            vid = vs.require_int(d.get("var"), "var")
            mo = vs.require_mapping(m, "M") if (m := tp.get("metadata")) is not None else {}
            nm = mo["name"] if isinstance(mo.get("name"), str) and mo["name"] else f"p{vid}"
            ctx.reg(vid, nm, pm(d.get("shape")), pe(d.get("element_type")))
            ins.append(vid)
        elif pt == "Scalar":
            vs.require_int(pp, "Param::Scalar")
        elif pt != "Struct" or not isinstance(pp, str):
            raise pr.SsaError(f"invalid Param: {p!r}")
    nodes = parse_statements(fn.get("body"), ctx)
    outs = (
        tuple(ctx.rets)
        if ctx.rets is not None
        else (nodes[-1].outputs if nodes else tuple(ins[-1:]))
    )
    return pr.Program(
        fn_name,
        tuple(ins),
        outs,
        tuple(nodes),
        pr.FrozenMapping(ctx.ts),
        pr.FrozenMapping(),
        "visa",
        chips,
    )


def load_program(path_or_data: str | Path | Mapping[str, Any]) -> pr.Program:
    p = path_or_data
    raw: Any = json.loads(Path(p).read_text("utf-8")) if isinstance(p, (str, Path)) else p
    obj = vs.require_mapping(raw, "program JSON")
    if obj.get("schema") == "seq-ssa/1":
        return load_ssa_json(obj)
    if "functions" in obj:
        return load_visa_json(obj)
    raise pr.SsaError(f"unrecognized program schema: {obj.get('schema')!r}")
