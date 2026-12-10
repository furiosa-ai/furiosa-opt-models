"""Compiler --dump-visa JSON parser, seq-ssa/1 serializer, and unified Program loader."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import program as pr, visa_mapping as vm, visa_scalar as vs
from .ssa import load_ssa_json
from .visa_mapping import ParsedMappingShape as Shape

__all__ = ["dump_ssa_json", "load_program", "load_ssa_json", "load_visa_json"]

R, SC_INS = pr.OpRole, ("updates", "indices", "table")
VE_HINTS = ((R.NORM, "norm"), (R.QUANT, "quant"), (R.ACT, "silu gelu relu swish act"))
VE_HINTS += ((R.ADD, "add residual inject"),)
OP_RULES: dict[str, Sequence[Any]] = {
    "Dma": ("output_shape", "output_element_type", ("input",), 1, R.GATHER, 0, 1),
    "DmaGather": ("values_shape", "element_type", ("table", "indices"), 1, R.GATHER, 0, 1),
    "DmaScatter": ("table_shape", "element_type", SC_INS, 0, R.GATHER, 1, 1),
    "TensorDmaSramRedistribute": ("output_shape", None, ("input",), 1, R.MULTICAST, 0, 1),
    "StoTrf": ("trf_shape", "trf_element_type", ("input",), 0, R.OTHER, 0, 1),
    "StoVrf": ("vrf_shape", "vrf_element_type", ("input",), 1, R.OTHER, 0, 1),
    "LowLevelSlice": ("output_shape", None, ("input",), 0, R.OTHER, 0, 1),
    "Memset": ("shape", "element_type", (), 1, R.OTHER, 1, 1),
    "LowLevelReshape": ("output_shape", "element_type", ("input",), 0, R.OTHER, 0, 0),
    "SpmWrite": ("shape", "element_type", (), 1, R.OTHER, 1, 0),
}


class VisaCtx:
    def __init__(self, fn: str) -> None:
        self.fn, self.seq = fn, 0
        self.ts: dict[int, pr.TensorSpec] = {}
        self.sh: dict[int, Shape] = {}
        self.roots: dict[int, int] = {}
        self.consts: dict[int, Any] = {}
        self.rets: list[int] | None = None

    def reg(self, vid: int, nm: str, sh: Shape, dt: str, c: int | None = None) -> None:
        self.sh[vid], self.ts[vid] = sh, vm.make_tensor_spec(vid, nm, sh, dt, c)

    def copy(self, dst: int, src: int, c: int | None = None, nm: str | None = None) -> None:
        if src in self.sh:
            self.reg(dst, nm or f"v{dst}", self.sh[src], self.ts[src].dtype, c)


def parse_tensor_op(raw: Any, meta: str, rnm: str | None, ctx: VisaCtx) -> pr.Op:
    sv, ri, rm, rl = vs.single_variant, vs.require_int, vs.require_mapping, vs.require_list
    pm, pe, pob = vm.parse_mapping_shape, vm.parse_element_type, vs.parse_output_binding
    tag, pay = (v := sv(raw, "TensorOp"))[0], rm(v[1], v[0])
    out_sh, out_dt, comm, cshape, eff, wt = None, None, None, None, False, None
    if (rule := OP_RULES.get(tag)) is not None:
        sh_k, dt_k, in_ks, bind, role, eff_f, from_a = rule
        src_o = rm(pay.get("args"), f"{tag}.args") if from_a else pay
        if not from_a:
            _ = (
                pm(pay.get("input_shape"))
                if tag == "LowLevelReshape"
                else vs.parse_spm_write_kind(pay.get("kind"))
            )
        elif tag == "DmaGather" and (vl := pay.get("valid_length")) is not None:
            vs.eval_scalar_expr(vl, ctx.consts)
        elif tag == "Dma":
            role = vs.resolve_dma_role(pay, role)
        out_sh, rdt = pm(src_o.get(sh_k)), (src_o.get(dt_k) if dt_k else None)
        out_dt = pe(rdt) if rdt is not None or (dt_k and tag != "LowLevelReshape") else None
        ins, eff = vs.parse_rule_inputs(tag, pay, in_ks), bool(eff_f)
        res, wt = vs.parse_rule_output(tag, pay, bind)
    elif tag == "Tu":
        args = rm(pay.get("args"), "Tu.args")
        _ = (pm(args.get("sram_input_shape")), pe(args.get("sram_input_element_type")))
        out_sh, out_dt = pm(args.get("output_shape")), pe(args.get("output_element_type"))
        ins, (res, wt) = vs.parse_tu_inputs(pay.get("inputs")), pob(pay.get("output"), "Tu")
        ca = args.get("contraction_args")
        ve = next((r for r, ks in VE_HINTS if any(k in meta.lower() for k in ks.split())), R.VE)
        role = R.PROJ if ca is not None else (ve if args.get("ve_args") is not None else R.VE)
        cshape = vm.contraction_shape_from_args(ca) if ca is not None else None
    elif tag in ("TensorDmaDramChipShuffle", "BufferSelect"):
        lk = "source_chips" if (is_s := tag == "TensorDmaDramChipShuffle") else "candidates"
        vals = [ri(v, lk) for v in rl(pay.get(lk), lk, non_empty=True)]
        ins, role = ([ri(pay.get("input"), "in")], R.PCIE) if is_s else (vals, R.OTHER)
        comm = (
            len(vals)
            if is_s
            else (None if vs.eval_scalar_expr(pay.get("index"), ctx.consts) is None else None)
        )
        res = ri(pay.get("result"), "result")
    else:
        raise pr.SsaError(f"unknown TensorOp variant: {tag!r}")
    assert res is not None
    attrs: dict[str, Any] = (
        {"output_binding": "write_view", "write_target": wt} if wt is not None else {}
    )
    if tag in ("Dma", "StoTrf") and (ext := pay.get("extent")) is not None:
        attrs["extent"] = vm.parse_extent_attr(ext, ctx.consts)
    if tag == "Dma" and (sd := pay.get("span_depth")) is not None:
        sdv = vs.eval_scalar_expr(sd, ctx.consts)
        attrs["span_depth"] = sdv if sdv is not None else "dynamic"
    if wt is not None:
        eff, ctx.roots[res] = True, ctx.roots.get(wt, wt)
        ctx.copy(res, ctx.roots[res], comm, rnm)
    if res not in ctx.ts and out_sh is not None:
        dt = out_dt or (ctx.ts[ins[0]].dtype if ins and ins[0] in ctx.ts else "bf16")
        ctx.reg(res, rnm or f"v{res}", out_sh, dt, comm)
    elif res not in ctx.ts:
        if not (ins and ins[0] in ctx.ts):
            raise pr.SsaError(f"cannot resolve output TensorSpec for {tag} result {res}")
        ctx.copy(res, ins[0], comm, rnm)
    nm, ctx.seq = f"{ctx.fn}.{tag.lower()}_{ctx.seq}", ctx.seq + 1
    return pr.Op(nm, tag.lower(), role, tuple(ins), (res,), eff, cshape, pr.FrozenMapping(attrs))


def parse_statements(raw_stmts: Any, ctx: VisaCtx) -> list[pr.Node]:
    nodes: list[pr.Node] = []
    ri, rm, rl = vs.require_int, vs.require_mapping, vs.require_list
    pm, pe = vm.parse_mapping_shape, vm.parse_element_type
    for st in rl(raw_stmts, "body"):
        so = rm(st, "Statement")
        mo = rm(so["metadata"], "Meta") if so.get("metadata") is not None else {}
        desc = str(o.get("description", "")) if isinstance(o := mo.get("operator"), Mapping) else ""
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
            ctx.roots[vid] = ctx.roots.get(src, src)
            sh = vm.apply_tiles(ctx.sh[src], pay.get("tiles"), ctx.consts)
            ctx.reg(vid, rnm or f"v{vid}", sh, ctx.ts[src].dtype)
        elif tag == "ScalarOp":
            sv = ri(pay.get("result"), "result")
            if (val := vs.eval_scalar_value(pay.get("value"), ctx.consts)) is not None:
                ctx.consts[sv] = val
        elif tag == "ScalarFromTensor":
            sv, _ = ri(pay.get("var"), "var"), ri(pay.get("tensor"), "tensor")
            ctx.consts[sv] = ri(pay.get("limit"), "limit")
        elif tag in ("ScalarLoad", "SpmLoad"):
            ks = ("var", "src", "index") if tag == "SpmLoad" else ("var", "src")
            _ = [ri(pay.get(k), k) for k in ks]
            if pay.get("ty") not in vs.SCALAR_TYPES:
                raise pr.SsaError(f"invalid ScalarType: {pay.get('ty')!r}")
        elif tag == "TensorOp":
            nodes.append(parse_tensor_op(pay, f"{desc} {rnm or ''}", rnm, ctx))
        elif tag == "For":
            v_id, span = ri(pay.get("variable"), "variable"), vs.compute_fold_span(pay, ctx.consts)
            if pay.get("variable_type") not in vs.SCALAR_TYPES:
                raise pr.SsaError(f"invalid For.variable_type: {pay.get('variable_type')!r}")
            rows = vs.parse_for_phis(pay)
            _ = [ctx.copy(c, i) for i, c, _, _ in rows if c not in ctx.ts]
            body = parse_statements(pay.get("inner"), ctx)
            _ = [ctx.copy(r, n if n in ctx.ts else i) for i, _, n, r in rows if r not in ctx.ts]
            c0, c1, c2, c3 = (tuple(r[i] for r in rows) for i in range(4))
            nm, ctx.seq = f"{ctx.fn}.for_{ctx.seq}", ctx.seq + 1
            nodes.append(pr.Fold(nm, f"for_{v_id}", span, c0, c1, c2, c3, tuple(body)))
        elif tag == "Branch":
            cv, rows = (
                vs.eval_scalar_value(pay.get("condition"), ctx.consts),
                vs.parse_branch_phis(pay),
            )
            tb, eb = (
                parse_statements(pay.get("then_branch"), ctx),
                parse_statements(pay.get("else_branch"), ctx),
            )
            _ = [ctx.copy(a, b if b in ctx.ts else c) for a, b, c in rows if a not in ctx.ts]
            act = (0 if cv else 1) if isinstance(cv, bool) else None
            a0 = pr.BranchArm("then", tuple(tb), tuple(r[1] for r in rows), act != 1)
            a1 = pr.BranchArm("else", tuple(eb), tuple(r[2] for r in rows), act != 0)
            nm, ctx.seq = f"{ctx.fn}.branch_{ctx.seq}", ctx.seq + 1
            nodes.append(pr.Branch(nm, (a0, a1), tuple(r[0] for r in rows), act))
        elif tag == "PerCluster":
            nodes.extend(parse_statements(pay.get("inner"), ctx))
        elif tag == "Panic":
            if not isinstance(pay.get("message"), str):
                raise pr.SsaError("Panic.message must be a string")
        elif tag == "Return":
            ctx.rets = [ri(v, "ret") for v in rl(pay.get("values"), "values")]
        else:
            raise pr.SsaError(f"unknown StatementKind variant: {tag!r}")
    return nodes


def load_visa_json(data: Mapping[str, Any]) -> pr.Program:
    funcs = data.get("functions")
    if not isinstance(funcs, Mapping) or not funcs:
        raise pr.SsaError("expected non-empty 'functions' object in --dump-visa JSON")
    launches = vs.require_list(data.get("launches"), "launches")
    chips, fn_name = 1, next(iter(funcs))
    if launches:
        f0 = vs.require_list(launches[0], "launches[0]")
        if len(f0) != 2 or not isinstance(f0[0], str) or f0[0] not in funcs:
            raise pr.SsaError(f"invalid or unknown launch entry: {f0!r}")
        fn_name, attr = f0[0], vs.require_mapping(f0[1], "DeviceAttr")
        chips = vs.require_int(attr.get("chip"), "DeviceAttr.chip", min_val=1)
        _ = vs.require_int(attr["pe"], "pe", min_val=1) if attr.get("pe") is not None else 0
    fn, ctx = vs.require_mapping(funcs[fn_name], f"Function[{fn_name}]"), VisaCtx(fn_name)
    for k, cv in vs.require_mapping(fn.get("constants", {}), "constants").items():
        ctx.consts[vs.parse_scalar_key(k)] = vs.parse_const(cv)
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
    fb = nodes[-1].outputs if nodes else tuple(ins[-1:])
    outs, fm = (tuple(ctx.rets) if ctx.rets is not None else fb), pr.FrozenMapping
    return pr.Program(fn_name, tuple(ins), outs, tuple(nodes), fm(ctx.ts), fm(), "visa", chips)


def serialize_node(n: pr.Node) -> dict[str, Any]:
    sn = serialize_node
    if isinstance(n, pr.Op):
        d: dict[str, Any] = dict(kind="op", op=n.op_type, module_path=n.name, role=str(n.role))
        d |= dict(inputs=list(n.inputs), outputs=list(n.outputs))
        ef = {"effectful": True} if n.effectful else {}
        d |= ef | ({"shape": asdict(n.shape)} if n.shape is not None else {})
        return d | ({"attrs": n.attrs.to_dict()} if n.attrs else {})
    if isinstance(n, pr.Fold):
        d = dict(kind="each", name=n.name, axis=n.axis, count=n.count, outputs=list(n.outputs))
        d |= dict(init=list(n.init), carry_in=list(n.carry_in), carry_out=list(n.carry_out))
        return d | {"body": [sn(x) for x in n.body]}
    if isinstance(n, pr.Branch):
        arms = [dict(name=a.name, active=a.active, outputs=list(a.outputs)) for a in n.arms]
        arms = [m | {"body": [sn(x) for x in a.body]} for m, a in zip(arms, n.arms, strict=True)]
        d = dict(kind="branch", name=n.name, outputs=list(n.outputs), active_arm=n.active_arm)
        return d | {"arms": arms}
    d = dict(kind="window", name=n.name, depth=n.depth, outputs=list(n.outputs))
    d |= dict(prologue=[sn(x) for x in n.prologue], body=[sn(x) for x in n.body])
    return d | {"epilogue": [sn(x) for x in n.epilogue]}


def dump_ssa_json(prog: pr.Program) -> dict[str, Any]:
    ts, sp = prog.tensors, {}
    for v, t in ts.items():
        sp[str(v)] = dict(space=str(t.space), dtype=t.dtype, axes=t.axes.to_dict(), bytes=t.nbytes)
    ins = [dict(id=v, name=ts[v].name) for v in prog.inputs if v in ts]
    d = dict(schema="seq-ssa/1", name=prog.name, counts=prog.counts.to_dict(), inputs=ins)
    d |= dict(outputs=list(prog.outputs), tensor_specs=sp)
    return d | {"nodes": [serialize_node(n) for n in prog.nodes]}


def load_program(path_or_data: str | Path | Mapping[str, Any]) -> pr.Program:
    p = path_or_data
    raw: Any = json.loads(Path(p).read_text("utf-8")) if isinstance(p, (str, Path)) else p
    obj = vs.require_mapping(raw, "program JSON")
    if obj.get("schema") == "seq-ssa/1":
        return load_ssa_json(obj)
    if "functions" in obj:
        return load_visa_json(obj)
    raise pr.SsaError(f"unrecognized program schema: {obj.get('schema')!r}")
