"""vISA TensorOp parser and SSA context for --dump-visa Program lowering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from . import program as pr, visa_mapping as vm, visa_scalar as vs
from .visa_mapping import ParsedMappingShape as Shape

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
        self.aliases: dict[int, int] = {}
        self.consts: dict[int, Any] = {}
        self.rets: list[int] | None = None

    def resolve(self, vid: int) -> int:
        return self.aliases.get(vid, vid)

    def reg(self, vid: int, nm: str, sh: Shape, dt: str, c: int | None = None) -> None:
        self.sh[vid], self.ts[vid] = sh, vm.make_tensor_spec(vid, nm, sh, dt, c)

    def copy(self, dst: int, src: int, c: int | None = None, nm: str | None = None) -> None:
        if src in self.sh:
            self.reg(dst, nm or f"v{dst}", self.sh[src], self.ts[src].dtype, c)


def parse_tensor_op(raw: Any, meta: str, rnm: str | None, ctx: VisaCtx, src_loc: str = "") -> pr.Op:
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
    elif tag == "TensorDmaDramChipShuffle":
        vals = [ri(v, "sc") for v in rl(pay.get("source_chips"), "source_chips", non_empty=True)]
        ins, role, comm = [ri(pay.get("input"), "in")], R.PCIE, len(vals)
        res = ri(pay.get("result"), "result")
    elif tag == "BufferSelect":
        ins, role = vs.parse_buffer_source(pay.get("candidates")), R.OTHER
        vs.eval_scalar_expr(pay.get("index"), ctx.consts)
        res, rsh, rdt = vs.parse_buffer_select_out(pay)
        out_sh, out_dt = (pm(rsh), pe(rdt)) if rsh is not None else (None, None)
    elif tag == "BufferWrite":
        tbl, res = ri(pay.get("table"), "table"), ri(pay.get("result"), "result")
        ins, role, eff = [tbl, ri(pay.get("update"), "update")], R.OTHER, True
        ctx.roots[res] = ctx.roots.get(tbl, tbl)
        ctx.copy(res, ctx.roots[res], comm, rnm)
    else:
        raise pr.SsaError(f"unknown TensorOp variant: {tag!r}")
    assert res is not None
    attrs: dict[str, Any] = (
        {"output_binding": "write_view", "write_target": wt} if wt is not None else {}
    )
    if src_loc:
        attrs["source"] = src_loc
    if tag == "Dma" and role == R.GATHER:
        attrs["contiguous_dma"] = True
    if tag in ("Dma", "DmaGather") and out_sh is not None:
        d_dt = out_dt or (ctx.ts[ins[0]].dtype if ins and ins[0] in ctx.ts else "bf16")
        attrs["transfer_nbytes"] = vm.make_tensor_spec(res, "", out_sh, d_dt, comm).nbytes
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
    r_ins = tuple(ctx.resolve(v) for v in ins)
    nm, ctx.seq = f"{ctx.fn}.{tag.lower()}_{ctx.seq}", ctx.seq + 1
    return pr.Op(nm, tag.lower(), role, r_ins, (res,), eff, cshape, pr.FrozenMapping(attrs))
