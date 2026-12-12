"""vISA TensorOp parser and SSA context for --dump-visa Program lowering."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

from . import program as pr, visa_mapping as vm, visa_scalar as vs
from .visa_mapping import ParsedMappingShape as Shape

DM_MAX_CLUSTERS: Final[int] = 2
DM_MAX_SLICES_PER_CLUSTER: Final[int] = 256
DM_MAX_SLICE_BYTES: Final[int] = 512 * 1024
DM_MAX_CHIP_BYTES: Final[int] = DM_MAX_CLUSTERS * DM_MAX_SLICES_PER_CLUSTER * DM_MAX_SLICE_BYTES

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


def class_live_size(sh: Shape, cls: str) -> int:
    if (m := sh.mappings.get(cls)) is None:
        return 1
    ext = vm.effective_sym_extents(m)
    raw = sh.class_sizes.get(cls, 1)
    return max(1, min(raw, math.prod(ext.values()))) if ext else max(1, raw)


def clamped_dm_nbytes(sh: Shape, dt: str) -> int:
    cl = min(DM_MAX_CLUSTERS, class_live_size(sh, "Cluster"))
    pa = min(DM_MAX_SLICES_PER_CLUSTER, class_live_size(sh, "Partitioning"))
    in_b = max(
        1, min(DM_MAX_SLICE_BYTES, math.ceil(class_live_size(sh, "InSlice") * pr.dtype_bytes(dt)))
    )
    return min(DM_MAX_CHIP_BYTES, cl * pa * in_b)


def parse_extent_attr(raw: Any, consts: Mapping[int, Any] | None = None) -> int | str:
    """Unwrap RowExtent::Scalar / Cluster / PerCluster and Dma {axis, count} extents."""
    if isinstance(raw, Mapping) and "count" in raw and "axis" in raw:
        vm.parse_mapping(raw.get("axis"))
        raw = raw.get("count")
    if isinstance(raw, Mapping) and len(raw) == 1:
        tag, val = next(iter(raw.items()))
        if tag == "Scalar":
            ev = vs.eval_scalar_expr(val, consts)
            return ev if ev is not None else "dynamic"
        if tag in ("Cluster", "PerCluster"):
            if isinstance(val, list):
                items = [vs.eval_scalar_expr(x, consts) for x in val]
                nums = [x for x in items if type(x) is int]
                return max(nums) if nums and len(nums) == len(items) else "per_cluster"
            if isinstance(val, Mapping):
                if "counts" in val and isinstance(val["counts"], list):
                    items = [vs.eval_scalar_expr(x, consts) for x in val["counts"]]
                    nums = [x for x in items if type(x) is int]
                    return max(nums) if nums and len(nums) == len(items) else "per_cluster"
                if "count" in val:
                    ev = vs.eval_scalar_expr(val["count"], consts)
                    return ev if ev is not None else "per_cluster"
                if "var" in val:
                    vs.require_int(val["var"], f"Extent::{tag}.var")
                    return "per_cluster"
                ev = vs.eval_scalar_expr(val, consts)
                return ev if ev is not None else "per_cluster"
            vs.require_int(val, f"Extent::{tag}")
            return "per_cluster"
    ev = vs.eval_scalar_expr(raw, consts)
    return ev if ev is not None else "dynamic"


class VisaCtx:
    def __init__(self, fn: str) -> None:
        self.fn, self.seq = fn, 0
        self.ts: dict[int, pr.TensorSpec] = {}
        self.sh: dict[int, Shape] = {}
        self.roots: dict[int, int] = {}
        self.aliases: dict[int, int] = {}
        self.consts: dict[int, Any] = {}
        self.bounds: dict[int, Any] = {}
        self.rets: list[int] | None = None

    def resolve(self, vid: int) -> int:
        return self.aliases.get(vid, vid)

    def reg(self, vid: int, nm: str, sh: Shape, dt: str, c: int | None = None) -> None:
        spec = vm.make_tensor_spec(vid, nm, sh, dt, c)
        if sh.space == pr.Space.DM and spec.nbytes > DM_MAX_CHIP_BYTES:
            spec = replace(spec, nbytes=clamped_dm_nbytes(sh, dt))
        self.sh[vid], self.ts[vid] = sh, spec

    def copy(self, dst: int, src: int, c: int | None = None, nm: str | None = None) -> None:
        if src in self.sh:
            self.reg(dst, nm or f"v{dst}", self.sh[src], self.ts[src].dtype, c)

    def transfer_nbytes(
        self,
        tag: str,
        pay: Mapping[str, Any],
        out_sh: Shape,
        dt: str,
        ins: Sequence[int],
        wt: int | None,
        attrs: dict[str, Any],
    ) -> int:
        src_o = vs.require_mapping(pay.get("args"), f"{tag}.args")
        nb = vm.make_tensor_spec(0, "", out_sh, dt).nbytes
        in_sh: Shape | None = None
        if tag == "Dma":
            if src_o.get("input_shape") is not None:
                in_sh = vm.parse_mapping_shape(src_o.get("input_shape"))
                if out_sh.space == pr.Space.HBM and in_sh.space == pr.Space.DM:
                    in_nb = vm.make_tensor_spec(0, "", in_sh, dt).nbytes
                    if 0 < in_nb < nb:
                        nb = in_nb
            if isinstance(ext := pay.get("extent"), Mapping) and "axis" in ext and "count" in ext:
                ax_sz = vm.mapping_size(vm.parse_mapping(ext.get("axis")))
                ev = parse_extent_attr(ext.get("count"), self.bounds)
                if type(ev) is int and 0 < ev < ax_sz:
                    nb = max(1, math.ceil(nb * ev / ax_sz))
        elif tag == "DmaScatter":
            if src_o.get("updates_shape") is not None:
                in_sh = vm.parse_mapping_shape(src_o.get("updates_shape"))
                nb = vm.make_tensor_spec(0, "", in_sh, dt).nbytes
            elif ins and (rv := self.resolve(ins[0])) in self.ts:
                nb = self.ts[rv].nbytes
            if (vl := pay.get("valid_length")) is not None:
                vl_v = vs.eval_scalar_expr(vl, self.bounds)
                if type(vl_v) is int and vl_v > 0:
                    attrs["valid_length"] = vl_v
                    if src_o.get("indices_shape") is not None:
                        ish = vm.parse_mapping_shape(src_o.get("indices_shape"))
                        iax = vm.non_chip_axes(ish)
                        iel = math.prod(iax.values()) if iax else ish.class_sizes.get("InSlice", 0)
                        if 0 < vl_v < iel:
                            nb = max(1, math.ceil(nb * vl_v / iel))
        elif tag == "DmaGather" and (vl := pay.get("valid_length")) is not None:
            vl_v = vs.eval_scalar_expr(vl, self.bounds)
            if type(vl_v) is int and vl_v > 0:
                attrs["valid_length"] = vl_v
                if src_o.get("indices_shape") is not None:
                    ish = vm.parse_mapping_shape(src_o.get("indices_shape"))
                    iax = vm.non_chip_axes(ish)
                    iel = math.prod(iax.values()) if iax else ish.class_sizes.get("InSlice", 0)
                    if 0 < vl_v < iel:
                        nb = max(1, math.ceil(nb * vl_v / iel))
        dm_sh = (
            out_sh
            if out_sh.space == pr.Space.DM
            else (in_sh if in_sh is not None and in_sh.space == pr.Space.DM else None)
        )
        if dm_sh is not None and nb > DM_MAX_CHIP_BYTES:
            attrs["symbolic_envelope_overflow"] = True
            cands = [clamped_dm_nbytes(dm_sh, dt)]
            if ins and ins[0] in self.ts and 0 < self.ts[ins[0]].nbytes <= DM_MAX_CHIP_BYTES:
                cands.append(self.ts[ins[0]].nbytes)
            if wt is not None and wt in self.ts and 0 < self.ts[wt].nbytes <= DM_MAX_CHIP_BYTES:
                cands.append(self.ts[wt].nbytes)
            nb = min(cands)
        elif wt is not None and wt in self.ts and 0 < self.ts[wt].nbytes < nb:
            nb = self.ts[wt].nbytes
        if (
            tag == "Dma"
            and ins
            and ins[0] in self.aliases
            and ins[0] in self.ts
            and 0 < self.ts[ins[0]].nbytes < nb
        ):
            nb = self.ts[ins[0]].nbytes
        return nb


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
    if tag in ("Dma", "DmaGather", "DmaScatter") and out_sh is not None:
        d_dt = out_dt or (ctx.ts[ins[0]].dtype if ins and ins[0] in ctx.ts else "bf16")
        attrs["transfer_nbytes"] = ctx.transfer_nbytes(tag, pay, out_sh, d_dt, ins, wt, attrs)
    if tag in ("Dma", "StoTrf") and (ext := pay.get("extent")) is not None:
        attrs["extent"] = parse_extent_attr(ext, ctx.consts)
    if (
        tag == "Tu"
        and isinstance(tu_in := pay.get("inputs"), Mapping)
        and (tu_ext := tu_in.get("extent")) is not None
    ):
        attrs["extent"] = parse_extent_attr(tu_ext, ctx.consts)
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
