"""Module-level ScheduleIr lowering and CLI naming/type override helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import schedule_ir as si
from .mapping_expr import LogicalTensorSig, logical_tensor_sig, same_logical_tensor
from .module_groups import build_lifted_calls, extract_weight_fields


@dataclass(frozen=True, slots=True)
class EmitOptions:
    fn_name: str | None = None
    model_type: str | None = None
    state_type: str | None = None
    input_type: str | None = None
    result_type: str | None = None
    module_lift: bool = True


DEFAULT_EMIT_OPTIONS = EmitOptions()


def op_context_and_quant(op: ir.Op, cand: CutCandidate) -> si.OpMethod:
    engs = {s.engine for s in cand.steps}
    if op.role == ir.OpRole.PCIE:
        ctx: si.ScheduleContext = "Pdma"
    elif ir.Engine.MAIN in engs:
        ctx = "Main"
    elif ir.Engine.SUB in engs:
        ctx = "Sub"
    elif ir.Engine.COLLECTIVE in engs:
        ctx = "Pdma"
    else:
        ctx = "Tdma" if ir.Engine.DMA in engs else "Main"
    ref = cand.in_cuts[1] if len(cand.in_cuts) >= 2 else (cand.in_cuts[0] if cand.in_cuts else None)
    dt, sh = ref.dtype.lower().strip() if ref else "bf16", op.shape
    quant: si.ScheduleQuant = "Bf16"
    if (sh and sh.fp4) or dt in ("fp4", "f4", "e2m1"):
        quant = "Nvfp4"
    elif (sh and sh.fp8) or dt in ("fp8", "f8", "e4m3", "e5m2"):
        quant = "Fp8"
    return si.OpMethod(ctx, quant)


def apply_emit_options(spec: si.ScheduleIr, opts: EmitOptions) -> si.ScheduleIr:
    upd: dict[str, object] = {}
    if opts.fn_name is not None:
        upd["fn_name"] = si.sanitize_ident(opts.fn_name, "schedule")
    if opts.model_type is not None:
        upd["model_type"] = opts.model_type
    if opts.state_type is not None:
        upd["state_type"] = opts.state_type
    if opts.result_type is not None:
        upd["result_type"] = opts.result_type
    if opts.input_type is not None and spec.params:
        p0 = spec.params[0].model_copy(update={"ty": opts.input_type})
        upd["params"] = [p0, *spec.params[1:]]
    return spec.model_copy(update=upd) if upd else spec


def param_rust_type(tpl: ir.ShapeTemplate, pm: si.ScheduleMapping, ts: ir.TensorSpec | None) -> str:
    dt = ts.dtype.lower() if ts is not None else "bf16"
    sc = "f32" if dt in ("fp32", "f32") else ("i32" if dt in ("i32", "int32") else "bf16")
    m = f"<{pm.name} as Mapping>"
    if tpl.space == ir.Space.HBM:
        return f"&HbmTensor<{sc}, {m}::Chip, {m}::InSlice>"
    return f"&DmTensor<{sc}, {m}::Chip, {m}::Cluster, {m}::Slice, {m}::InSlice>"


def input_shape_template(ts: ir.TensorSpec | None) -> ir.ShapeTemplate:
    if ts is None:
        return ir.ShapeTemplate(ir.Space.HBM)
    return ir.ShapeTemplate(
        ts.space, ts.dtype, tuple(ts.axes.items()), nbytes_override=ts.nbytes or None
    )


def format_schedule_result(program: ir.Program, env_name: Mapping[int, str]) -> str:
    outs = [env_name.get(v, "()") for v in program.outputs]
    return "" if not outs else (outs[0] if len(outs) == 1 else f"({', '.join(outs)})")


def default_type_stem(fn: str) -> str:
    return "".join(part.capitalize() for part in fn.split("_") if part) or "Program"


def fresh_ident(used: set[str], raw: str, fallback: str, *, unused: bool = False) -> str:
    base = si.sanitize_ident(raw, fallback)
    cand = f"_{base}" if unused and not base.startswith("_") else base
    name, idx = cand, 2
    while name in used:
        name, idx = f"{cand}_{idx}", idx + 1
    used.add(name)
    return name


def resolve_state_expr(op: ir.Op, carry_targets: Mapping[int, str]) -> str:
    if op.role in (ir.OpRole.ATTEND, ir.OpRole.WY):
        return "&mut *state"
    acc = next((carry_targets[v] for v in op.outputs if v in carry_targets), None)
    return f"&mut {acc}" if acc is not None else "&mut ()"


def finalize_schedule_ir(
    program: ir.Program,
    params: list[si.ScheduleParam],
    mappings: list[si.ScheduleMapping],
    stmts: list[si.ScheduleStmt],
    env_name: Mapping[int, str],
    opts: EmitOptions,
) -> si.ScheduleIr:
    fn = si.sanitize_ident(program.name, "schedule")
    pascal = default_type_stem(fn)
    base = si.ScheduleIr(
        fn_name=fn,
        model_type=f"{pascal}Model",
        state_type=f"{pascal}State",
        params=params,
        mappings=mappings,
        stmts=stmts,
        result=format_schedule_result(program, env_name),
    )
    return si.prune_unused_mappings(apply_emit_options(base, opts))


def make_convert(
    bind: str, src_m: str, dst_m: str, xfer: si.ScheduleTransfer, arg: str
) -> si.ConvertStmt:
    return si.ConvertStmt(bind=bind, from_map=src_m, to_map=dst_m, transfer=xfer, arg=arg)


class EdgeConvert(NamedTuple):
    dst_map: si.ScheduleMapping
    transfer: si.ScheduleTransfer


def build_edge_convert(
    src_m: si.ScheduleMapping | None,
    src_sig: LogicalTensorSig | None,
    dst_tpl: ir.ShapeTemplate,
    src_ts: ir.TensorSpec | None,
    *,
    tr: int,
    chips: int,
    raw_bridge: str | None,
    pdma: bool,
    mappings: dict[str, si.ScheduleMapping],
) -> EdgeConvert | None:
    if src_m is None or (
        src_sig is not None
        and not same_logical_tensor(src_sig, logical_tensor_sig(dst_tpl, src_ts))
    ):
        return None
    spec = si.mapping_spec(dst_tpl, tr, src_ts, chips=chips)
    dst_m = mappings.setdefault(spec.name, spec)
    xfer = si.resolve_transfer(raw_bridge, src_m, dst_m, pdma=pdma)
    return (
        EdgeConvert(dst_m, xfer) if (src_m.name != dst_m.name or pdma or xfer != "Noop") else None
    )


def lift_module_schedule(
    program: ir.Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    chips: int = 1,
    opts: EmitOptions = DEFAULT_EMIT_OPTIONS,
) -> si.ScheduleIr | None:
    if not opts.module_lift or not program.nodes:
        return None
    wfields = extract_weight_fields(program)
    if not wfields or not (calls := build_lifted_calls(program, wfields)):
        return None
    by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
    mappings: dict[str, si.ScheduleMapping] = {}
    params: list[si.ScheduleParam] = []
    used: set[str] = set()
    env_name: dict[int, str] = {}
    env_map: dict[int, si.ScheduleMapping] = {}
    env_sig: dict[int, LogicalTensorSig] = {}
    is_ref: dict[int, bool] = {}

    def map_spec(
        tpl: ir.ShapeTemplate, tr: int, ts: ir.TensorSpec | None = None
    ) -> si.ScheduleMapping:
        spec = si.mapping_spec(tpl, tr, ts, chips=chips)
        return mappings.setdefault(spec.name, spec)

    def fresh(raw: str, fb: str, *, unused: bool = False) -> str:
        return fresh_ident(used, raw, fb, unused=unused)

    used_vids = {v for c in calls for v in c.in_vids} | set(program.outputs)
    for vid in (v for v in program.inputs if v not in wfields and v in used_vids):
        ts = program.tensors.get(vid)
        tpl = (
            ir.ShapeTemplate(ir.Space.HBM)
            if ts is None
            else ir.ShapeTemplate(
                ts.space, ts.dtype, tuple(ts.axes.items()), nbytes_override=ts.nbytes or None
            )
        )
        pm = map_spec(tpl, infer_rows(ts), ts)
        p_name = fresh(ts.name if ts is not None else f"in_{vid}", f"in_{vid}")
        ty = opts.input_type if opts.input_type is not None else param_rust_type(tpl, pm, ts)
        params.append(si.ScheduleParam(name=p_name, ty=ty))
        env_name[vid], env_map[vid] = p_name, pm
        env_sig[vid], is_ref[vid] = logical_tensor_sig(tpl, ts), ty.lstrip().startswith("&")

    stmts: list[si.ScheduleStmt] = []
    for call in calls:
        op = call.primary
        if (cand := by_op.get(op.name, {}).get(chosen.get(op.name, ""))) is None:
            raise ir.SsaError(f"missing chosen candidate for op {op.name!r}")
        tr = max(1, cand.tile_rows)
        out_tpl = cand.out_cuts[0] if cand.out_cuts else ir.ShapeTemplate(ir.Space.DM)
        out_ts = program.tensors.get(call.out_vid)
        out_m = map_spec(out_tpl, tr, out_ts)
        out_sig = logical_tensor_sig(out_tpl, out_ts)
        ctx, quant = op_context_and_quant(op, cand)
        pdma = op.role == ir.OpRole.PCIE or ctx == "Pdma"
        args: list[str] = []
        for port, vid in enumerate(call.in_vids):
            src_var = env_name.get(vid, f"v_{vid}")
            ref_expr = src_var if is_ref.get(vid, False) else f"&{src_var}"
            in_tpl = cand.in_cuts[port] if port < len(cand.in_cuts) else out_tpl
            conv = build_edge_convert(
                env_map.get(vid),
                env_sig.get(vid),
                in_tpl,
                program.tensors.get(vid),
                tr=tr,
                chips=chips,
                raw_bridge=None,
                pdma=pdma,
                mappings=mappings,
            )
            if conv is not None:
                cvar = fresh(f"{call.path}_in{port}", "conv")
                stmts.append(
                    make_convert(
                        cvar, env_map[vid].name, conv.dst_map.name, conv.transfer, ref_expr
                    )
                )
                args.append(cvar)
            else:
                args.append(ref_expr)
        op_xfer: si.ScheduleTransfer = "Pdma" if pdma else ("Tdma" if ctx == "Tdma" else "Noop")
        bind = fresh(call.path, "op", unused=not (call.out_vids & used_vids))
        stmts.append(
            si.RunStmt(
                bind=bind,
                path=si.sanitize_path(call.path),
                context=ctx,
                transfer=op_xfer,
                quantization=quant,
                state_expr="&mut *state" if call.stateful else "&mut ()",
                args=args,
            )
        )
        for v in call.out_vids:
            env_name[v], env_map[v], env_sig[v], is_ref[v] = bind, out_m, out_sig, False

    fn = si.sanitize_ident(opts.fn_name or program.name, "schedule")
    pascal = "".join(part.capitalize() for part in fn.split("_") if part) or "Program"
    has_state = any(c.stateful for c in calls)
    outs = [env_name.get(v, "()") for v in program.outputs]
    res = "" if not outs else (outs[0] if len(outs) == 1 else f"({', '.join(outs)})")
    return si.prune_unused_mappings(
        si.ScheduleIr(
            fn_name=fn,
            model_type=opts.model_type or f"{pascal}Model",
            state_type=opts.state_type or (f"{pascal}State" if has_state else "()"),
            result_type=opts.result_type,
            params=params,
            mappings=list(mappings.values()),
            stmts=stmts,
            result=res,
        )
    )
