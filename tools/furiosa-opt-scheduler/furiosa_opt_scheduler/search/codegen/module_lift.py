"""Module-level ScheduleIr lowering and CLI naming/type override helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import module_blocks as mb, schedule_ir as si
from .mapping_expr import LogicalTensorSig, has_axis_expr, logical_tensor_sig, same_logical_tensor
from .method_emit import (
    PhaseTracker,
    op_context_and_quant as op_context_and_quant,
    op_transfer as op_transfer,
)
from .module_groups import LiftedCall, extract_weight_fields
from .schedule_verify import verify_schedule_ir


@dataclass(frozen=True, slots=True)
class EmitOptions:
    fn_name: str | None = None
    model_type: str | None = None
    state_type: str | None = None
    input_type: str | None = None
    result_type: str | None = None
    module_lift: bool = True


DEFAULT_EMIT_OPTIONS = EmitOptions()


def apply_emit_options(spec: si.ScheduleIr, opts: EmitOptions) -> si.ScheduleIr:
    upd: dict[str, object] = {}
    if opts.fn_name is not None:
        upd["fn_name"] = si.sanitize_ident(opts.fn_name, "schedule")
    for key in ("model_type", "state_type", "result_type"):
        if (val := getattr(opts, key)) is not None:
            upd[key] = val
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
    sp = si.mapping_spec(dst_tpl, tr, src_ts, chips=chips)
    dst_m = mappings.setdefault(sp.name, sp)
    hbm_same = (
        src_m.cluster == "1" == dst_m.cluster
        and src_m.slice == "1" == dst_m.slice
        and src_m.chip == dst_m.chip
        and raw_bridge in (None, "noop")
    )
    if not pdma and (src_m == dst_m or hbm_same):
        return None
    if src_m != dst_m and src_ts and src_ts.axes:
        if not (has_axis_expr(src_m.in_slice) and has_axis_expr(dst_m.in_slice)):
            raise ir.SsaError(f"convert between {src_m.name} and {dst_m.name} lacks axis symbols")
    xfer = si.resolve_transfer(raw_bridge, src_m, dst_m, pdma=pdma)
    return EdgeConvert(dst_m, xfer) if (src_m != dst_m or pdma or xfer != "Noop") else None


def lift_module_schedule(
    program: ir.Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    edge_bridges: Mapping[str, str] | None = None,
    chips: int = 1,
    opts: EmitOptions = DEFAULT_EMIT_OPTIONS,
) -> si.ScheduleIr | None:
    if not opts.module_lift or not program.nodes:
        return None
    wfields = extract_weight_fields(program)
    if not wfields or not (items := mb.lift_program_items(program, wfields)):
        return None
    by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
    bridges = edge_bridges or {}
    mappings: dict[str, si.ScheduleMapping] = {}
    params: list[si.ScheduleParam] = []
    used: set[str] = set()
    env = mb.LiftEnv({}, {}, {}, {})
    phases = PhaseTracker()

    def map_spec(
        tpl: ir.ShapeTemplate, tr: int, ts: ir.TensorSpec | None = None
    ) -> si.ScheduleMapping:
        spec = si.mapping_spec(tpl, tr, ts, chips=chips)
        return mappings.setdefault(spec.name, spec)

    def fresh(raw: str, fb: str, *, unused: bool = False) -> str:
        return fresh_ident(used, raw, fb, unused=unused)

    used_vids: set[int] = set(program.outputs)
    mb.collect_item_vids(items, used_vids)
    for vid in (v for v in program.inputs if v not in wfields and v in used_vids):
        ts = program.tensors.get(vid)
        tpl = input_shape_template(ts)
        pm = map_spec(tpl, infer_rows(ts), ts)
        p_name = fresh(ts.name if ts is not None else f"in_{vid}", f"in_{vid}")
        ty = opts.input_type if opts.input_type is not None else param_rust_type(tpl, pm, ts)
        params.append(si.ScheduleParam(name=p_name, ty=ty))
        env.names[vid], env.maps[vid] = p_name, pm
        env.sigs[vid], env.refs[vid] = logical_tensor_sig(tpl, ts), ty.lstrip().startswith("&")

    def emit_call(call: LiftedCall, cur: mb.LiftEnv) -> list[si.ScheduleStmt]:
        op = call.primary
        if (cand := by_op.get(op.name, {}).get(chosen.get(op.name, ""))) is None:
            raise ir.SsaError(f"missing chosen candidate for op {op.name!r}")
        if cand.loop_mode == "elided" and call.in_vids:
            iv = call.in_vids[0]
            if iv in cur.names:
                for v in call.out_vids:
                    cur.names[v], cur.refs[v] = cur.names[iv], cur.refs.get(iv, False)
                    mb.copy_vid_meta(cur, v, cur, iv)
            return []
        tr = max(1, cand.tile_rows)
        out_tpl = cand.out_cuts[0] if cand.out_cuts else ir.ShapeTemplate(ir.Space.DM)
        out_ts = program.tensors.get(call.out_vid)
        out_m, out_sig = map_spec(out_tpl, tr, out_ts), logical_tensor_sig(out_tpl, out_ts)
        ctx, quant = op_context_and_quant(op, cand)
        pdma = op.role == ir.OpRole.PCIE or ctx == "Pdma"
        out_s: list[si.ScheduleStmt] = []
        args: list[str] = []
        seen_args: set[str] = set()
        for port, vid in enumerate(call.in_vids):
            if vid not in cur.names:
                continue
            src_var = cur.names[vid]
            ref_expr = src_var if cur.refs.get(vid, False) else f"&{src_var}"
            in_tpl = cand.in_cuts[port] if port < len(cand.in_cuts) else out_tpl
            raw_br = bridges.get(
                f"{op.name}:{op.inputs.index(vid) if vid in op.inputs else port}",
                bridges.get(f"{op.name}:{port}"),
            )
            conv = build_edge_convert(
                cur.maps.get(vid),
                cur.sigs.get(vid),
                in_tpl,
                program.tensors.get(vid),
                tr=tr,
                chips=chips,
                raw_bridge=raw_br,
                pdma=pdma,
                mappings=mappings,
            )
            if conv is not None:
                cvar = fresh(f"{call.path}_in{port}", "conv")
                dm, xf = conv.dst_map.name, conv.transfer
                out_s.append(make_convert(cvar, cur.maps[vid].name, dm, xf, ref_expr))
                arg_tok = cvar
            else:
                arg_tok = ref_expr
            if arg_tok not in seen_args:
                seen_args.add(arg_tok)
                args.append(arg_tok)
        op_xfer = op_transfer(op, cand, ctx)
        st_expr = "&mut *state" if call.stateful else "&mut ()"
        stmt, out_name = phases.emit_op(
            op, call.path, ctx, op_xfer, quant, st_expr, args, fresh,
            unused=not (call.out_vids & used_vids),
        )
        out_s.append(stmt)
        for v in call.out_vids:
            cur.names[v], cur.maps[v], cur.sigs[v], cur.refs[v] = out_name, out_m, out_sig, False
        return out_s

    d_map = next(iter(mappings), None) or map_spec(ir.ShapeTemplate(ir.Space.HBM), 1, None).name
    stmts = mb.emit_lifted_items(
        items, env, emit_call, fresh, params, frozenset(used_vids), d_map
    )
    fn = si.sanitize_ident(opts.fn_name or program.name, "schedule")
    pascal, has_state = default_type_stem(fn), mb.any_stateful(items)
    spec = si.prune_unused_mappings(
        si.ScheduleIr(
            fn_name=fn,
            model_type=opts.model_type or f"{pascal}Model",
            state_type=opts.state_type or (f"{pascal}State" if has_state else "()"),
            result_type=opts.result_type,
            params=params,
            mappings=list(mappings.values()),
            stmts=stmts,
            result=format_schedule_result(program, env.names),
        )
    )
    if errs := verify_schedule_ir(spec, forbid_raw_visa_paths=True):
        raise ir.SsaError(f"invalid lifted ScheduleIr for {program.name!r}: {'; '.join(errs[:4])}")
    return spec
