"""Module-level ScheduleIr lowering and CLI naming/type override helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import module_blocks as mb, module_emit as me, schedule_ir as si
from .emit_types import (
    DEFAULT_EMIT_OPTIONS as DEFAULT_EMIT_OPTIONS,
    EdgeConvert as EdgeConvert,
    EmitOptions as EmitOptions,
    OpBinding as OpBinding,
    append_op_extra_args as append_op_extra_args,
    apply_emit_options as apply_emit_options,
    build_edge_convert as build_edge_convert,
    default_type_stem as default_type_stem,
    finalize_schedule_ir as finalize_schedule_ir,
    format_schedule_result as format_schedule_result,
    fresh_ident as fresh_ident,
    input_shape_template as input_shape_template,
    make_convert as make_convert,
    param_rust_type as param_rust_type,
    resolve_state_expr as resolve_state_expr,
)
from .mapping_expr import logical_tensor_sig
from .method_emit import (
    PhaseTracker,
    op_context_and_quant as op_context_and_quant,
    op_transfer as op_transfer,
)
from .module_groups import LiftedCall, extract_weight_fields
from .schedule_verify import verify_schedule_ir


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
        pdma = ctx == "Pdma"
        phase = str(op.attrs.get("phase", "")).lower()
        pair = str(op.attrs.get("pair_with") or call.path)
        out_s: list[si.ScheduleStmt] = []
        args: list[str] = []
        seen_args: set[str] = set()
        for port, vid in enumerate(call.in_vids):
            if vid not in cur.names:
                continue
            src_var = cur.names[vid]
            if phases.is_handle_var(src_var):
                if src_var not in seen_args:
                    seen_args.add(src_var)
                    args.append(src_var)
                continue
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
                conv_key = f"{phases.scope_id}:{pair}:{vid}:{conv.dst_map.name}"
                if phase == "finish" and conv_key in phases.pair_convs:
                    arg_tok = phases.pair_convs[conv_key]
                else:
                    cvar = fresh(f"{call.path}_in{port}", "conv")
                    dm, xf = conv.dst_map.name, conv.transfer
                    out_s.append(make_convert(cvar, cur.maps[vid].name, dm, xf, ref_expr))
                    if phase == "begin":
                        phases.pair_convs[conv_key] = cvar
                        arg_tok = f"&{cvar}"
                    else:
                        arg_tok = cvar
            else:
                arg_tok = ref_expr
            if arg_tok not in seen_args:
                seen_args.add(arg_tok)
                args.append(arg_tok)
        args = append_op_extra_args(op, args)
        op_xfer = op_transfer(op, cand, ctx)
        st_expr = (
            resolve_state_expr(op, {})
            if ("state_expr" in op.attrs or "stateful" in op.attrs)
            else ("&mut *state" if call.stateful else "&mut ()")
        )
        stmt, out_name = phases.emit_op(
            op,
            call.path,
            ctx,
            op_xfer,
            quant,
            st_expr,
            args,
            fresh,
            unused=not (call.out_vids & used_vids),
        )
        out_s.append(stmt)
        for v in call.out_vids:
            cur.names[v], cur.maps[v], cur.sigs[v], cur.refs[v] = out_name, out_m, out_sig, False
        return out_s

    d_map = next(iter(mappings), None) or map_spec(ir.ShapeTemplate(ir.Space.HBM), 1, None).name
    stmts = me.emit_lifted_items(
        items, env, emit_call, fresh, params, frozenset(used_vids), d_map, phases.handle_vars
    )
    if missing := [v for v in program.outputs if v not in env.names]:
        raise ir.SsaError(
            f"lifted ScheduleIr for {program.name!r} missing output vid(s): {missing[:4]}"
        )
    fn = si.sanitize_ident(opts.fn_name or program.name, "schedule")
    pascal, has_state = default_type_stem(fn), mb.any_stateful(items)
    base = si.ScheduleIr(
        fn_name=fn,
        model_type=opts.model_type or f"{pascal}Model",
        state_type=opts.state_type or (f"{pascal}State" if has_state else "()"),
        result_type=opts.result_type,
        params=params,
        mappings=list(mappings.values()),
        stmts=stmts,
        result=format_schedule_result(program, env.names),
    )
    spec = si.prune_unused_mappings(apply_emit_options(base, opts))
    if errs := verify_schedule_ir(spec, forbid_raw_visa_paths=True):
        raise ir.SsaError(f"invalid lifted ScheduleIr for {program.name!r}: {'; '.join(errs[:4])}")
    return spec
