"""Shared ScheduleIr emit options, type formatting, and edge conversion helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from ...ir import program as ir
from . import schedule_ir as si
from .mapping_expr import LogicalTensorSig, has_axis_expr, logical_tensor_sig, same_logical_tensor
from .op_bindings import OpBinding as OpBinding, bind_schedule, fold_opaque_dm_converts, merge_args
from .prefetch_shift import shift_fold_prefetches


@dataclass(frozen=True, slots=True)
class EmitOptions:
    fn_name: str | None = None
    model_type: str | None = None
    state_type: str | None = None
    input_type: str | None = None
    result_type: str | None = None
    result_expr: str | None = None
    module_lift: bool = True
    param_types: Mapping[str, str] = field(default_factory=dict)
    extra_params: Sequence[si.ScheduleParam] = ()
    op_bindings: Mapping[str, OpBinding] = field(default_factory=dict)
    loop_vars: Mapping[str, str] = field(default_factory=dict)
    prepend_begins: Mapping[str, Sequence[si.BeginStmt]] = field(default_factory=dict)
    shift_fold_prefetch: bool = False
    opaque_dm_leaves: bool = False


DEFAULT_EMIT_OPTIONS = EmitOptions()


def apply_emit_options(spec: si.ScheduleIr, opts: EmitOptions) -> si.ScheduleIr:
    upd: dict[str, object] = {}
    if opts.fn_name is not None:
        upd["fn_name"] = si.sanitize_ident(opts.fn_name, "schedule")
    for key in ("model_type", "state_type", "result_type"):
        if (val := getattr(opts, key)) is not None:
            upd[key] = val
    params = list(spec.params)
    changed_p = False
    if opts.input_type is not None and params:
        params[0] = params[0].model_copy(update={"ty": opts.input_type})
        changed_p = True
    if opts.param_types:
        for idx, p in enumerate(params):
            if (nty := opts.param_types.get(p.name)) is not None and nty != p.ty:
                params[idx] = p.model_copy(update={"ty": nty})
                changed_p = True
    if opts.extra_params:
        seen_p = {p.name for p in params}
        for ep in opts.extra_params:
            if ep.name not in seen_p:
                seen_p.add(ep.name)
                params.append(ep)
                changed_p = True
    if changed_p:
        upd["params"] = params
    out = spec.model_copy(update=upd) if upd else spec
    if opts.op_bindings or opts.loop_vars or opts.prepend_begins:
        out = bind_schedule(out, opts.op_bindings, opts.loop_vars, opts.prepend_begins)
    if opts.result_expr is not None:
        out = out.model_copy(update={"result": opts.result_expr})
    if opts.shift_fold_prefetch:
        out = shift_fold_prefetches(out)
    return fold_opaque_dm_converts(out) if opts.opaque_dm_leaves else out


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
    if isinstance(explicit := op.attrs.get("state_expr"), str) and explicit.strip():
        return explicit.strip()
    if op.attrs.get("stateful") is True or op.role in (ir.OpRole.ATTEND, ir.OpRole.WY):
        return "&mut *state"
    acc = next((carry_targets[v] for v in op.outputs if v in carry_targets), None)
    return f"&mut {acc}" if acc is not None else "&mut ()"


def append_op_extra_args(op: ir.Op, args: list[str]) -> list[str]:
    raw = op.attrs.get("extra_args")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return merge_args(args, [str(x) for x in raw])
    return args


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


def schedule_ir_from_solution(
    program: ir.Program, schedule_json: str, opts: object | None = None
) -> si.ScheduleIr:
    from .module_groups import extract_weight_fields
    from .schedule_verify import verify_schedule_ir

    if not schedule_json:
        raise ir.SsaError(f"solution for {program.name!r} has empty schedule_json")
    eo = opts if isinstance(opts, EmitOptions) else DEFAULT_EMIT_OPTIONS
    spec = si.prune_unused_mappings(apply_emit_options(si.parse_schedule_json(schedule_json), eo))
    forbid_raw = eo.module_lift and bool(extract_weight_fields(program))
    if errs := verify_schedule_ir(spec, forbid_raw_visa_paths=forbid_raw):
        raise ir.SsaError(
            f"invalid generated ScheduleIr for {program.name!r}: {'; '.join(errs[:4])}"
        )
    return spec


def lower_or_adapt_schedule_ir(
    program: ir.Program,
    chosen: Mapping[str, str] | object,
    domains: object | None,
    *,
    op_order: object | None = None,
    edge_bridges: Mapping[str, str] | None = None,
    chips: int | None = None,
    opts: object | None = None,
) -> si.ScheduleIr:
    from collections.abc import Sequence

    from ..space.cuts import CutCandidate
    from .module_groups import extract_weight_fields
    from .schedule_lower import SpecLowerer
    from .schedule_verify import verify_schedule_ir

    if domains is None and isinstance(sj := getattr(chosen, "schedule_json", None), str):
        return schedule_ir_from_solution(program, sj, opts)
    if not isinstance(chosen, Mapping) or not isinstance(domains, Mapping):
        raise ir.SsaError("build_schedule_ir requires Solution or (chosen, domains)")
    dom_m: Mapping[str, Sequence[CutCandidate]] = domains
    ord_s: Sequence[str] | None = op_order if isinstance(op_order, Sequence) else None
    eo = opts if isinstance(opts, EmitOptions) else DEFAULT_EMIT_OPTIONS
    spec = SpecLowerer(
        program, chosen, dom_m, op_order=ord_s, edge_bridges=edge_bridges, chips=chips, opts=eo
    ).build()
    forbid = eo.module_lift and bool(extract_weight_fields(program))
    if errs := verify_schedule_ir(spec, forbid_raw_visa_paths=forbid):
        raise ir.SsaError(
            f"invalid generated ScheduleIr for {program.name!r}: {'; '.join(errs[:4])}"
        )
    return spec
