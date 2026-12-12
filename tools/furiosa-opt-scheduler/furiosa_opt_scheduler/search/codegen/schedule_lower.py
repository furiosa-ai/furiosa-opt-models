"""Hierarchical Program-to-ScheduleIr lowering for the furiosa-opt-core CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import control_lower as cl, module_lift as ml, schedule_ir as si
from .mapping_expr import LogicalTensorSig, count_vid_uses, logical_tensor_sig
from .method_emit import (
    PhaseTracker,
    op_context_and_quant as op_context_and_quant,
    op_module_path,
    op_transfer,
)


class SpecLowerer:
    def __init__(
        self,
        program: ir.Program,
        chosen: Mapping[str, str],
        domains: Mapping[str, Sequence[CutCandidate]],
        *,
        op_order: Sequence[str] | None = None,
        edge_bridges: Mapping[str, str] | None = None,
        chips: int | None = None,
        opts: ml.EmitOptions = ml.DEFAULT_EMIT_OPTIONS,
    ) -> None:
        self.program, self.chosen, self.opts = program, chosen, opts
        self.chips = max(1, chips if chips is not None else program.chips_hint)
        self.by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
        self.rank = {nm: i for i, nm in enumerate(op_order or ())}
        self.bridges = edge_bridges or {}
        self.mappings: dict[str, si.ScheduleMapping] = {}
        self.params: list[si.ScheduleParam] = []
        self.used_names: set[str] = set()
        self.used_vids, self.top_outs = si.collect_used_vids(program), set(program.outputs)
        self.carry_accs: set[str] = set()
        self.carry_targets: dict[int, str] = {}
        self.env_sig: dict[int, LogicalTensorSig] = {}
        self.is_ref: set[int] = set()
        self.use_counts, self.scoped, self.phases = count_vid_uses(program), False, PhaseTracker()

    def map_spec(
        self, tpl: ir.ShapeTemplate, tile_rows: int, ts: ir.TensorSpec | None = None
    ) -> si.ScheduleMapping:
        spec = si.mapping_spec(tpl, tile_rows, ts, chips=self.chips)
        return self.mappings.setdefault(spec.name, spec)

    def fresh(self, raw: str, fallback: str, *, unused: bool = False) -> str:
        return ml.fresh_ident(self.used_names, raw, fallback, unused=unused)

    def bind_input(
        self,
        vid: int,
        env_name: dict[int, str],
        env_map: dict[int, si.ScheduleMapping],
        *,
        unused: bool = False,
    ) -> str:
        ts = self.program.tensors.get(vid)
        tpl = ml.input_shape_template(ts)
        pm = self.map_spec(tpl, infer_rows(ts), ts)
        p_nm = self.fresh(ts.name if ts is not None else f"in_{vid}", f"in_{vid}", unused=unused)
        ty = ml.param_rust_type(tpl, pm, ts)
        self.params.append(si.ScheduleParam(name=p_nm, ty=ty))
        if ty.lstrip().startswith("&"):
            self.is_ref.add(vid)
        self.env_sig[vid], env_name[vid], env_map[vid] = logical_tensor_sig(tpl, ts), p_nm, pm
        return p_nm

    def lower_op(
        self, op: ir.Op, env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping]
    ) -> list[si.ScheduleStmt]:
        if (cand := self.by_op.get(op.name, {}).get(self.chosen.get(op.name, ""))) is None:
            raise ir.SsaError(f"missing chosen candidate for op {op.name!r}")
        if cand.loop_mode == "elided" and op.inputs and op.outputs:
            iv, ov = op.inputs[0], op.outputs[0]
            env_name[ov] = env_name.get(iv) or self.bind_input(iv, env_name, env_map)
            if iv in env_map:
                env_map[ov] = env_map[iv]
            if iv in self.env_sig:
                self.env_sig[ov] = self.env_sig[iv]
            return []
        tr = max(1, cand.tile_rows)
        out_tpl = cand.out_cuts[0] if cand.out_cuts else ir.ShapeTemplate(ir.Space.DM)
        out_ts = self.program.tensors.get(op.outputs[0]) if op.outputs else None
        out_m = self.map_spec(out_tpl, tr, out_ts)
        ctx, quant = op_context_and_quant(op, cand)
        pdma = ctx == "Pdma"
        phase = str(op.attrs.get("phase", "")).lower()
        pair = str(op.attrs.get("pair_with") or op.name)
        stmts: list[si.ScheduleStmt] = []
        args, arg_refs = [], []
        for port, vid in enumerate(op.inputs):
            src_var = env_name[vid] if vid in env_name else self.bind_input(vid, env_name, env_map)
            if self.phases.is_handle_var(src_var):
                args.append(src_var)
                arg_refs.append(False)
                continue
            in_tpl = cand.in_cuts[port] if port < len(cand.in_cuts) else out_tpl
            br = self.bridges.get(f"{op.name}:{port}")
            conv = ml.build_edge_convert(
                env_map.get(vid),
                self.env_sig.get(vid),
                in_tpl,
                self.program.tensors.get(vid),
                tr=tr,
                chips=self.chips,
                raw_bridge=br,
                pdma=pdma,
                mappings=self.mappings,
            )
            borrowed = vid not in self.is_ref and self.use_counts.get(vid, 0) > 1
            arg_e = f"&{src_var}" if borrowed else src_var
            if conv is None:
                args.append(arg_e)
                arg_refs.append(borrowed or vid in self.is_ref)
                continue
            conv_key = f"{self.phases.scope_id}:{pair}:{vid}:{conv.dst_map.name}"
            if phase == "finish" and conv_key in self.phases.pair_convs:
                args.append(self.phases.pair_convs[conv_key])
                arg_refs.append(False)
                continue
            cvar = self.fresh(f"{op.name}_in{port}", "conv")
            dm, xf = conv.dst_map.name, conv.transfer
            stmts.append(ml.make_convert(cvar, env_map[vid].name, dm, xf, arg_e))
            if phase == "begin":
                self.phases.pair_convs[conv_key] = cvar
                args.append(f"&{cvar}" if borrowed else cvar)
                arg_refs.append(borrowed)
            else:
                args.append(cvar)
                arg_refs.append(False)
        if len(args) > 1 and any(arg_refs):
            args = [
                a if (is_r or self.phases.is_handle_var(a)) else f"&{a}"
                for a, is_r in zip(args, arg_refs, strict=True)
            ]
        args = ml.append_op_extra_args(op, args)
        op_xfer = op_transfer(op, cand, ctx)
        live = self.used_vids if self.scoped else (self.used_vids | self.top_outs)
        st_expr = ml.resolve_state_expr(op, self.carry_targets)
        stmt, bind = self.phases.emit_op(
            op,
            op_module_path(op),
            ctx,
            op_xfer,
            quant,
            st_expr,
            args,
            self.fresh,
            unused=not any(v in live for v in op.outputs),
        )
        stmts.append(stmt)
        for port, vid in enumerate(op.outputs):
            ot = cand.out_cuts[port] if port < len(cand.out_cuts) else None
            o_ts = self.program.tensors.get(vid)
            pm = out_m if ot is None else self.map_spec(ot, tr, o_ts)
            env_name[vid], env_map[vid] = (bind if len(op.outputs) == 1 else f"{bind}.{port}"), pm
            self.env_sig[vid] = logical_tensor_sig(out_tpl if ot is None else ot, o_ts)
        return stmts

    def lower_scoped(
        self,
        nodes: Sequence[ir.Node],
        env_name: dict[int, str],
        env_map: dict[int, si.ScheduleMapping],
    ) -> list[si.ScheduleStmt]:
        prev, self.scoped = self.scoped, True
        try:
            return self.lower_nodes(nodes, env_name, env_map)
        finally:
            self.scoped = prev

    def lower_fold(
        self, node: ir.Fold, env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping]
    ) -> list[si.ScheduleStmt]:
        return cl.lower_fold_node(self, node, env_name, env_map)

    def lower_branch(
        self, node: ir.Branch, env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping]
    ) -> list[si.ScheduleStmt]:
        return cl.lower_branch_node(self, node, env_name, env_map)

    def lower_nodes(
        self,
        nodes: Sequence[ir.Node],
        env_name: dict[int, str],
        env_map: dict[int, si.ScheduleMapping],
    ) -> list[si.ScheduleStmt]:
        out, run = [], []

        def flush() -> None:
            key = (lambda o: self.rank[o.name]) if all(o.name in self.rank for o in run) else None
            for op in sorted(run, key=key) if key else run:
                out.extend(self.lower_op(op, env_name, env_map))
            run.clear()

        for node in nodes:
            match node:
                case ir.Op():
                    run.append(node)
                case ir.Fold():
                    flush()
                    out.extend(self.lower_fold(node, env_name, env_map))
                case ir.Branch():
                    flush()
                    out.extend(self.lower_branch(node, env_name, env_map))
                case ir.Window():
                    flush()
                    out.extend(cl.lower_window_node(self, node, env_name, env_map))
        flush()
        return out

    def build(self) -> si.ScheduleIr:
        doms = {nm: list(cs.values()) for nm, cs in self.by_op.items()}
        lifted = ml.lift_module_schedule(
            self.program,
            self.chosen,
            doms,
            edge_bridges=self.bridges,
            chips=self.chips,
            opts=self.opts,
        )
        if lifted is not None:
            return lifted
        env_name: dict[int, str] = {}
        env_map: dict[int, si.ScheduleMapping] = {}
        for vid in self.program.inputs:
            self.bind_input(vid, env_name, env_map, unused=vid not in self.used_vids)
        stmts = self.lower_nodes(self.program.nodes, env_name, env_map)
        return ml.finalize_schedule_ir(
            self.program, self.params, list(self.mappings.values()), stmts, env_name, self.opts
        )
