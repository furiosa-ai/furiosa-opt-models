"""Hierarchical Program-to-ScheduleIr lowering for the furiosa-opt-core CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import module_lift as ml, schedule_ir as si
from .mapping_expr import LogicalTensorSig, count_vid_uses, logical_tensor_sig
from .method_emit import PhaseTracker, op_context_and_quant as op_context_and_quant, op_transfer
from .schedule_verify import resolve_fold_bound


class SpecLowerer:
    def __init__(
        self, program: ir.Program, chosen: Mapping[str, str],
        domains: Mapping[str, Sequence[CutCandidate]], *,
        op_order: Sequence[str] | None = None, edge_bridges: Mapping[str, str] | None = None,
        chips: int | None = None, opts: ml.EmitOptions = ml.DEFAULT_EMIT_OPTIONS,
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
        self, vid: int, env_name: dict[int, str],
        env_map: dict[int, si.ScheduleMapping], *, unused: bool = False,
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
        pdma = op.role == ir.OpRole.PCIE or ctx == "Pdma"
        stmts: list[si.ScheduleStmt] = []
        args, arg_refs = [], []
        for port, vid in enumerate(op.inputs):
            src_var = env_name[vid] if vid in env_name else self.bind_input(vid, env_name, env_map)
            in_tpl = cand.in_cuts[port] if port < len(cand.in_cuts) else out_tpl
            br = self.bridges.get(f"{op.name}:{port}")
            conv = ml.build_edge_convert(
                env_map.get(vid), self.env_sig.get(vid), in_tpl, self.program.tensors.get(vid),
                tr=tr, chips=self.chips, raw_bridge=br, pdma=pdma, mappings=self.mappings,
            )
            borrowed = vid not in self.is_ref and self.use_counts.get(vid, 0) > 1
            arg_e = f"&{src_var}" if borrowed else src_var
            if conv is None:
                args.append(arg_e)
                arg_refs.append(borrowed or vid in self.is_ref)
                continue
            cvar = self.fresh(f"{op.name}_in{port}", "conv")
            dm, xf = conv.dst_map.name, conv.transfer
            stmts.append(ml.make_convert(cvar, env_map[vid].name, dm, xf, arg_e))
            args.append(cvar)
            arg_refs.append(False)
        if len(args) > 1 and any(arg_refs):
            args = [a if is_r else f"&{a}" for a, is_r in zip(args, arg_refs, strict=True)]
        op_xfer = op_transfer(op, cand, ctx)
        live = self.used_vids if self.scoped else (self.used_vids | self.top_outs)
        st_expr = ml.resolve_state_expr(op, self.carry_targets)
        stmt, bind = self.phases.emit_op(
            op, op.name, ctx, op_xfer, quant, st_expr, args, self.fresh,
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
        self, nodes: Sequence[ir.Node],
        env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping],
    ) -> list[si.ScheduleStmt]:
        prev, self.scoped = self.scoped, True
        try:
            return self.lower_nodes(nodes, env_name, env_map)
        finally:
            self.scoped = prev

    def lower_fold(
        self, node: ir.Fold, env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping]
    ) -> list[si.ScheduleStmt]:
        in_n, in_m, pre = dict(env_name), dict(env_map), []
        prev_targets = dict(self.carry_targets)
        acc_by_out: dict[int, str] = {}
        for iv, cv, cov, ov in zip(
            node.init, node.carry_in, node.carry_out, node.outputs, strict=True
        ):
            if (im := env_map.get(iv)) is None:
                ts = self.program.tensors.get(iv) or self.program.tensors.get(cv)
                im = self.map_spec(
                    ir.ShapeTemplate(ts.space if ts else ir.Space.DM), infer_rows(ts), ts
                )
            if iv in env_name and env_name[iv] in self.carry_accs:
                acc = env_name[iv]
            else:
                acc = self.fresh(f"{node.name}_acc", "acc")
                src_a = env_name[iv] if iv in env_name else "()"
                pre.append(ml.make_convert(f"mut {acc}", im.name, im.name, "Noop", src_a))
                self.carry_accs.add(acc)
            in_n[cv], in_m[cv], acc_by_out[ov], self.carry_targets[cov] = acc, im, acc, acc
            if iv in self.env_sig:
                self.env_sig[cv] = self.env_sig[iv]
        try:
            body = self.lower_scoped(node.body, in_n, in_m)
        finally:
            self.carry_targets = prev_targets
        for iv, cov, ov in zip(node.init, node.carry_out, node.outputs, strict=True):
            cm, im, acc = in_m.get(cov), env_map.get(iv), acc_by_out[ov]
            if cm is not None and im is not None and cm.name != im.name:
                b_nm = self.fresh(f"{node.name}_carry", "carry", unused=True)
                xfer = si.resolve_transfer(None, cm, im)
                body.append(ml.make_convert(b_nm, cm.name, im.name, xfer, in_n.get(cov, acc)))
                env_map[ov] = im
            elif (fm := cm or im) is not None:
                env_map[ov] = fm
            if (sg := self.env_sig.get(cov) or self.env_sig.get(iv)) is not None:
                self.env_sig[ov] = sg
            env_name[ov] = acc
        bound = resolve_fold_bound(node, self.fresh, self.params)
        var = self.fresh(node.name, "layer", unused=True)
        return [*pre, si.ForStmt(var=var, bound=bound, body=body)]

    def lower_branch(
        self, node: ir.Branch, env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping]
    ) -> list[si.ScheduleStmt]:
        act_arms = [a for a in node.arms if a.active]
        if node.active_arm is not None and len(act_arms) == 1:
            arm = act_arms[0]
            dn, dm = dict(env_name), dict(env_map)
            stmts = self.lower_scoped(arm.body, dn, dm)
            for i, ov in enumerate(node.outputs):
                if i < len(arm.outputs) and (av := arm.outputs[i]) in dn:
                    env_name[ov] = dn[av]
                    if av in dm:
                        env_map[ov] = dm[av]
                    if av in self.env_sig:
                        self.env_sig[ov] = self.env_sig[av]
            return stmts
        arms: list[list[si.ScheduleStmt]] = []
        first_arm: ir.BranchArm | None = None
        first_map: dict[int, si.ScheduleMapping] = {}
        for arm in node.arms:
            if arm.active and all(op.name in self.chosen for op in ir.collect_ops(arm.body)):
                dn, dm = dict(env_name), dict(env_map)
                prev_sc = self.phases.enter_branch()
                try:
                    arms.append(self.lower_scoped(arm.body, dn, dm))
                finally:
                    self.phases.leave_branch(prev_sc)
                if first_arm is None:
                    first_arm, first_map = arm, dm
        out: list[si.ScheduleStmt] = []
        if arms and any(arms):
            else_b = arms[1] if len(arms) > 1 else []
            cond = self.fresh(f"{node.name}_cond", "cond")
            self.params.append(si.ScheduleParam(name=cond, ty="bool"))
            out.append(si.BranchStmt(cond=cond, then_body=arms[0], else_body=else_b))
        fb = next(iter(env_name.values()), "()")
        for i, ov in enumerate(node.outputs):
            if first_arm and i < len(first_arm.outputs):
                av = first_arm.outputs[i]
                if av in first_map:
                    env_map[ov] = first_map[av]
                if av in self.env_sig:
                    self.env_sig[ov] = self.env_sig[av]
            env_name.setdefault(ov, fb)
        return out

    def lower_nodes(
        self, nodes: Sequence[ir.Node],
        env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping],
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
                    out.extend(self.lower_nodes(node.prologue, env_name, env_map))
                    body = self.lower_scoped(node.body, dict(env_name), dict(env_map))
                    var = self.fresh(node.name, "win", unused=True)
                    out.append(si.ForStmt(var=var, bound=str(node.depth), body=body))
                    out.extend(self.lower_nodes(node.epilogue, env_name, env_map))
        flush()
        return out

    def build(self) -> si.ScheduleIr:
        doms = {nm: list(cs.values()) for nm, cs in self.by_op.items()}
        lifted = ml.lift_module_schedule(
            self.program, self.chosen, doms,
            edge_bridges=self.bridges, chips=self.chips, opts=self.opts,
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
