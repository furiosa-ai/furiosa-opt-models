"""Hierarchical Program-to-ScheduleIr lowering for the furiosa-opt-core CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import schedule_ir as si
from .module_lift import (
    DEFAULT_EMIT_OPTIONS,
    EmitOptions,
    apply_emit_options,
    default_type_stem,
    format_schedule_result,
    fresh_ident,
    input_shape_template,
    lift_module_schedule,
    make_convert,
    op_context_and_quant as op_context_and_quant,
    param_rust_type,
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
        opts: EmitOptions = DEFAULT_EMIT_OPTIONS,
    ) -> None:
        self.program, self.chosen, self.opts = program, chosen, opts
        self.chips = max(1, chips if chips is not None else program.chips_hint)
        self.by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
        self.rank = {nm: i for i, nm in enumerate(op_order or ())}
        self.bridges = edge_bridges or {}
        self.mappings: dict[str, si.ScheduleMapping] = {}
        self.params: list[si.ScheduleParam] = []
        self.used_names: set[str] = set()
        self.used_vids = si.collect_used_vids(program)
        self.top_outs = set(program.outputs)
        self.carry_accs: set[str] = set()
        self.carry_targets: dict[int, str] = {}
        self.scoped = False

    def map_spec(
        self, tpl: ir.ShapeTemplate, tile_rows: int, ts: ir.TensorSpec | None = None
    ) -> si.ScheduleMapping:
        spec = si.mapping_spec(tpl, tile_rows, ts, chips=self.chips)
        return self.mappings.setdefault(spec.name, spec)

    def fresh(self, raw: str, fallback: str, *, unused: bool = False) -> str:
        return fresh_ident(self.used_names, raw, fallback, unused=unused)

    def lower_op(
        self, op: ir.Op, env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping]
    ) -> list[si.ScheduleStmt]:
        if (cand := self.by_op.get(op.name, {}).get(self.chosen.get(op.name, ""))) is None:
            raise ir.SsaError(f"missing chosen candidate for op {op.name!r}")
        tr = max(1, cand.tile_rows)
        out_tpl = cand.out_cuts[0] if cand.out_cuts else ir.ShapeTemplate(ir.Space.DM)
        out_ts = self.program.tensors.get(op.outputs[0]) if op.outputs else None
        out_m = self.map_spec(out_tpl, tr, out_ts)
        ctx, quant = op_context_and_quant(op, cand)
        pdma = op.role == ir.OpRole.PCIE or ctx == "Pdma"
        stmts: list[si.ScheduleStmt] = []
        args: list[str] = []
        for port, vid in enumerate(op.inputs):
            src_var = env_name.get(vid, f"v_{vid}")
            in_tpl = cand.in_cuts[port] if port < len(cand.in_cuts) else out_tpl
            dst_m = self.map_spec(in_tpl, tr, self.program.tensors.get(vid))
            src_m = env_map.get(vid)
            raw_b = self.bridges.get(f"{op.name}:{port}")
            xfer = si.resolve_transfer(raw_b, src_m, dst_m, pdma=pdma) if src_m else "Noop"
            if src_m is not None and (src_m.name != dst_m.name or pdma or xfer != "Noop"):
                cvar = self.fresh(f"{op.name}_in{port}", "conv")
                stmts.append(make_convert(cvar, src_m.name, dst_m.name, xfer, src_var))
                args.append(cvar)
            else:
                args.append(src_var)
        op_xfer: si.ScheduleTransfer = "Pdma" if pdma else ("Tdma" if ctx == "Tdma" else "Noop")
        live = self.used_vids if self.scoped else (self.used_vids | self.top_outs)
        bind = self.fresh(op.name, "op", unused=not any(v in live for v in op.outputs))
        st_expr = "&mut *state" if op.role in (ir.OpRole.ATTEND, ir.OpRole.WY) else "&mut ()"
        if st_expr == "&mut ()":
            if (
                acc := next(
                    (self.carry_targets[v] for v in op.outputs if v in self.carry_targets), None
                )
            ) is not None:
                st_expr = f"&mut {acc}"
        stmts.append(
            si.RunStmt(
                bind=bind,
                path=si.sanitize_path(op.name),
                context=ctx,
                transfer=op_xfer,
                quantization=quant,
                state_expr=st_expr,
                args=args,
            )
        )
        for port, vid in enumerate(op.outputs):
            ot = cand.out_cuts[port] if port < len(cand.out_cuts) else None
            pm = out_m if ot is None else self.map_spec(ot, tr, self.program.tensors.get(vid))
            env_name[vid], env_map[vid] = (bind if len(op.outputs) == 1 else f"{bind}.{port}"), pm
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
                pre.append(make_convert(f"mut {acc}", im.name, im.name, "Noop", src_a))
                self.carry_accs.add(acc)
            in_n[cv], in_m[cv], acc_by_out[ov], self.carry_targets[cov] = acc, im, acc, acc
        try:
            body = self.lower_scoped(node.body, in_n, in_m)
        finally:
            self.carry_targets = prev_targets
        for iv, cov, ov in zip(node.init, node.carry_out, node.outputs, strict=True):
            cm, im, acc = in_m.get(cov), env_map.get(iv), acc_by_out[ov]
            if cm is not None and im is not None and cm.name != im.name:
                b_nm = self.fresh(f"{node.name}_carry", "carry", unused=True)
                xfer = si.resolve_transfer(None, cm, im)
                body.append(make_convert(b_nm, cm.name, im.name, xfer, in_n.get(cov, acc)))
                env_map[ov] = im
            elif (fm := cm or im) is not None:
                env_map[ov] = fm
            env_name[ov] = acc
        return [
            *pre,
            si.ForStmt(
                var=self.fresh(node.name, "layer", unused=True), bound=str(node.count), body=body
            ),
        ]

    def lower_branch(
        self, node: ir.Branch, env_name: dict[int, str], env_map: dict[int, si.ScheduleMapping]
    ) -> list[si.ScheduleStmt]:
        arms: list[list[si.ScheduleStmt]] = []
        first_arm: ir.BranchArm | None = None
        first_map: dict[int, si.ScheduleMapping] = {}
        for arm in node.arms:
            if arm.active and all(op.name in self.chosen for op in ir.collect_ops(arm.body)):
                dn, dm = dict(env_name), dict(env_map)
                arms.append(self.lower_scoped(arm.body, dn, dm))
                if first_arm is None:
                    first_arm, first_map = arm, dm
        out: list[si.ScheduleStmt] = []
        if arms:
            else_b = arms[1] if len(arms) > 1 else []
            cond = self.fresh(f"{node.name}_cond", "cond") if else_b else "true"
            if else_b:
                self.params.append(si.ScheduleParam(name=cond, ty="bool"))
            out.append(si.BranchStmt(cond=cond, then_body=arms[0], else_body=else_b))
        fb = next(iter(env_name.values()), "()")
        for i, ov in enumerate(node.outputs):
            av = first_arm.outputs[i] if (first_arm and i < len(first_arm.outputs)) else None
            if av is not None and av in first_map:
                env_map[ov] = first_map[av]
            env_name.setdefault(ov, fb)
        return out

    def lower_nodes(
        self,
        nodes: Sequence[ir.Node],
        env_name: dict[int, str],
        env_map: dict[int, si.ScheduleMapping],
    ) -> list[si.ScheduleStmt]:
        out: list[si.ScheduleStmt] = []
        run: list[ir.Op] = []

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
        if (
            lifted := lift_module_schedule(
                self.program, self.chosen, doms, chips=self.chips, opts=self.opts
            )
        ) is not None:
            return lifted
        env_name: dict[int, str] = {}
        env_map: dict[int, si.ScheduleMapping] = {}
        for vid in self.program.inputs:
            ts = self.program.tensors.get(vid)
            tpl = input_shape_template(ts)
            pm = self.map_spec(tpl, infer_rows(ts), ts)
            raw = ts.name if ts is not None else f"in_{vid}"
            p_name = self.fresh(raw, f"in_{vid}", unused=vid not in self.used_vids)
            self.params.append(si.ScheduleParam(name=p_name, ty=param_rust_type(tpl, pm, ts)))
            env_name[vid], env_map[vid] = p_name, pm
        stmts = self.lower_nodes(self.program.nodes, env_name, env_map)
        fn = si.sanitize_ident(self.program.name, "schedule")
        pascal = default_type_stem(fn)
        base = si.ScheduleIr(
            fn_name=fn,
            model_type=f"{pascal}Model",
            state_type=f"{pascal}State",
            params=self.params,
            mappings=list(self.mappings.values()),
            stmts=stmts,
            result=format_schedule_result(self.program, env_name),
        )
        return apply_emit_options(base, self.opts)
