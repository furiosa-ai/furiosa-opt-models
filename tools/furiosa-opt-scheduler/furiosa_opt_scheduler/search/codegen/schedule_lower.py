"""Hierarchical Program-to-ScheduleIr lowering for the furiosa-opt-core CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import schedule_ir as si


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
    ) -> None:
        self.program, self.chosen = program, chosen
        self.chips = max(1, chips if chips is not None else program.chips_hint)
        self.by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
        self.rank = {nm: i for i, nm in enumerate(op_order or ())}
        self.bridges = edge_bridges or {}
        self.mappings: dict[str, si.ScheduleMapping] = {}
        self.params: list[si.ScheduleParam] = []
        self.used_names: set[str] = set()
        self.used_vids = si.collect_used_vids(program)
        self.top_outs = set(program.outputs)
        self.scoped = False

    def map_spec(
        self, tpl: ir.ShapeTemplate, tile_rows: int, ts: ir.TensorSpec | None = None
    ) -> si.ScheduleMapping:
        spec = si.mapping_spec(tpl, tile_rows, ts, chips=self.chips)
        return self.mappings.setdefault(spec.name, spec)

    def fresh(self, raw: str, fallback: str, *, unused: bool = False) -> str:
        base = si.sanitize_ident(raw, fallback)
        cand = f"_{base}" if unused and not base.startswith("_") else base
        name, idx = cand, 2
        while name in self.used_names:
            name, idx = f"{cand}_{idx}", idx + 1
        self.used_names.add(name)
        return name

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
                stmts.append(
                    si.ConvertStmt(
                        bind=cvar,
                        from_map=src_m.name,
                        to_map=dst_m.name,
                        transfer=xfer,
                        arg=src_var,
                    )
                )
                args.append(cvar)
            else:
                args.append(src_var)
        op_xfer: si.ScheduleTransfer = "Pdma" if pdma else ("Tdma" if ctx == "Tdma" else "Noop")
        live = self.used_vids if self.scoped else (self.used_vids | self.top_outs)
        bind = self.fresh(op.name, "op", unused=not any(v in live for v in op.outputs))
        st_expr = "&mut *state" if op.role in (ir.OpRole.ATTEND, ir.OpRole.WY) else "&mut ()"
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
    ) -> si.ForStmt:
        in_n, in_m = dict(env_name), dict(env_map)
        for iv, cv in zip(node.init, node.carry_in, strict=True):
            in_n[cv] = env_name.get(iv, f"v_{iv}")
            if iv in env_map:
                in_m[cv] = env_map[iv]
        body = self.lower_scoped(node.body, in_n, in_m)
        for iv, cov, ov in zip(node.init, node.carry_out, node.outputs, strict=True):
            cm, im = in_m.get(cov), env_map.get(iv)
            if cm is not None and im is not None and cm.name != im.name:
                body.append(
                    si.ConvertStmt(
                        bind=self.fresh(f"{node.name}_carry", "carry", unused=True),
                        from_map=cm.name,
                        to_map=im.name,
                        transfer=si.resolve_transfer(None, cm, im),
                        arg=in_n.get(cov, env_name.get(iv, f"v_{iv}")),
                    )
                )
                env_map[ov] = im
            elif cm is not None:
                env_map[ov] = cm
            env_name[ov] = env_name.get(iv, f"v_{iv}")
        return si.ForStmt(
            var=self.fresh(node.name, "layer", unused=True), bound=str(node.count), body=body
        )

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
                    out.append(self.lower_fold(node, env_name, env_map))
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
        env_name: dict[int, str] = {}
        env_map: dict[int, si.ScheduleMapping] = {}
        for vid in self.program.inputs:
            ts = self.program.tensors.get(vid)
            tpl = (
                ir.ShapeTemplate(ir.Space.HBM)
                if ts is None
                else ir.ShapeTemplate(
                    ts.space, ts.dtype, tuple(ts.axes.items()), nbytes_override=ts.nbytes or None
                )
            )
            pm = self.map_spec(tpl, infer_rows(ts), ts)
            raw = ts.name if ts is not None else f"in_{vid}"
            p_name = self.fresh(raw, f"in_{vid}", unused=vid not in self.used_vids)
            dt = ts.dtype.lower() if ts is not None else "bf16"
            sc = "f32" if dt in ("fp32", "f32") else ("i32" if dt in ("i32", "int32") else "bf16")
            m = f"<{pm.name} as Mapping>"
            ty = (
                f"&HbmTensor<{sc}, {m}::Chip, {m}::InSlice>"
                if tpl.space == ir.Space.HBM
                else f"&DmTensor<{sc}, {m}::Chip, {m}::Cluster, {m}::Slice, {m}::InSlice>"
            )
            self.params.append(si.ScheduleParam(name=p_name, ty=ty))
            env_name[vid], env_map[vid] = p_name, pm
        stmts = self.lower_nodes(self.program.nodes, env_name, env_map)
        fn = si.sanitize_ident(self.program.name, "schedule")
        pascal = "".join(part.capitalize() for part in fn.split("_") if part) or "Program"
        outs = [env_name.get(v, "()") for v in self.program.outputs]
        res = "" if not outs else (outs[0] if len(outs) == 1 else f"({', '.join(outs)})")
        return si.ScheduleIr(
            fn_name=fn,
            model_type=f"{pascal}Model",
            state_type=f"{pascal}State",
            params=self.params,
            mappings=list(self.mappings.values()),
            stmts=stmts,
            result=res,
        )
