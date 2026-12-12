"""Leaf-local BranchStmt lowering for two-regime multicell schedules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from ...ir import program as ir
from ..solver.multicell import LeafBranchSpec, MulticellResult
from ..space.cuts import CutCandidate
from . import module_lift as ml, schedule_ir as si
from .mapping_expr import LogicalTensorSig, logical_tensor_sig
from .schedule_lower import SpecLowerer


def resolve_policy(
    policy: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    fallback: Mapping[str, str] | None = None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for op, cs in domains.items():
        valid = {c.name for c in cs}
        pk = policy.get(op, "")
        matches = [c for c in cs if (c.policy_key or c.name) == pk or c.name == pk]
        if matches:
            out[op] = min(matches, key=lambda c: c.cp_us()).name
        elif fallback and (fb_nm := fallback.get(op)) in valid:
            out[op] = fb_nm
        elif cs:
            out[op] = min(cs, key=lambda c: c.cp_us()).name
    return out


class LeafBranchLowerer(SpecLowerer):
    def __init__(
        self,
        program: ir.Program,
        low_chosen: Mapping[str, str],
        high_chosen: Mapping[str, str],
        domains: Mapping[str, Sequence[CutCandidate]],
        branch: LeafBranchSpec,
        *,
        low_domains: Mapping[str, Sequence[CutCandidate]] | None = None,
        regime_branches: Sequence[LeafBranchSpec] = (),
        regime_chosens: Sequence[Mapping[str, str]] = (),
        regime_domains: Sequence[Mapping[str, Sequence[CutCandidate]]] = (),
        op_order: Sequence[str] | None = None,
        edge_bridges: Mapping[str, str] | None = None,
        chips: int | None = None,
        opts: ml.EmitOptions = ml.DEFAULT_EMIT_OPTIONS,
    ) -> None:
        super().__init__(
            program,
            high_chosen,
            domains,
            op_order=op_order,
            edge_bridges=edge_bridges,
            chips=chips,
            opts=replace(opts, module_lift=False),
        )
        self.low_chosen, self.high_chosen = low_chosen, high_chosen
        self.high_by_op = self.by_op
        self.low_by_op = (
            {nm: {c.name: c for c in cs} for nm, cs in low_domains.items()}
            if low_domains is not None
            else self.by_op
        )
        self.branch = branch
        self.branches = tuple(regime_branches) if regime_branches else (branch,)
        self.arm_chosens = tuple(regime_chosens) if regime_chosens else (low_chosen, high_chosen)
        self.arm_by_ops = (
            tuple({nm: {c.name: c for c in cs} for nm, cs in d.items()} for d in regime_domains)
            if regime_domains
            else (self.low_by_op, self.high_by_op)
        )
        self.diff_set = frozenset(op for br in self.branches for op in br.diff_ops)
        self.has_rows_param = False

    def ensure_rows(self) -> None:
        if not self.has_rows_param and not any(p.name == "live_rows" for p in self.params):
            self.params.append(si.ScheduleParam(name="live_rows", ty="usize"))
        self.has_rows_param = True

    def lower_arm(
        self,
        span: Sequence[ir.Op],
        arm_chosen: Mapping[str, str],
        arm_by_op: dict[str, dict[str, CutCandidate]],
        env_name: dict[int, str],
        env_map: dict[int, si.ScheduleMapping],
        carry: Mapping[int, str],
        out_maps: Mapping[int, si.ScheduleMapping],
    ) -> list[si.ScheduleStmt]:
        prev_ch, prev_by = self.chosen, self.by_op
        prev_sig, prev_ct, prev_sc = dict(self.env_sig), dict(self.carry_targets), self.scoped
        prev_br = self.phases.enter_branch()
        self.chosen, self.by_op, self.scoped = arm_chosen, arm_by_op, True
        self.carry_targets = {**prev_ct, **carry}
        try:
            stmts: list[si.ScheduleStmt] = []
            for op in span:
                stmts.extend(self.lower_op(op, env_name, env_map))
            for ov in carry:
                target_m = out_maps[ov]
                arm_m = env_map.get(ov)
                if arm_m is not None and arm_m.name != target_m.name:
                    b_nm = self.fresh(f"br_conv_{ov}", "conv", unused=True)
                    xfer = si.resolve_transfer(None, arm_m, target_m)
                    stmts.append(
                        ml.make_convert(b_nm, arm_m.name, target_m.name, xfer, env_name[ov])
                    )
            return stmts
        finally:
            self.phases.leave_branch(prev_br)
            self.chosen, self.by_op, self.env_sig = prev_ch, prev_by, prev_sig
            self.carry_targets, self.scoped = prev_ct, prev_sc

    def lower_diff(
        self,
        span: Sequence[ir.Op],
        env_name: dict[int, str],
        env_map: dict[int, si.ScheduleMapping],
    ) -> list[si.ScheduleStmt]:
        self.ensure_rows()
        span_outs = [v for op in span for v in op.outputs]
        in_uses: dict[int, int] = {}
        for op in span:
            for v in op.inputs:
                in_uses[v] = in_uses.get(v, 0) + 1
        escaping = [
            v
            for v in span_outs
            if v in self.top_outs or self.use_counts.get(v, 0) > in_uses.get(v, 0)
        ]
        pre: list[si.ScheduleStmt] = []
        carry: dict[int, str] = {}
        out_maps: dict[int, si.ScheduleMapping] = {}
        out_sigs: dict[int, LogicalTensorSig] = {}
        for op in span:
            cand = self.by_op[op.name][self.high_chosen[op.name]]
            tr = max(1, cand.tile_rows)
            for port, ov in enumerate(op.outputs):
                tpl = (
                    cand.out_cuts[port]
                    if port < len(cand.out_cuts)
                    else ir.ShapeTemplate(ir.Space.DM)
                )
                o_ts = self.program.tensors.get(ov)
                out_maps[ov] = self.map_spec(tpl, tr, o_ts)
                out_sigs[ov] = logical_tensor_sig(tpl, o_ts)
        seed = next(iter(env_name.values()), "()")
        for ov in escaping:
            slot = self.fresh(f"br_out_{ov}", "br_out")
            om = out_maps[ov]
            pre.append(ml.make_convert(f"mut {slot}", om.name, om.name, "Noop", seed))
            carry[ov] = slot
        arm_bodies: list[list[si.ScheduleStmt]] = []
        for idx, (ach, aby) in enumerate(zip(self.arm_chosens, self.arm_by_ops, strict=True)):
            body: list[si.ScheduleStmt] = self.lower_arm(
                span, ach, aby, dict(env_name), dict(env_map), carry, out_maps
            )
            if idx == len(self.arm_chosens) - 1 and len(self.branches) >= 2:
                trs = [
                    aby[op.name][ach[op.name]].tile_rows
                    for op in span
                    if op.shape is not None
                    and aby[op.name][ach[op.name]].tile_rows < op.shape.m
                ]
                if trs:
                    v_t = self.fresh("tile", "tile")
                    body = [si.ForStmt(var=v_t, bound=f"live_rows.div_ceil({min(trs)})", body=body)]
            arm_bodies.append(body)
        for ov in span_outs:
            env_map[ov] = out_maps[ov]
            env_name[ov] = carry[ov] if ov in carry else env_name.get(ov, seed)
            self.env_sig[ov] = out_sigs[ov]
        tail: list[si.ScheduleStmt] = arm_bodies[-1]
        for br, then_b in reversed(list(zip(self.branches, arm_bodies[:-1], strict=True))):
            tail = [si.BranchStmt(cond=br.cond, then_body=then_b, else_body=tail)]
        return [*pre, *tail]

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
            ordered = sorted(run, key=key) if key else list(run)
            run.clear()
            i = 0
            while i < len(ordered):
                if ordered[i].name not in self.diff_set:
                    out.extend(self.lower_op(ordered[i], env_name, env_map))
                    i += 1
                    continue
                j = i + 1
                while j < len(ordered) and ordered[j].name in self.diff_set:
                    j += 1
                out.extend(self.lower_diff(ordered[i:j], env_name, env_map))
                i = j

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


def build_multicell_schedule(
    program: ir.Program,
    result: MulticellResult,
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    low_domains: Mapping[str, Sequence[CutCandidate]] | None = None,
    regime_domains: Sequence[Mapping[str, Sequence[CutCandidate]]] | None = None,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
    chips: int | None = None,
    opts: ml.EmitOptions = ml.DEFAULT_EMIT_OPTIONS,
) -> si.ScheduleIr:
    fb = result.per_cell_chosen.get(program.name)
    rbs = result.regime_branches or ((result.branch,) if result.branch is not None else ())
    if not rbs:
        chosen = (
            dict(fb.to_dict()) if fb is not None else resolve_policy(result.policy_chosen, domains)
        )
        return si.build_schedule_ir(
            program, chosen, domains, op_order=op_order, edge_bridges=edge_bridges,
            chips=chips, opts=opts,
        )
    hi_fb = result.per_cell_chosen.get(rbs[-1].evidence.high_regime_cells[0])
    lo_dom = low_domains if low_domains is not None else domains
    arm_pols = [*(br.low_policy for br in rbs), rbs[-1].high_policy]
    arm_doms = (
        list(regime_domains)
        if regime_domains is not None and len(regime_domains) == len(arm_pols)
        else [lo_dom, *(domains for _ in range(len(arm_pols) - 1))]
    )
    pcc = result.per_cell_chosen
    arm_fbs = [*(pcc.get(br.evidence.low_regime_cells[-1]) for br in rbs), hi_fb or fb]
    arm_ch = [resolve_policy(p, d, f) for p, d, f in zip(arm_pols, arm_doms, arm_fbs, strict=True)]
    return LeafBranchLowerer(
        program, arm_ch[0], arm_ch[-1], domains, rbs[0], low_domains=low_domains,
        regime_branches=rbs, regime_chosens=arm_ch, regime_domains=arm_doms,
        op_order=op_order, edge_bridges=edge_bridges, chips=chips, opts=opts,
    ).build()
