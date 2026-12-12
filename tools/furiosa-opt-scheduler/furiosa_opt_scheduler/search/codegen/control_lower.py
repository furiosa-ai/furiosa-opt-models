"""Control-flow and diff-span lowering routines for ScheduleIr emission."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import emit_types as et, schedule_ir as si
from .mapping_expr import LogicalTensorSig, logical_tensor_sig
from .schedule_verify import resolve_fold_bound

if TYPE_CHECKING:
    from .schedule_lower import SpecLowerer


class DiffSpanPlan(NamedTuple):
    span_outs: list[int]
    pre: list[si.ScheduleStmt]
    carry: dict[int, str]
    out_maps: dict[int, si.ScheduleMapping]
    out_sigs: dict[int, LogicalTensorSig]
    seed: str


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


def plan_diff_span(
    low: SpecLowerer,
    span: Sequence[ir.Op],
    env_name: Mapping[int, str],
    high_chosen: Mapping[str, str],
) -> DiffSpanPlan:
    span_outs = [v for op in span for v in op.outputs]
    in_uses: dict[int, int] = {}
    for op in span:
        for v in op.inputs:
            in_uses[v] = in_uses.get(v, 0) + 1
    escaping = [
        v for v in span_outs if v in low.top_outs or low.use_counts.get(v, 0) > in_uses.get(v, 0)
    ]
    pre: list[si.ScheduleStmt] = []
    carry: dict[int, str] = {}
    out_maps: dict[int, si.ScheduleMapping] = {}
    out_sigs: dict[int, LogicalTensorSig] = {}
    for op in span:
        cand = low.by_op[op.name][high_chosen[op.name]]
        tr = max(1, cand.tile_rows)
        for port, ov in enumerate(op.outputs):
            tpl = (
                cand.out_cuts[port] if port < len(cand.out_cuts) else ir.ShapeTemplate(ir.Space.DM)
            )
            o_ts = low.program.tensors.get(ov)
            out_maps[ov] = low.map_spec(tpl, tr, o_ts)
            out_sigs[ov] = logical_tensor_sig(tpl, o_ts)
    seed = next(iter(env_name.values()), "()")
    for ov in escaping:
        slot = low.fresh(f"br_out_{ov}", "br_out")
        om = out_maps[ov]
        pre.append(et.make_convert(f"mut {slot}", om.name, om.name, "Noop", seed))
        carry[ov] = slot
    return DiffSpanPlan(span_outs, pre, carry, out_maps, out_sigs, seed)


def lower_fold_node(
    low: SpecLowerer,
    node: ir.Fold,
    env_name: dict[int, str],
    env_map: dict[int, si.ScheduleMapping],
) -> list[si.ScheduleStmt]:
    in_n, in_m, pre = dict(env_name), dict(env_map), []
    prev_targets = dict(low.carry_targets)
    acc_by_out: dict[int, str] = {}
    for iv, cv, cov, ov in zip(node.init, node.carry_in, node.carry_out, node.outputs, strict=True):
        if (im := env_map.get(iv)) is None:
            ts = low.program.tensors.get(iv) or low.program.tensors.get(cv)
            im = low.map_spec(ir.ShapeTemplate(ts.space if ts else ir.Space.DM), infer_rows(ts), ts)
        if iv in env_name and env_name[iv] in low.carry_accs:
            acc = env_name[iv]
        else:
            acc = low.fresh(f"{node.name}_acc", "acc")
            src_a = env_name[iv] if iv in env_name else "()"
            pre.append(et.make_convert(f"mut {acc}", im.name, im.name, "Noop", src_a))
            low.carry_accs.add(acc)
        in_n[cv], in_m[cv], acc_by_out[ov], low.carry_targets[cov] = acc, im, acc, acc
        if iv in low.env_sig:
            low.env_sig[cv] = low.env_sig[iv]
    try:
        body = low.lower_scoped(node.body, in_n, in_m)
    finally:
        low.carry_targets = prev_targets
    for iv, cov, ov in zip(node.init, node.carry_out, node.outputs, strict=True):
        cm, im, acc = in_m.get(cov), env_map.get(iv), acc_by_out[ov]
        if cm is not None and im is not None and cm.name != im.name:
            b_nm = low.fresh(f"{node.name}_carry", "carry", unused=True)
            xfer = si.resolve_transfer(None, cm, im)
            body.append(et.make_convert(b_nm, cm.name, im.name, xfer, in_n.get(cov, acc)))
            env_map[ov] = im
        elif (fm := cm or im) is not None:
            env_map[ov] = fm
        if (sg := low.env_sig.get(cov) or low.env_sig.get(iv)) is not None:
            low.env_sig[ov] = sg
        env_name[ov] = acc
    bound = resolve_fold_bound(node, low.fresh, low.params)
    var = low.fresh(node.name, "layer", unused=True)
    return [*pre, si.ForStmt(var=var, bound=bound, body=body)]


def lower_branch_node(
    low: SpecLowerer,
    node: ir.Branch,
    env_name: dict[int, str],
    env_map: dict[int, si.ScheduleMapping],
) -> list[si.ScheduleStmt]:
    act_arms = [a for a in node.arms if a.active]
    if node.active_arm is not None and len(act_arms) == 1:
        arm = act_arms[0]
        dn, dm = dict(env_name), dict(env_map)
        stmts = low.lower_scoped(arm.body, dn, dm)
        for i, ov in enumerate(node.outputs):
            if i < len(arm.outputs) and (av := arm.outputs[i]) in dn:
                env_name[ov] = dn[av]
                if av in dm:
                    env_map[ov] = dm[av]
                if av in low.env_sig:
                    low.env_sig[ov] = low.env_sig[av]
        return stmts
    arms: list[list[si.ScheduleStmt]] = []
    first_arm: ir.BranchArm | None = None
    first_map: dict[int, si.ScheduleMapping] = {}
    for arm in node.arms:
        if arm.active and all(op.name in low.chosen for op in ir.collect_ops(arm.body)):
            dn, dm = dict(env_name), dict(env_map)
            prev_sc = low.phases.enter_branch()
            try:
                arms.append(low.lower_scoped(arm.body, dn, dm))
            finally:
                low.phases.leave_branch(prev_sc)
            if first_arm is None:
                first_arm, first_map = arm, dm
    out: list[si.ScheduleStmt] = []
    if arms and any(arms):
        else_b = arms[1] if len(arms) > 1 else []
        cond = low.fresh(f"{node.name}_cond", "cond")
        low.params.append(si.ScheduleParam(name=cond, ty="bool"))
        out.append(si.BranchStmt(cond=cond, then_body=arms[0], else_body=else_b))
    fb = next(iter(env_name.values()), "()")
    for i, ov in enumerate(node.outputs):
        if first_arm and i < len(first_arm.outputs):
            av = first_arm.outputs[i]
            if av in first_map:
                env_map[ov] = first_map[av]
            if av in low.env_sig:
                low.env_sig[ov] = low.env_sig[av]
        env_name.setdefault(ov, fb)
    return out


def lower_window_node(
    low: SpecLowerer,
    node: ir.Window,
    env_name: dict[int, str],
    env_map: dict[int, si.ScheduleMapping],
) -> list[si.ScheduleStmt]:
    out = low.lower_nodes(node.prologue, env_name, env_map)
    body = low.lower_scoped(node.body, dict(env_name), dict(env_map))
    var = low.fresh(node.name, "win", unused=True)
    out.append(si.ForStmt(var=var, bound=str(node.depth), body=body))
    out.extend(low.lower_nodes(node.epilogue, env_name, env_map))
    return out
