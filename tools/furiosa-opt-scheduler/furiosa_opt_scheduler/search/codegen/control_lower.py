"""Control-flow and diff-span lowering routines for ScheduleIr emission."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from ...ir import program as ir
from ..space.cuts import CutCandidate, infer_rows
from . import emit_types as et, schedule_ir as si
from .mapping_expr import LogicalTensorSig, logical_tensor_sig
from .schedule_verify import make_carry_convert, resolve_fold_bound

if TYPE_CHECKING:
    from .schedule_lower import SpecLowerer


class LoweredArm(NamedTuple):
    arm: ir.BranchArm
    stmts: list[si.ScheduleStmt]
    names: dict[int, str]
    maps: dict[int, si.ScheduleMapping]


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
    handle_outs: set[int] = set()
    for iv, cv, cov, ov in zip(node.init, node.carry_in, node.carry_out, node.outputs, strict=True):
        if (im := env_map.get(iv)) is None:
            ts = low.program.tensors.get(iv) or low.program.tensors.get(cv)
            im = low.map_spec(ir.ShapeTemplate(ts.space if ts else ir.Space.DM), infer_rows(ts), ts)
        is_h = low.phases.is_handle_var(env_name.get(iv, ""))
        if iv in env_name and env_name[iv] in low.carry_accs:
            acc = env_name[iv]
        else:
            acc = low.fresh(f"{node.name}_acc", "acc")
            src_a = env_name[iv] if iv in env_name else "()"
            pre.append(et.make_convert(f"mut {acc}", im.name, im.name, "Noop", src_a))
            low.carry_accs.add(acc)
        in_n[cv], in_m[cv], acc_by_out[ov] = acc, im, acc
        if is_h:
            low.phases.handle_vars.add(acc)
            handle_outs.add(ov)
        else:
            low.carry_targets[cov] = acc
        if iv in low.env_sig:
            low.env_sig[cv] = low.env_sig[iv]
    try:
        body = low.lower_scoped(node.body, in_n, in_m)
    finally:
        low.carry_targets = prev_targets
    for iv, cov, ov in zip(node.init, node.carry_out, node.outputs, strict=True):
        cm, im, acc = in_m.get(cov), env_map.get(iv), acc_by_out[ov]
        cov_nm = in_n.get(cov, acc)
        if cm is not None and im is not None and cm.name != im.name:
            body.append(make_carry_convert(acc, cm, im, im.name, cov_nm))
            env_map[ov] = im
        elif ov in handle_outs and cov_nm != acc and (hm := cm or im) is not None:
            body.append(make_carry_convert(acc, hm, hm, hm.name, cov_nm))
            env_map[ov] = hm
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
    sel_arms = [a for a in node.arms if a.active] or list(node.arms)
    if len(sel_arms) > 2:
        raise ir.SsaError(f"dynamic Branch {node.name!r} with {len(sel_arms)} active arms")
    lowered: list[LoweredArm] = []
    for arm in sel_arms:
        if missing := [op.name for op in ir.collect_ops(arm.body) if op.name not in low.chosen]:
            raise ir.SsaError(f"dynamic Branch {node.name!r} missing chosen ops: {missing[:4]}")
        dn, dm = dict(env_name), dict(env_map)
        prev_sc = low.phases.enter_branch()
        try:
            lowered.append(LoweredArm(arm, low.lower_scoped(arm.body, dn, dm), dn, dm))
        finally:
            low.phases.leave_branch(prev_sc)
    if len(lowered) == 1:
        arm0, stmts0, dn0, dm0 = lowered[0]
        for i, ov in enumerate(node.outputs):
            if i < len(arm0.outputs) and (av := arm0.outputs[i]) in dn0:
                env_name[ov] = dn0[av]
                if av in dm0:
                    env_map[ov] = dm0[av]
                if av in low.env_sig:
                    low.env_sig[ov] = low.env_sig[av]
        return stmts0
    (arm0, t_stmts, t_dn, t_dm), (arm1, e_stmts, e_dn, e_dm) = lowered[0], lowered[1]
    pre: list[si.ScheduleStmt] = []
    fb = next(iter(env_name.values()), "()")
    for i, ov in enumerate(node.outputs):
        v0 = arm0.outputs[i] if i < len(arm0.outputs) else -1
        v1 = arm1.outputs[i] if i < len(arm1.outputs) else -1
        t_nm, e_nm = t_dn.get(v0), e_dn.get(v1)
        if t_nm is None or e_nm is None:
            if ov not in low.used_vids and ov not in low.top_outs:
                continue
            raise ir.SsaError(f"dynamic Branch {node.name!r} output {ov} missing arm binding")
        t_mp, e_mp = t_dm.get(v0), e_dm.get(v1)
        if t_nm == e_nm and t_mp == e_mp:
            env_name[ov] = t_nm
            if t_mp is not None:
                env_map[ov] = t_mp
            if v0 in low.env_sig:
                low.env_sig[ov] = low.env_sig[v0]
            continue
        jm = t_mp or e_mp
        if jm is None:
            ts = low.program.tensors.get(ov)
            jm = low.map_spec(ir.ShapeTemplate(ts.space if ts else ir.Space.DM), infer_rows(ts), ts)
        jvar = low.fresh(f"{node.name}_out_{i}", "branch_out")
        init_arg = env_name.get(v0) or env_name.get(v1) or fb
        pre.append(et.make_convert(f"mut {jvar}", jm.name, jm.name, "Noop", init_arg))
        t_xf = si.resolve_transfer(None, t_mp, jm) if t_mp is not None and t_mp != jm else "Noop"
        e_xf = si.resolve_transfer(None, e_mp, jm) if e_mp is not None and e_mp != jm else "Noop"
        t_stmts.append(
            si.ConvertStmt(
                bind=jvar,
                assign=True,
                from_map=t_mp.name if t_mp is not None else jm.name,
                to_map=jm.name,
                transfer=t_xf,
                arg=t_nm,
            )
        )
        e_stmts.append(
            si.ConvertStmt(
                bind=jvar,
                assign=True,
                from_map=e_mp.name if e_mp is not None else jm.name,
                to_map=jm.name,
                transfer=e_xf,
                arg=e_nm,
            )
        )
        env_name[ov], env_map[ov] = jvar, jm
        if (sg := low.env_sig.get(v0) or low.env_sig.get(v1)) is not None:
            low.env_sig[ov] = sg
    if t_stmts or e_stmts:
        cond = low.fresh(f"{node.name}_cond", "cond")
        low.params.append(si.ScheduleParam(name=cond, ty="bool"))
        pre.append(si.BranchStmt(cond=cond, then_body=t_stmts, else_body=e_stmts))
    return pre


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
