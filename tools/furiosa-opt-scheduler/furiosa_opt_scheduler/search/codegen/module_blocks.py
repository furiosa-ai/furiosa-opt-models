"""Structured Fold/Branch block lifting preserving ForStmt and BranchStmt hierarchy."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from ...ir import program as ir
from . import schedule_ir as si
from .mapping_expr import LogicalTensorSig
from .module_groups import LiftedCall, build_node_calls, is_structural_fold
from .schedule_verify import make_noop_convert, resolve_fold_bound


@dataclass(frozen=True, slots=True)
class CallItem:
    call: LiftedCall


@dataclass(frozen=True, slots=True)
class FoldItem:
    node: ir.Fold
    body: Sequence[LiftedItem]


@dataclass(frozen=True, slots=True)
class BranchItem:
    node: ir.Branch
    then_items: Sequence[LiftedItem]
    else_items: Sequence[LiftedItem]


LiftedItem = CallItem | FoldItem | BranchItem


def has_structural_fold(nodes: Sequence[ir.Node], wfields: Mapping[int, str]) -> bool:
    for nd in nodes:
        if is_structural_fold(nd, wfields):
            return True
        if isinstance(nd, ir.Branch) and any(
            has_structural_fold(arm.body, wfields) for arm in nd.arms if arm.active
        ):
            return True
    return False


def build_lifted_items(
    nodes: Sequence[ir.Node],
    wfields: Mapping[int, str],
    act_in: frozenset[int],
    state_vids: frozenset[int],
    prog_outs: frozenset[int],
    prod_rank: dict[int, int],
    prod_path: dict[int, str],
) -> list[LiftedItem]:
    """Lift a node sequence while preserving structural Fold and Branch hierarchy."""
    items: list[LiftedItem] = []
    buf: list[ir.Node] = []

    def sub(nds: Sequence[ir.Node], rk: dict[int, int], pt: dict[int, str]) -> list[LiftedItem]:
        return build_lifted_items(nds, wfields, act_in, state_vids, prog_outs, rk, pt)

    def flush() -> None:
        if buf:
            calls = build_node_calls(
                buf, wfields, act_in, state_vids, prog_outs, prod_rank, prod_path
            )
            items.extend(CallItem(c) for c in calls)
            buf.clear()

    for nd in nodes:
        if is_structural_fold(nd, wfields):
            assert isinstance(nd, ir.Fold)
            flush()
            in_r, in_p = dict(prod_rank), dict(prod_path)
            for iv, cv in zip(nd.init, nd.carry_in, strict=True):
                in_r[cv] = in_r.get(iv, -1)
                if iv in in_p:
                    in_p[cv] = in_p[iv]
            body_items = sub(nd.body, in_r, in_p)
            rk = max(prod_rank.values(), default=-1) + 1
            for iv, cov, ov in zip(nd.init, nd.carry_out, nd.outputs, strict=True):
                prod_rank[ov] = rk
                prod_path[ov] = in_p.get(cov, in_p.get(iv, nd.name))
            if body_items:
                items.append(FoldItem(nd, body_items))
        elif isinstance(nd, ir.Branch) and nd.active_arm is not None:
            flush()
            arm = nd.arms[nd.active_arm]
            items.extend(sub(arm.body, prod_rank, prod_path))
            rk = max(prod_rank.values(), default=-1) + 1
            for i, ov in enumerate(nd.outputs):
                av = arm.outputs[i] if i < len(arm.outputs) else ov
                prod_rank[ov], prod_path[ov] = prod_rank.get(av, rk), prod_path.get(av, nd.name)
        elif isinstance(nd, ir.Branch) and (
            nd.active_arm is None
            or any(has_structural_fold(arm.body, wfields) for arm in nd.arms if arm.active)
        ):
            flush()
            arm_items, first_p = [], {}
            for arm in nd.arms:
                if arm.active:
                    ar, ap = dict(prod_rank), dict(prod_path)
                    arm_items.append(sub(arm.body, ar, ap))
                    if not first_p:
                        first_p = ap
            rk = max(prod_rank.values(), default=-1) + 1
            for ov in nd.outputs:
                prod_rank[ov], prod_path[ov] = rk, first_p.get(ov, nd.name)
            if any(arm_items):
                items.append(
                    BranchItem(nd, arm_items[0], arm_items[1] if len(arm_items) > 1 else ())
                )
        else:
            buf.append(nd)
    flush()
    return items


def lift_program_items(program: ir.Program, wfields: Mapping[int, str]) -> list[LiftedItem]:
    first_ops = ir.collect_ops((program.nodes[0],)) if program.nodes else ()
    entry_ins = set(first_ops[0].inputs) if first_ops else set()
    non_w = [v for v in program.inputs if v not in wfields]
    act_in = frozenset(v for v in non_w if v in entry_ins) or frozenset(non_w)
    state_vids = frozenset(v for v in non_w if v not in act_in)
    return build_lifted_items(
        program.nodes,
        wfields,
        act_in,
        state_vids,
        frozenset(program.outputs),
        {v: -1 for v in act_in},
        {},
    )


def collect_item_vids(items: Sequence[LiftedItem], out: set[int]) -> None:
    for it in items:
        match it:
            case CallItem(call=c):
                out.update(c.in_vids)
            case FoldItem(node=nd, body=body):
                out.update(nd.init)
                collect_item_vids(body, out)
            case BranchItem(then_items=ti, else_items=ei):
                collect_item_vids(ti, out)
                collect_item_vids(ei, out)
            case unreachable:
                assert_never(unreachable)


def any_stateful(items: Sequence[LiftedItem]) -> bool:
    for it in items:
        match it:
            case CallItem(call=c):
                if c.stateful:
                    return True
            case FoldItem(body=body):
                if any_stateful(body):
                    return True
            case BranchItem(then_items=ti, else_items=ei):
                if any_stateful(ti) or any_stateful(ei):
                    return True
            case unreachable:
                assert_never(unreachable)
    return False


@dataclass(slots=True)
class LiftEnv:
    names: dict[int, str]
    maps: dict[int, si.ScheduleMapping]
    sigs: dict[int, LogicalTensorSig]
    refs: dict[int, bool]

    def copy(self) -> LiftEnv:
        return LiftEnv(dict(self.names), dict(self.maps), dict(self.sigs), dict(self.refs))


def copy_vid_meta(dst: LiftEnv, dst_v: int, src: LiftEnv, src_v: int) -> None:
    if src_v in src.maps:
        dst.maps[dst_v] = src.maps[src_v]
    if src_v in src.sigs:
        dst.sigs[dst_v] = src.sigs[src_v]


def emit_lifted_items(
    seq: Sequence[LiftedItem],
    env: LiftEnv,
    emit_call: Callable[[LiftedCall, LiftEnv], list[si.ScheduleStmt]],
    fresh: Callable[..., str],
    params: list[si.ScheduleParam],
    used_vids: frozenset[int] = frozenset(),
    default_map: str = "HbmIo",
) -> list[si.ScheduleStmt]:
    """Recursively emit RunStmt, ForStmt, and BranchStmt for lifted module blocks."""
    out_s: list[si.ScheduleStmt] = []

    def emit_sub(s: Sequence[LiftedItem], e: LiftEnv) -> list[si.ScheduleStmt]:
        return emit_lifted_items(s, e, emit_call, fresh, params, used_vids, default_map)

    for it in seq:
        match it:
            case CallItem(call=c):
                out_s.extend(emit_call(c, env))
            case FoldItem(node=nd, body=body):
                sub, acc_by_ov = env.copy(), {}
                for iv, cv, ov in zip(nd.init, nd.carry_in, nd.outputs, strict=True):
                    if iv in env.names:
                        acc = fresh(f"{nd.name}_acc", "acc")
                        im = env.maps[iv].name if iv in env.maps else default_map
                        out_s.append(make_noop_convert(f"mut {acc}", im, env.names[iv]))
                        sub.names[cv], sub.refs[cv] = acc, False
                        copy_vid_meta(sub, cv, env, iv)
                        acc_by_ov[ov] = (acc, im)
                bstmts = emit_sub(body, sub)
                for cov, ov in zip(nd.carry_out, nd.outputs, strict=True):
                    if ov in acc_by_ov and cov in sub.names:
                        acc, im = acc_by_ov[ov]
                        if (cv_nm := sub.names[cov]) != acc:
                            cm = sub.maps[cov].name if cov in sub.maps else im
                            st = si.ConvertStmt(
                                bind=acc,
                                assign=True,
                                from_map=cm,
                                to_map=im,
                                transfer="Noop",
                                arg=cv_nm,
                            )
                            bstmts.append(st)
                        env.names[ov], env.refs[ov] = acc, False
                        copy_vid_meta(env, ov, sub, cov)
                bound = resolve_fold_bound(nd, fresh, params)
                out_s.append(
                    si.ForStmt(var=fresh(nd.name, "layer", unused=True), bound=bound, body=bstmts)
                )
            case BranchItem(node=nd, then_items=ti, else_items=ei):
                if nd.active_arm is not None:
                    out_s.extend(emit_sub(ti if nd.active_arm == 0 else ei, env))
                    continue
                t_env, e_env = env.copy(), env.copy()
                t_body, e_body = emit_sub(ti, t_env), emit_sub(ei, e_env) if ei else []
                a0_o = nd.arms[0].outputs if nd.arms else ()
                a1_o = nd.arms[1].outputs if len(nd.arms) > 1 else ()
                fb = next(iter(env.names.values()), "()")
                for idx, ov in enumerate(nd.outputs):
                    if used_vids and ov not in used_vids:
                        continue
                    v0 = a0_o[idx] if idx < len(a0_o) else -1
                    v1 = a1_o[idx] if idx < len(a1_o) else -1
                    t_nm, e_nm = t_env.names.get(v0), e_env.names.get(v1)
                    if t_nm is None and e_nm is None:
                        continue
                    if t_nm is not None and t_nm == e_nm:
                        env.names[ov], env.refs[ov] = t_nm, False
                        copy_vid_meta(env, ov, t_env, v0)
                        continue
                    init_a = env.names.get(v1) or env.names.get(v0) or fb
                    mp = t_env.maps.get(v0) or e_env.maps.get(v1) or env.maps.get(v0)
                    mn = mp.name if mp else default_map
                    bvar = fresh(f"{nd.name}_out", "branch_out")
                    out_s.append(make_noop_convert(f"mut {bvar}", mn, init_a))
                    t_body.append(make_noop_convert(bvar, mn, t_nm or init_a, assign=True))
                    e_body.append(make_noop_convert(bvar, mn, e_nm or init_a, assign=True))
                    env.names[ov], env.refs[ov] = bvar, False
                    if mp is not None:
                        env.maps[ov] = mp
                    if (sg := t_env.sigs.get(v0) or e_env.sigs.get(v1)) is not None:
                        env.sigs[ov] = sg
                if t_body or e_body:
                    cond = fresh(f"{nd.name}_cond", "cond")
                    params.append(si.ScheduleParam(name=cond, ty="bool"))
                    out_s.append(si.BranchStmt(cond=cond, then_body=t_body, else_body=e_body))
            case unreachable:
                assert_never(unreachable)
    return out_s
