"""Structured Fold/Branch block lifting preserving ForStmt and BranchStmt hierarchy."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from ...ir import program as ir
from . import schedule_ir as si
from .mapping_expr import LogicalTensorSig
from .module_groups import LiftedCall, build_node_calls, is_structural_fold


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
            body_items = build_lifted_items(
                nd.body, wfields, act_in, state_vids, prog_outs, in_r, in_p
            )
            rk = max(prod_rank.values(), default=-1) + 1
            for iv, cov, ov in zip(nd.init, nd.carry_out, nd.outputs, strict=True):
                prod_rank[ov] = rk
                prod_path[ov] = in_p.get(cov, in_p.get(iv, nd.name))
            if body_items:
                items.append(FoldItem(nd, body_items))
        elif isinstance(nd, ir.Branch) and any(
            has_structural_fold(arm.body, wfields) for arm in nd.arms if arm.active
        ):
            flush()
            arm_items: list[list[LiftedItem]] = []
            first_p: dict[int, str] = {}
            for arm in nd.arms:
                if arm.active:
                    ar, ap = dict(prod_rank), dict(prod_path)
                    arm_items.append(
                        build_lifted_items(arm.body, wfields, act_in, state_vids, prog_outs, ar, ap)
                    )
                    if not first_p:
                        first_p = ap
            rk = max(prod_rank.values(), default=-1) + 1
            for ov in nd.outputs:
                prod_rank[ov] = rk
                prod_path[ov] = first_p.get(ov, nd.name)
            if arm_items:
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
    act_in = frozenset(v for v in program.inputs if v not in wfields and v in entry_ins)
    if not act_in:
        act_in = frozenset(v for v in program.inputs if v not in wfields)
    state_vids = frozenset(v for v in program.inputs if v not in wfields and v not in act_in)
    prod_rank: dict[int, int] = {v: -1 for v in act_in}
    prod_path: dict[int, str] = {}
    return build_lifted_items(
        program.nodes,
        wfields,
        act_in,
        state_vids,
        frozenset(program.outputs),
        prod_rank,
        prod_path,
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


def emit_lifted_items(
    seq: Sequence[LiftedItem],
    env: LiftEnv,
    emit_call: Callable[[LiftedCall, LiftEnv], list[si.ScheduleStmt]],
    fresh: Callable[..., str],
    params: list[si.ScheduleParam],
) -> list[si.ScheduleStmt]:
    """Recursively emit RunStmt, ForStmt, and BranchStmt for lifted module blocks."""
    out_s: list[si.ScheduleStmt] = []
    for it in seq:
        match it:
            case CallItem(call=c):
                out_s.extend(emit_call(c, env))
            case FoldItem(node=nd, body=body):
                sub = env.copy()
                for iv, cv in zip(nd.init, nd.carry_in, strict=True):
                    if iv in sub.names:
                        sub.names[cv], sub.refs[cv] = sub.names[iv], sub.refs.get(iv, False)
                    if iv in sub.maps:
                        sub.maps[cv] = sub.maps[iv]
                    if iv in sub.sigs:
                        sub.sigs[cv] = sub.sigs[iv]
                bstmts = emit_lifted_items(body, sub, emit_call, fresh, params)
                out_s.append(
                    si.ForStmt(
                        var=fresh(nd.name, "layer", unused=True), bound=str(nd.count), body=bstmts
                    )
                )
                for iv, cov, ov in zip(nd.init, nd.carry_out, nd.outputs, strict=True):
                    if cov in sub.names or iv in sub.names:
                        env.names[ov] = sub.names[cov] if cov in sub.names else sub.names[iv]
                        env.refs[ov] = (
                            sub.refs.get(cov, False)
                            if cov in sub.names
                            else sub.refs.get(iv, False)
                        )
                    if cov in sub.maps or iv in sub.maps:
                        env.maps[ov] = sub.maps[cov] if cov in sub.maps else sub.maps[iv]
                    if cov in sub.sigs or iv in sub.sigs:
                        env.sigs[ov] = sub.sigs[cov] if cov in sub.sigs else sub.sigs[iv]
            case BranchItem(node=nd, then_items=ti, else_items=ei):
                t_body = emit_lifted_items(ti, env.copy(), emit_call, fresh, params)
                e_body = emit_lifted_items(ei, env.copy(), emit_call, fresh, params) if ei else []
                cond = fresh(f"{nd.name}_cond", "cond") if e_body else "true"
                if e_body:
                    params.append(si.ScheduleParam(name=cond, ty="bool"))
                out_s.append(si.BranchStmt(cond=cond, then_body=t_body, else_body=e_body))
            case unreachable:
                assert_never(unreachable)
    return out_s
