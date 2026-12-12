"""Structured Fold/Branch block lifting preserving ForStmt and BranchStmt hierarchy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
                if p := in_p.get(cov) or in_p.get(iv):
                    prod_path[ov] = p
            if body_items:
                items.append(FoldItem(nd, body_items))
        elif isinstance(nd, ir.Branch) and nd.active_arm is not None:
            flush()
            arm = nd.arms[nd.active_arm]
            a_items = sub(arm.body, prod_rank, prod_path)
            rk = max(prod_rank.values(), default=-1) + 1
            for i, ov in enumerate(nd.outputs):
                av = arm.outputs[i] if i < len(arm.outputs) else ov
                prod_rank[ov] = prod_rank.get(av, rk)
                if p := prod_path.get(av):
                    prod_path[ov] = p
            if a_items or nd.outputs:
                items.append(
                    BranchItem(
                        nd,
                        a_items if nd.active_arm == 0 else (),
                        a_items if nd.active_arm != 0 else (),
                    )
                )
        elif isinstance(nd, ir.Branch):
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
                prod_rank[ov] = rk
                if p := first_p.get(ov):
                    prod_path[ov] = p
            if any(arm_items) or nd.outputs:
                ti = arm_items[0] if arm_items else ()
                ei = arm_items[1] if len(arm_items) > 1 else ()
                items.append(BranchItem(nd, ti, ei))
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
    for it in reversed(items):
        match it:
            case CallItem(call=c):
                out.update(c.in_vids)
            case FoldItem(node=nd, body=body):
                out.update(nd.init)
                out.update(nd.carry_out)
                collect_item_vids(body, out)
            case BranchItem(node=nd, then_items=ti, else_items=ei):
                arms = (
                    (nd.arms[nd.active_arm],)
                    if nd.active_arm is not None
                    else [a for a in nd.arms if a.active]
                )
                for idx, ov in enumerate(nd.outputs):
                    if ov in out:
                        out.update(a.outputs[idx] for a in arms if idx < len(a.outputs))
                collect_item_vids(ei, out)
                collect_item_vids(ti, out)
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
