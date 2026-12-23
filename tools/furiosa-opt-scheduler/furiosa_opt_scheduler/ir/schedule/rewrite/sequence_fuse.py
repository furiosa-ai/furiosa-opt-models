"""Axis 1 (`Sequence`) fusion, statement reorder, and loop-invariant hoisting rewrites."""

from __future__ import annotations

from dataclasses import dataclass

from ....result import Err, Ok, Result
from .. import ir as sc
from ..algebra import map_children, rewrite_stmts, rewrite_stmts_result
from .common import collect_defs, collect_ops, collect_uses, rename_loop_var, subst_vals

__all__ = ["Fuse", "Hoist", "Reorder", "apply_fuse", "apply_hoist", "apply_reorder"]


@dataclass(frozen=True, slots=True)
class Fuse:
    """Fuses two adjacent matching `Fold(axis)` loops into one `Fold`."""

    axis: str
    index: int = 0


@dataclass(frozen=True, slots=True)
class Reorder:
    """Permutes `Op` statements within `scope` (`""` for root or loop axis), preserving SSA."""

    scope: str
    order: tuple[sc.OpId, ...]
    ctrl_slot: tuple[tuple[sc.OpId, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Hoist:
    """Hoists a loop-invariant `Op(id=op_id)` out of `Fold(axis)`."""

    op_id: sc.OpId
    axis: str


def apply_fuse(ir: sc.ScheduleIr, rule: Fuse) -> Result[sc.ScheduleIr, sc.Violation]:
    """Fuses two adjacent parallel `Fold(axis)` loops with matching bounds and tile width."""
    err, done, seen = list[sc.Violation](), [False], [0]

    def has_shifted(fold: sc.Fold) -> bool:
        return any(
            isinstance(a, sc.Idx)
            and isinstance(a.index, sc.Loop)
            and a.index.var == fold.var
            and a.index.off != 0
            for op in collect_ops(fold.body)
            for a in op.args
        )

    def walk(stmts: tuple[sc.Stmt, ...]) -> tuple[sc.Stmt, ...]:
        out: list[sc.Stmt] = []
        i = 0
        while i < len(stmts):
            st = stmts[i]
            if (
                not done[0]
                and isinstance(st, sc.Fold)
                and i + 1 < len(stmts)
                and isinstance(nxt := stmts[i + 1], sc.Fold)
                and st.axis == rule.axis
                and nxt.axis == rule.axis
                and st.tile == nxt.tile
                and st.start == nxt.start
                and st.end == nxt.end
            ):
                idx, seen[0] = seen[0], seen[0] + 1
                if idx == rule.index:
                    if has_shifted(st) or has_shifted(nxt):
                        err.append(sc.Violation("Fuse", f"shifted index on axis {rule.axis!r}"))
                        out.append(st)
                        i += 1
                        continue
                    b_body = rename_loop_var(nxt.body, nxt.var, st.var)
                    a_outs = {c.out: c for c in st.carries}
                    b_inits = {c.init: c for c in nxt.carries}
                    tail_uses = collect_uses(stmts[i + 2 :]) | set(ir.outputs)
                    b_body_uses = collect_uses(b_body)
                    b_subs: dict[sc.ValId, sc.ValId] = {}
                    merged: list[sc.Carry] = []
                    for ca in st.carries:
                        if ca.out in b_inits:
                            if ca.out in tail_uses or ca.out in b_body_uses:
                                err.append(
                                    sc.Violation("Fuse", f"carry ValId {ca.out} escapes fuse")
                                )
                                break
                            cb = b_inits[ca.out]
                            b_subs[cb.param] = ca.result
                            merged.append(
                                sc.Carry(
                                    init=ca.init,
                                    param=ca.param,
                                    result=b_subs.get(cb.result, cb.result),
                                    out=cb.out,
                                )
                            )
                        elif ca.out in b_body_uses:
                            err.append(
                                sc.Violation("Fuse", f"non-tile-local use of ValId {ca.out}")
                            )
                            break
                        else:
                            merged.append(ca)
                    if err:
                        out.append(st)
                        i += 1
                        continue
                    for cb in nxt.carries:
                        if cb.init not in a_outs:
                            merged.append(
                                sc.Carry(
                                    init=cb.init,
                                    param=cb.param,
                                    result=b_subs.get(cb.result, cb.result),
                                    out=cb.out,
                                )
                            )
                    done[0] = True
                    fused = st.model_copy(
                        update={
                            "carries": tuple(merged),
                            "body": (*st.body, *subst_vals(b_body, b_subs)),
                        }
                    )
                    out.append(fused)
                    i += 2
                    continue
            out.append(map_children(st, walk))
            i += 1
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(sc.Violation("Fuse", f"no adjacent matching Fold pair for axis {rule.axis!r}"))
    return ir.model_copy(update={"body": body}).check()


def apply_reorder(ir: sc.ScheduleIr, rule: Reorder) -> Result[sc.ScheduleIr, sc.Violation]:
    """Permutes `Op` statements in `rule.scope`, refusing any SSA dependency inversion."""
    if len(set(rule.order)) != len(rule.order):
        return Err(sc.Violation("Reorder", "duplicate OpIds in order"))
    done = False

    slot_map = dict(rule.ctrl_slot)

    def permute_ops(
        stmts: tuple[sc.Stmt, ...],
    ) -> tuple[sc.Stmt, ...] | None:
        nonlocal done
        by_id = {st.id: st for st in stmts if isinstance(st, sc.Op)}
        if set(by_id) != set(rule.order) or len(by_id) != len(rule.order):
            return None
        empties = tuple(st for st in stmts if isinstance(st, sc.Empty))
        ctrls = [st for st in stmts if not isinstance(st, sc.Empty | sc.Op)]
        c_pos = [idx for idx, st in enumerate(stmts) if not isinstance(st, sc.Empty | sc.Op)]
        o_pos = {st.id: idx for idx, st in enumerate(stmts) if isinstance(st, sc.Op)}
        c_defs = [collect_defs((c,)) for c in ctrls]
        n_c = len(ctrls)
        op_slot: list[int] = []
        for oid in rule.order:
            op = by_id[oid]
            op_in = {a.val for a in op.args if isinstance(a, sc.Val)}
            min_ci = 0
            for j in range(n_c):
                if op_in & c_defs[j]:
                    min_ci = j + 1
            if oid in slot_map:
                op_slot.append(max(min_ci, min(n_c, slot_map[oid])))
            else:
                orig_ci = sum(1 for cp in c_pos if o_pos[oid] > cp)
                op_slot.append(max(min_ci, orig_ci))
        for i in range(len(op_slot) - 2, -1, -1):
            if op_slot[i] > op_slot[i + 1]:
                oid = rule.order[i]
                op = by_id[oid]
                op_in = {a.val for a in op.args if isinstance(a, sc.Val)}
                min_ci = 0
                for j in range(n_c):
                    if op_in & c_defs[j]:
                        min_ci = j + 1
                if op_slot[i + 1] >= min_ci:
                    op_slot[i] = op_slot[i + 1]
        out: list[sc.Stmt] = [*empties]
        ci = 0
        for pos_i, oid in enumerate(rule.order):
            op = by_id[oid]
            op_in = {a.val for a in op.args if isinstance(a, sc.Val)}
            tgt_ci = op_slot[pos_i]
            while ci < n_c and (
                any(op_in & c_defs[j] for j in range(ci, n_c)) or ci < tgt_ci
            ):
                out.append(ctrls[ci])
                ci += 1
            out.append(op)
        out.extend(ctrls[ci:])
        done = True
        return tuple(out)

    def step(st: sc.Stmt) -> tuple[sc.Stmt, ...] | None:
        if (
            not done
            and rule.scope
            and isinstance(st, sc.Fold)
            and st.axis == rule.scope
            and (hit := permute_ops(st.body)) is not None
        ):
            return (st.model_copy(update={"body": hit}),)
        return None

    body = (
        hit
        if not rule.scope and (hit := permute_ops(ir.body)) is not None
        else rewrite_stmts(ir.body, step)
    )
    if not done:
        return Err(sc.Violation("Reorder", f"scope {rule.scope!r} did not match order"))
    return ir.model_copy(update={"body": body}).check().map_err(
        lambda v: sc.Violation("Reorder", v.reason)
    )


def apply_hoist(ir: sc.ScheduleIr, rule: Hoist) -> Result[sc.ScheduleIr, sc.Violation]:
    """Hoists a loop-invariant `Op(id=op_id)` directly before its enclosing `Fold(axis)`."""
    done = False

    def step(st: sc.Stmt) -> Result[tuple[sc.Stmt, ...] | None, sc.Violation]:
        nonlocal done
        if not done and isinstance(st, sc.Fold) and st.axis == rule.axis:
            hit_i = next(
                (i for i, x in enumerate(st.body) if isinstance(x, sc.Op) and x.id == rule.op_id),
                None,
            )
            if hit_i is None:
                return Ok(None)
            target_op = st.body[hit_i]
            assert isinstance(target_op, sc.Op)
            rest = (*st.body[:hit_i], *st.body[hit_i + 1 :])
            loop_local = collect_defs(rest) | {c.param for c in st.carries}
            uses_idx = any(
                isinstance(a, sc.Idx) and isinstance(a.index, sc.Loop) and a.index.var == st.var
                for a in target_op.args
            )
            uses_local = any(
                isinstance(a, sc.Val) and a.val in loop_local for a in target_op.args
            )
            if uses_idx or uses_local:
                msg = f"{sc.op_tag(rule.op_id)} depends on loop {st.axis!r}"
                return Err(sc.Violation("Hoist", msg))
            done = True
            return Ok((target_op, st.model_copy(update={"body": rest})))
        return Ok(None)

    match rewrite_stmts_result(ir.body, step):
        case Err() as err:
            return err
        case Ok(body):
            if not done:
                msg = f"{sc.op_tag(rule.op_id)} not found in Fold {rule.axis!r}"
                return Err(sc.Violation("Hoist", msg))
            return Ok(ir.model_copy(update={"body": body}))
