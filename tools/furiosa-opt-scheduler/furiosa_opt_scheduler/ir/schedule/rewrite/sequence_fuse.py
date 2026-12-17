"""Axis 1 (`Sequence`) fusion, statement reorder, and loop-invariant hoisting rewrites."""

from __future__ import annotations

from dataclasses import dataclass

from ....result import Err, Ok, Result
from .. import ir as sc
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
            match st:
                case sc.Fold(body=body):
                    out.append(st.model_copy(update={"body": walk(body)}))
                case sc.Branch(then_body=tb, else_body=eb):
                    out.append(st.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)}))
                case sc.Empty() | sc.Op():
                    out.append(st)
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
    done = [False]

    def permute_ops(stmts: tuple[sc.Stmt, ...]) -> tuple[sc.Stmt, ...] | None:
        by_id = {st.id: st for st in stmts if isinstance(st, sc.Op)}
        if set(by_id) != set(rule.order) or len(by_id) != len(rule.order):
            return None
        it = iter(tuple(by_id[oid] for oid in rule.order))
        done[0] = True
        return tuple(next(it) if isinstance(st, sc.Op) else st for st in stmts)

    def walk(stmts: tuple[sc.Stmt, ...]) -> tuple[sc.Stmt, ...]:
        if not rule.scope and not done[0] and (hit := permute_ops(stmts)) is not None:
            return hit
        out: list[sc.Stmt] = []
        for st in stmts:
            match st:
                case sc.Fold(axis=ax, body=body):
                    if (
                        not done[0]
                        and rule.scope
                        and ax == rule.scope
                        and (hit := permute_ops(body)) is not None
                    ):
                        out.append(st.model_copy(update={"body": hit}))
                        continue
                    out.append(st.model_copy(update={"body": walk(body)}))
                case sc.Branch(then_body=tb, else_body=eb):
                    out.append(st.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)}))
                case sc.Empty() | sc.Op():
                    out.append(st)
        return tuple(out)

    body = walk(ir.body)
    if not done[0]:
        return Err(sc.Violation("Reorder", f"scope {rule.scope!r} did not match order"))
    match ir.model_copy(update={"body": body}).check():
        case Ok(valid):
            return Ok(valid)
        case Err(v):
            return Err(sc.Violation("Reorder", v.reason))


def apply_hoist(ir: sc.ScheduleIr, rule: Hoist) -> Result[sc.ScheduleIr, sc.Violation]:
    """Hoists a loop-invariant `Op(id=op_id)` directly before its enclosing `Fold(axis)`."""
    err, done = list[sc.Violation](), [False]

    def walk(stmts: tuple[sc.Stmt, ...]) -> tuple[sc.Stmt, ...]:
        out: list[sc.Stmt] = []
        for st in stmts:
            match st:
                case sc.Fold(axis=ax, carries=carries, body=body) if (
                    not done[0] and ax == rule.axis
                ):
                    hit_i = next(
                        (
                            i
                            for i, x in enumerate(body)
                            if isinstance(x, sc.Op) and x.id == rule.op_id
                        ),
                        None,
                    )
                    if hit_i is None:
                        out.append(st.model_copy(update={"body": walk(body)}))
                        continue
                    target_op = body[hit_i]
                    assert isinstance(target_op, sc.Op)
                    rest = (*body[:hit_i], *body[hit_i + 1 :])
                    loop_local = collect_defs(rest) | {c.param for c in carries}
                    uses_idx = any(
                        isinstance(a, sc.Idx)
                        and isinstance(a.index, sc.Loop)
                        and a.index.var == st.var
                        for a in target_op.args
                    )
                    uses_local = any(
                        isinstance(a, sc.Val) and a.val in loop_local for a in target_op.args
                    )
                    if uses_idx or uses_local:
                        err.append(sc.Violation("Hoist", f"op:{rule.op_id} depends on loop {ax!r}"))
                        out.append(st)
                        continue
                    done[0] = True
                    out.extend((target_op, st.model_copy(update={"body": rest})))
                case sc.Fold(body=body):
                    out.append(st.model_copy(update={"body": walk(body)}))
                case sc.Branch(then_body=tb, else_body=eb):
                    out.append(st.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)}))
                case sc.Empty() | sc.Op():
                    out.append(st)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(sc.Violation("Hoist", f"op:{rule.op_id} not found in Fold {rule.axis!r}"))
    return Ok(ir.model_copy(update={"body": body}))
