"""Axis 1 (`Sequence`) loop-nest rewrites: `Fission`, `Interchange`, and `Elide`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....result import Err, Ok, Result
from ..ir import (
    Branch,
    Carry,
    Empty,
    End,
    Fold,
    Idx,
    Loop,
    Op,
    ScheduleIr,
    Start,
    Stmt,
    ValId,
    Violation,
)
from .common import collect_defs, collect_ops, collect_uses, replace_loop_index, subst_vals

__all__ = [
    "Elide",
    "Fission",
    "Interchange",
    "apply_elide",
    "apply_fission",
    "apply_interchange",
]


@dataclass(frozen=True, slots=True)
class Fission:
    """Splits a `Fold(axis)` body at statement index `cut` into two adjacent `Fold` loops."""

    axis: str
    cut: int
    index: int | None = None


@dataclass(frozen=True, slots=True)
class Interchange:
    """Swaps two perfectly nested parallel `Fold` loops (`outer` <-> `inner`)."""

    outer: str
    inner: str


@dataclass(frozen=True, slots=True)
class Elide:
    """Eliminates a 1-trip `Fold(axis)` by substituting carries and boundary indices."""

    axis: str
    index: int | None = None


def apply_fission(ir: ScheduleIr, rule: Fission) -> Result[ScheduleIr, Violation]:
    """Splits a `Fold(axis)` body at `rule.cut` into two adjacent `Fold` loops."""
    err, done, seen = list[Violation](), [False], [0]

    def walk(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            match st:
                case Fold(axis=ax, carries=carries, body=body) if not done[0] and ax == rule.axis:
                    idx, seen[0] = seen[0], seen[0] + 1
                    if rule.index is not None and idx != rule.index:
                        out.append(st.model_copy(update={"body": walk(body)}))
                        continue
                    if rule.cut <= 0 or rule.cut >= len(body):
                        err.append(Violation("Fission", f"cut {rule.cut} out of range"))
                        out.append(st)
                        continue
                    p1, p2 = body[: rule.cut], body[rule.cut :]
                    d1, u1 = collect_defs(p1), collect_uses(p1)
                    d2, u2 = collect_defs(p2), collect_uses(p2)
                    if d1 & u2:
                        err.append(Violation("Fission", "cross-cut local dependency"))
                        out.append(st)
                        continue
                    c1, c2 = list[Carry](), list[Carry]()
                    for c in carries:
                        in1 = c.param in u1 or c.result in d1
                        in2 = c.param in u2 or c.result in d2
                        if in1 and in2:
                            err.append(Violation("Fission", f"carry ValId {c.param} crosses cut"))
                            break
                        (c1 if in1 else c2).append(c)
                    if err:
                        out.append(st)
                        continue
                    done[0] = True
                    out.append(st.model_copy(update={"carries": tuple(c1), "body": p1}))
                    out.append(st.model_copy(update={"carries": tuple(c2), "body": p2}))
                case Fold(body=body):
                    out.append(st.model_copy(update={"body": walk(body)}))
                case Branch(then_body=tb, else_body=eb):
                    out.append(st.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)}))
                case Empty() | Op():
                    out.append(st)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Fission", f"no Fold for axis {rule.axis!r}"))
    return Ok(ir.model_copy(update={"body": body}))


def apply_interchange(ir: ScheduleIr, rule: Interchange) -> Result[ScheduleIr, Violation]:
    """Swaps two perfectly nested parallel `Fold` loops without shifted dependencies."""
    if rule.outer == rule.inner:
        return Err(Violation("Interchange", "cannot swap identical axes"))
    err, done = list[Violation](), [False]

    def has_shifted(stmts: tuple[Stmt, ...], loop_vars: frozenset[str]) -> bool:
        return any(
            isinstance(a, Idx)
            and isinstance(a.index, Loop)
            and a.index.var in loop_vars
            and a.index.off != 0
            for op in collect_ops(stmts)
            for a in op.args
        )

    def walk(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            match st:
                case Fold(axis=o_ax, body=(Fold(axis=i_ax) as inn,)) if (
                    not done[0] and o_ax == rule.outer and i_ax == rule.inner
                ):
                    if has_shifted(inn.body, frozenset({st.var, inn.var})):
                        err.append(Violation("Interchange", "shifted index blocks interchange"))
                        out.append(st)
                        continue
                    if (st.carries or inn.carries) and (
                        len(st.carries) != len(inn.carries)
                        or any(
                            ci.init != co.param or co.result != ci.out
                            for co, ci in zip(st.carries, inn.carries, strict=True)
                        )
                    ):
                        err.append(Violation("Interchange", "incompatible loop carries"))
                        out.append(st)
                        continue
                    new_inner = st.model_copy(update={"carries": inn.carries, "body": inn.body})
                    new_outer = inn.model_copy(update={"carries": st.carries, "body": (new_inner,)})
                    done[0] = True
                    out.append(new_outer)
                case Fold(body=body):
                    out.append(st.model_copy(update={"body": walk(body)}))
                case Branch(then_body=tb, else_body=eb):
                    out.append(st.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)}))
                case Empty() | Op():
                    out.append(st)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Interchange", f"no nested Fold ({rule.outer!r}, {rule.inner!r})"))
    return Ok(ir.model_copy(update={"body": body}))


def apply_elide(
    ir: ScheduleIr, rule: Elide, bounds: PyMapping[str, int] | None = None
) -> Result[ScheduleIr, Violation]:
    """Elides a 1-trip `Fold(axis)` under `bounds` and rewires downstream carry outputs."""
    err, done, seen = list[Violation](), [False], [0]
    exit_subs: dict[ValId, ValId] = {}

    def trip_count(fold: Fold) -> int | None:
        if bounds is None or fold.axis not in bounds:
            return None
        raw = (bounds[fold.axis] + fold.tile - 1) // fold.tile if fold.tile else bounds[fold.axis]
        s_off = fold.start.off if isinstance(fold.start, Start) else 0
        e_off = fold.end.off if isinstance(fold.end, End) else 0
        return raw + e_off - s_off

    def walk(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            cur = subst_vals((st,), exit_subs)[0] if exit_subs else st
            match cur:
                case Fold(axis=ax, carries=carries, body=body) if not done[0] and ax == rule.axis:
                    idx, seen[0] = seen[0], seen[0] + 1
                    if rule.index is not None and idx != rule.index:
                        nb = walk(body)
                        nc = tuple(
                            c.model_copy(update={"result": exit_subs.get(c.result, c.result)})
                            for c in carries
                        )
                        out.append(cur.model_copy(update={"carries": nc, "body": nb}))
                        continue
                    trips = trip_count(cur)
                    if trips != 1:
                        err.append(Violation("Elide", f"axis {ax!r} trips={trips} != 1"))
                        out.append(cur)
                        continue
                    s_off = cur.start.off if isinstance(cur.start, Start) else 0
                    p_subs = {c.param: c.init for c in carries}
                    inlined = replace_loop_index(
                        subst_vals(body, p_subs),
                        cur.var,
                        lambda lp, ax_n=ax, off0=s_off: Start(axis=ax_n, off=off0 + lp.off),
                    )
                    for c in carries:
                        exit_subs[c.out] = p_subs.get(c.result, c.result)
                    done[0] = True
                    out.extend(inlined)
                case Fold(body=body):
                    nb = walk(body)
                    nc = tuple(
                        c.model_copy(update={"result": exit_subs.get(c.result, c.result)})
                        for c in cur.carries
                    )
                    out.append(cur.model_copy(update={"carries": nc, "body": nb}))
                case Branch(then_body=tb, else_body=eb):
                    ntb, neb = walk(tb), walk(eb)
                    nm = tuple(
                        m.model_copy(
                            update={
                                "then_val": exit_subs.get(m.then_val, m.then_val),
                                "else_val": exit_subs.get(m.else_val, m.else_val),
                            }
                        )
                        for m in cur.merges
                    )
                    out.append(
                        cur.model_copy(update={"merges": nm, "then_body": ntb, "else_body": neb})
                    )
                case Empty() | Op():
                    out.append(cur)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Elide", f"no Fold for axis {rule.axis!r}"))
    new_outs = tuple(exit_subs.get(v, v) for v in ir.outputs)
    return Ok(ir.model_copy(update={"outputs": new_outs, "body": body}))
