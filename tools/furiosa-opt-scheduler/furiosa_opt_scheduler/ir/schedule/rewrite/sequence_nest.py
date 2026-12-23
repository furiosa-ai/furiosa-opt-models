"""Axis 1 (`Sequence`) loop-nest rewrites: `Fission`, `Interchange`, and `Elide`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....result import Err, Ok, Result
from ..algebra import rewrite_stmts_result
from ..ir import (
    Branch,
    Carry,
    Count,
    Empty,
    End,
    Fold,
    Hbm,
    Idx,
    Loop,
    Op,
    Opaque,
    ScheduleIr,
    Start,
    Stmt,
    Val,
    ValId,
    Violation,
)
from .common import (
    IdPool,
    collect_defs,
    collect_ops,
    collect_uses,
    replace_loop_index,
    subst_vals,
)
from .fission_spill import apply_spill_fission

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
    pool = IdPool.of(ir)
    done, seen = False, 0
    ext_in = frozenset(ir.inputs)

    def split_fold(st: Fold) -> Result[tuple[Stmt, ...], Violation]:
        if rule.cut <= 0 or rule.cut >= len(st.body):
            return Err(Violation("Fission", f"cut {rule.cut} out of range"))
        p1, p2 = st.body[: rule.cut], st.body[rule.cut :]
        d1, u1 = collect_defs(p1), collect_uses(p1)
        d2, u2 = collect_defs(p2), collect_uses(p2)
        if d1 & u2:
            return apply_spill_fission(ir, st, rule.cut, pool)
        c1, c2 = list[Carry](), list[Carry]()
        for c in st.carries:
            in1 = c.param in u1 or c.result in d1
            in2 = c.param in u2 or c.result in d2
            if in1 and in2:
                return Err(Violation("Fission", f"carry ValId {c.param} crosses cut"))
            (c1 if in1 else c2).append(c)
        return Ok(
            (
                st.model_copy(update={"carries": tuple(c1), "body": p1}),
                st.model_copy(update={"carries": tuple(c2), "body": p2}),
            )
        )

    def walk_block(stmts: tuple[Stmt, ...]) -> Result[tuple[Stmt, ...], Violation]:
        nonlocal done, seen
        out: list[Stmt] = []
        for idx_st, st in enumerate(stmts):
            if not done and isinstance(st, Fold) and st.axis == rule.axis:
                idx, seen = seen, seen + 1
                if rule.index is None or idx == rule.index:
                    match split_fold(st):
                        case Err() as err:
                            return err
                        case Ok(repl):
                            done = True
                            f2 = repl[-1]
                            u1 = collect_uses(repl[:-1])
                            u2 = collect_uses((f2,))
                            kept: list[Stmt] = []
                            sunk: list[Stmt] = []
                            for j, prev in enumerate(out):
                                if (
                                    isinstance(prev, Op)
                                    and not prev.aliases
                                    and prev.outs
                                    and not any(
                                        isinstance(ir.values[v], Hbm | Opaque) for v in prev.outs
                                    )
                                    and all(
                                        a.val in ext_in for a in prev.args if isinstance(a, Val)
                                    )
                                    and (set(prev.outs) & u2)
                                    and not (set(prev.outs) & u1)
                                    and not (set(prev.outs) & collect_uses(tuple(out[j + 1 :])))
                                ):
                                    sunk.append(prev)
                                else:
                                    kept.append(prev)
                            out = [*kept, *repl[:-1], *sunk, f2]
                            out.extend(stmts[idx_st + 1 :])
                            return Ok(tuple(out))
            match st:
                case Fold(body=body):
                    match walk_block(body):
                        case Err() as err:
                            return err
                        case Ok(nb):
                            out.append(st.model_copy(update={"body": nb}))
                case Branch(then_body=tb, else_body=eb):
                    match walk_block(tb):
                        case Err() as err:
                            return err
                        case Ok(ntb):
                            match walk_block(eb):
                                case Err() as err:
                                    return err
                                case Ok(neb):
                                    out.append(
                                        st.model_copy(update={"then_body": ntb, "else_body": neb})
                                    )
                case _:
                    out.append(st)
        return Ok(tuple(out))

    match walk_block(ir.body):
        case Err() as err:
            return err
        case Ok(body):
            if not done:
                return Err(Violation("Fission", f"no Fold for axis {rule.axis!r}"))
            return Ok(ir.model_copy(update={"values": pool.values, "body": body}))


def apply_interchange(ir: ScheduleIr, rule: Interchange) -> Result[ScheduleIr, Violation]:
    """Swaps two perfectly nested parallel `Fold` loops without shifted dependencies."""
    if rule.outer == rule.inner:
        return Err(Violation("Interchange", "cannot swap identical axes"))
    done = False

    def has_shifted(stmts: tuple[Stmt, ...], loop_vars: frozenset[str]) -> bool:
        return any(
            isinstance(a, Idx)
            and isinstance(a.index, Loop)
            and a.index.var in loop_vars
            and a.index.off != 0
            for op in collect_ops(stmts)
            for a in op.args
        )

    def step(st: Stmt) -> Result[tuple[Stmt, ...] | None, Violation]:
        nonlocal done
        match st:
            case Fold(axis=o_ax, body=(Fold(axis=i_ax) as inn,)) if (
                not done and o_ax == rule.outer and i_ax == rule.inner
            ):
                if has_shifted(inn.body, frozenset({st.var, inn.var})):
                    return Err(Violation("Interchange", "shifted index blocks interchange"))
                if (st.carries or inn.carries) and (
                    len(st.carries) != len(inn.carries)
                    or any(
                        ci.init != co.param or co.result != ci.out
                        for co, ci in zip(st.carries, inn.carries, strict=True)
                    )
                ):
                    return Err(Violation("Interchange", "incompatible loop carries"))
                new_inner = st.model_copy(update={"carries": inn.carries, "body": inn.body})
                new_outer = inn.model_copy(update={"carries": st.carries, "body": (new_inner,)})
                done = True
                return Ok((new_outer,))
            case _:
                return Ok(None)

    match rewrite_stmts_result(ir.body, step):
        case Err() as err:
            return err
        case Ok(body):
            if not done:
                msg = f"no nested Fold ({rule.outer!r}, {rule.inner!r})"
                return Err(Violation("Interchange", msg))
            return Ok(ir.model_copy(update={"body": body}))


def apply_elide(
    ir: ScheduleIr, rule: Elide, bounds: PyMapping[str, int] | None = None
) -> Result[ScheduleIr, Violation]:
    """Elides a 1-trip `Fold(axis)` under `bounds` and rewires downstream carry outputs."""
    err, done, seen = list[Violation](), [False], [0]
    exit_subs: dict[ValId, ValId] = {}

    def trip_count(fold: Fold) -> int | None:
        if isinstance(fold.start, Count) or isinstance(fold.end, Count):
            return None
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
