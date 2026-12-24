"""Shared pure SSA traversal, ID allocation, and substitution utilities for rewrites."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..algebra import iter_ops, iter_stmts, map_children
from ..ir import (
    Arg,
    Branch,
    Carry,
    Count,
    Empty,
    Fold,
    Idx,
    Loop,
    LoopIndex,
    Merge,
    Op,
    OpId,
    ScheduleIr,
    Stmt,
    Val,
    ValId,
    ValueType,
)

__all__ = [
    "IdPool",
    "collect_defs",
    "collect_ops",
    "collect_uses",
    "next_op_id",
    "next_val_id",
    "rename_loop_var",
    "replace_loop_index",
    "subst_vals",
]


@dataclass(slots=True)
class IdPool:
    """Mutable allocator local to one pure rewrite pass producing fresh `ValId` and `OpId`s."""

    values: dict[ValId, ValueType]
    next_val: int
    next_op: int

    @classmethod
    def of(cls, ir: ScheduleIr) -> IdPool:
        return cls(dict(ir.values), int(next_val_id(ir)), int(next_op_id(ir)))

    def fresh_val(self, template: ValueType) -> ValId:
        vid = ValId(self.next_val)
        self.next_val += 1
        self.values[vid] = template
        return vid

    def fresh_op(self) -> OpId:
        oid = OpId(self.next_op)
        self.next_op += 1
        return oid


def next_val_id(ir: ScheduleIr) -> ValId:
    """Returns the smallest unused non-negative `ValId` above all keys in `ir.values`."""
    return ValId(max(ir.values, default=-1) + 1)


def next_op_id(ir: ScheduleIr) -> OpId:
    """Returns the smallest unused non-negative `OpId` above all `Op`s in `ir.body`."""
    ops = collect_ops(ir.body)
    return OpId(max((op.id for op in ops), default=-1) + 1)


def collect_ops(stmts: tuple[Stmt, ...]) -> tuple[Op, ...]:
    """Collects all `Op` nodes in pre-order across `stmts`."""
    return tuple(iter_ops(stmts))


def collect_defs(stmts: tuple[Stmt, ...]) -> set[ValId]:
    """Collects every `ValId` defined inside `stmts`."""
    defs: set[ValId] = set()
    for st in iter_stmts(stmts):
        match st:
            case Empty(out=out):
                defs.add(out)
            case Op(outs=outs):
                defs.update(outs)
            case Fold(carries=carries):
                defs.update(v for c in carries for v in (c.param, c.out))
            case Branch(merges=merges):
                defs.update(m.out for m in merges)
    return defs


def collect_uses(stmts: tuple[Stmt, ...]) -> set[ValId]:
    """Collects every `ValId` read inside `stmts`."""
    uses: set[ValId] = set()
    for st in iter_stmts(stmts):
        match st:
            case Empty():
                pass
            case Op(args=args):
                for a in args:
                    if isinstance(a, Val):
                        uses.add(a.val)
                    elif isinstance(a, Idx) and isinstance(a.index, Count):
                        uses.add(a.index.value)
            case Fold(start=start, end=end, carries=carries):
                uses.update(v for c in carries for v in (c.init, c.result))
                for bnd in (start, end):
                    if isinstance(bnd, Count):
                        uses.add(bnd.value)
            case Branch(inputs=inps, merges=merges):
                uses.update(inps)
                uses.update(v for m in merges for v in (m.then_val, m.else_val))
    return uses


def subst_vals(stmts: tuple[Stmt, ...], subs: PyMapping[ValId, ValId]) -> tuple[Stmt, ...]:
    """Substitutes read `ValId` references in `stmts` using `subs`, respecting shadowing."""
    if not subs:
        return stmts
    out: list[Stmt] = []
    for st in stmts:
        match st:
            case Empty():
                out.append(st)
            case Op(args=args):
                nargs: tuple[Arg, ...] = tuple(
                    Val(val=subs.get(a.val, a.val))
                    if isinstance(a, Val)
                    else Idx(
                        index=a.index.model_copy(
                            update={"value": subs.get(a.index.value, a.index.value)}
                        )
                    )
                    if isinstance(a, Idx) and isinstance(a.index, Count)
                    else a
                    for a in args
                )
                out.append(st.model_copy(update={"args": nargs}))
            case Fold(start=start, end=end, carries=carries, body=body):
                shadow = frozenset(c.param for c in carries)
                inner = {k: v for k, v in subs.items() if k not in shadow}
                ns = (
                    start.model_copy(update={"value": subs.get(start.value, start.value)})
                    if isinstance(start, Count)
                    else start
                )
                ne = (
                    end.model_copy(update={"value": subs.get(end.value, end.value)})
                    if isinstance(end, Count)
                    else end
                )
                nc = tuple(
                    Carry(
                        init=subs.get(c.init, c.init),
                        param=c.param,
                        result=inner.get(c.result, c.result),
                        out=c.out,
                    )
                    for c in carries
                )
                out.append(
                    st.model_copy(
                        update={
                            "start": ns,
                            "end": ne,
                            "carries": nc,
                            "body": subst_vals(body, inner),
                        }
                    )
                )
            case Branch(inputs=inps, merges=merges, then_body=tb, else_body=eb):
                ni = tuple(subs.get(v, v) for v in inps)
                nm = tuple(
                    Merge(
                        then_val=subs.get(m.then_val, m.then_val),
                        else_val=subs.get(m.else_val, m.else_val),
                        out=m.out,
                    )
                    for m in merges
                )
                out.append(
                    st.model_copy(
                        update={
                            "inputs": ni,
                            "merges": nm,
                            "then_body": subst_vals(tb, subs),
                            "else_body": subst_vals(eb, subs),
                        }
                    )
                )
    return tuple(out)


def replace_loop_index(
    stmts: tuple[Stmt, ...], var: str, fn: Callable[[Loop], LoopIndex]
) -> tuple[Stmt, ...]:
    """Rewrites every unshadowed `Loop(var=var, ...)` index inside `stmts` via `fn`."""
    out: list[Stmt] = []
    for st in stmts:
        match st:
            case Empty():
                out.append(st)
            case Op(args=args):
                nargs: tuple[Arg, ...] = tuple(
                    Idx(index=fn(a.index))
                    if isinstance(a, Idx) and isinstance(a.index, Loop) and a.index.var == var
                    else a
                    for a in args
                )
                out.append(st.model_copy(update={"args": nargs}))
            case Fold(var=fvar, start=start, end=end, body=body):
                ns = fn(start) if isinstance(start, Loop) and start.var == var else start
                ne = fn(end) if isinstance(end, Loop) and end.var == var else end
                nb = body if fvar == var else replace_loop_index(body, var, fn)
                out.append(st.model_copy(update={"start": ns, "end": ne, "body": nb}))
            case Branch():
                out.append(map_children(st, lambda blk: replace_loop_index(blk, var, fn)))
    return tuple(out)


def rename_loop_var(stmts: tuple[Stmt, ...], old: str, new: str) -> tuple[Stmt, ...]:
    """Renames unshadowed `Loop(var=old)` occurrences to `Loop(var=new)` across `stmts`."""
    if old == new:
        return stmts
    return replace_loop_index(stmts, old, lambda idx: Loop(var=new, off=idx.off))
