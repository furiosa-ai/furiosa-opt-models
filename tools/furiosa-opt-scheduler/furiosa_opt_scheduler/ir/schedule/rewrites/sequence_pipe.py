"""Axis 1 (`Sequence`) software pipelining (`Shift`) and runtime `CaseSplit` rewrites."""

from __future__ import annotations

from dataclasses import dataclass

from ....result import Err, Ok, Result
from ..ir import (
    Arg,
    Branch,
    Carry,
    Empty,
    End,
    Fold,
    Idx,
    Loop,
    Merge,
    Op,
    OpId,
    ScheduleIr,
    Start,
    Stmt,
    Val,
    ValId,
    Violation,
)
from .clone import clone_stmts
from .common import IdPool, collect_defs, replace_loop_index, subst_vals

__all__ = ["CaseSplit", "Shift", "apply_case_split", "apply_shift"]


@dataclass(frozen=True, slots=True)
class Shift:
    """Software-pipelines shifted `Op`s in `Fold(axis)` via `1+n+1` prologue/epilogue peeling."""

    axis: str
    shifts: tuple[tuple[OpId, int], ...]


@dataclass(frozen=True, slots=True)
class CaseSplit:
    """Wraps schedule body into a runtime `Branch(axis, threshold)` with cloned SSA arms."""

    axis: str
    threshold: int


def apply_shift(ir: ScheduleIr, rule: Shift) -> Result[ScheduleIr, Violation]:
    """Peels `1+n+1` prologue, carried steady loop, and epilogue for shifted `Op`s in `Fold`."""
    if any(off < 0 or off > 1 for _, off in rule.shifts):
        return Err(Violation("Shift", "shift offsets must be 0 or 1"))
    shifted_ids = frozenset(oid for oid, off in rule.shifts if off == 1)
    if not shifted_ids:
        return Ok(ir)
    pool = IdPool.of(ir)
    err, done = list[Violation](), [False]
    exit_subs: dict[ValId, ValId] = {}

    def walk(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            cur = subst_vals((st,), exit_subs)[0] if exit_subs else st
            match cur:
                case Fold(axis=ax, carries=carries, body=body) if not done[0] and ax == rule.axis:
                    body_ops = {x.id for x in body if isinstance(x, Op)}
                    if not (shifted_ids <= body_ops):
                        out.append(cur.model_copy(update={"body": walk(body)}))
                        continue
                    if not isinstance(cur.start, Start) or not isinstance(cur.end, End):
                        err.append(Violation("Shift", f"Fold {ax!r} needs Start..End bounds"))
                        out.append(cur)
                        continue
                    shifted = tuple(x for x in body if isinstance(x, Op) and x.id in shifted_ids)
                    unshifted = tuple(
                        x for x in body if not (isinstance(x, Op) and x.id in shifted_ids)
                    )
                    forbidden = collect_defs(unshifted) | {c.param for c in carries}
                    for op in shifted:
                        if op.aliases or any(
                            isinstance(a, Val) and a.val in forbidden for a in op.args
                        ):
                            err.append(Violation("Shift", f"op:{op.id} cannot be prologue-peeled"))
                            break
                    if err:
                        out.append(cur)
                        continue
                    s_off, e_off = cur.start.off, cur.end.off
                    pro_raw, pro_env = clone_stmts(shifted, pool, {})
                    pro = replace_loop_index(
                        pro_raw,
                        cur.var,
                        lambda lp, ax_n=ax, s0=s_off: Start(axis=ax_n, off=s0 + lp.off),
                    )
                    steady_out: dict[ValId, ValId] = {}
                    ep_in: dict[ValId, ValId] = {c.param: c.out for c in carries}
                    new_carries: list[Carry] = []
                    for op in shifted:
                        for vid in op.outs:
                            nxt_v = pool.fresh_val(pool.values[vid])
                            ep_v = pool.fresh_val(pool.values[vid])
                            steady_out[vid] = nxt_v
                            ep_in[vid] = ep_v
                            new_carries.append(
                                Carry(init=pro_env[vid], param=vid, result=nxt_v, out=ep_v)
                            )
                    steady_sh: list[Stmt] = []
                    for op in shifted:
                        nargs: tuple[Arg, ...] = tuple(
                            Val(val=steady_out.get(a.val, a.val))
                            if isinstance(a, Val)
                            else Idx(index=Loop(var=cur.var, off=a.index.off + 1))
                            if isinstance(a.index, Loop) and a.index.var == cur.var
                            else a
                            for a in op.args
                        )
                        nouts = tuple(steady_out[v] for v in op.outs)
                        steady_sh.append(op.model_copy(update={"args": nargs, "outs": nouts}))
                    steady_fold = cur.model_copy(
                        update={
                            "end": End(axis=ax, off=e_off - 1),
                            "carries": (*carries, *new_carries),
                            "body": (*unshifted, *steady_sh),
                        }
                    )
                    ep_raw, ep_env = clone_stmts(unshifted, pool, ep_in)
                    ep = replace_loop_index(
                        ep_raw,
                        cur.var,
                        lambda lp, ax_n=ax, e0=e_off: End(axis=ax_n, off=e0 - 1 + lp.off),
                    )
                    for c in carries:
                        exit_subs[c.out] = ep_env.get(c.result, c.out)
                    done[0] = True
                    out.extend((*pro, steady_fold, *ep))
                case Fold(body=body):
                    out.append(cur.model_copy(update={"body": walk(body)}))
                case Branch(then_body=tb, else_body=eb):
                    out.append(
                        cur.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)})
                    )
                case Empty() | Op():
                    out.append(cur)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Shift", f"no Fold {rule.axis!r} containing shifted ops"))
    new_outs = tuple(exit_subs.get(v, v) for v in ir.outputs)
    return ir.model_copy(update={"values": pool.values, "outputs": new_outs, "body": body}).check()


def apply_case_split(ir: ScheduleIr, rule: CaseSplit) -> Result[ScheduleIr, Violation]:
    """Wraps `ir.body` into a runtime `Branch(axis, threshold)` with fresh SSA `else_body`."""
    if rule.threshold < 0:
        return Err(Violation("CaseSplit", f"negative threshold {rule.threshold}"))
    pool = IdPool.of(ir)
    else_body, else_env = clone_stmts(ir.body, pool, {})
    merges: list[Merge] = []
    for out_v in ir.outputs:
        mv = pool.fresh_val(pool.values[out_v])
        merges.append(Merge(then_val=out_v, else_val=else_env.get(out_v, out_v), out=mv))
    br = Branch(
        axis=rule.axis,
        threshold=rule.threshold,
        inputs=ir.inputs,
        merges=tuple(merges),
        then_body=ir.body,
        else_body=else_body,
    )
    new_outs = tuple(m.out for m in merges)
    return ir.model_copy(update={"values": pool.values, "outputs": new_outs, "body": (br,)}).check()
