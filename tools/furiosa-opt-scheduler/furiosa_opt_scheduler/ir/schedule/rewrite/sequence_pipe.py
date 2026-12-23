"""Axis 1 (`Sequence`) software pipelining (`Shift`) rewrite."""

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
from .common import IdPool, collect_defs, collect_uses, replace_loop_index, subst_vals

__all__ = ["Shift", "apply_shift"]


@dataclass(frozen=True, slots=True)
class Shift:
    """Software-pipelines shifted `Op`s in `Fold(axis)` via `1+n+1` prologue/epilogue peeling."""

    axis: str
    shifts: tuple[tuple[OpId, int], ...]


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
                        nbody = walk(body)
                        ncarries = tuple(
                            c.model_copy(update={"result": exit_subs.get(c.result, c.result)})
                            for c in carries
                        )
                        out.append(cur.model_copy(update={"carries": ncarries, "body": nbody}))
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
                            err.append(Violation("Shift", f"{op.tag} cannot be prologue-peeled"))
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
                    live_cross = collect_uses(unshifted) | {c.result for c in carries}
                    new_carries: list[Carry] = []
                    for op in shifted:
                        for vid in op.outs:
                            nxt_v = pool.fresh_val(pool.values[vid])
                            steady_out[vid] = nxt_v
                            if vid in live_cross:
                                ep_v = pool.fresh_val(pool.values[vid])
                                ep_in[vid] = ep_v
                                new_carries.append(
                                    Carry(init=pro_env[vid], param=vid, result=nxt_v, out=ep_v)
                                )
                    steady_sh: list[Stmt] = []
                    for op in shifted:
                        nargs: tuple[Arg, ...] = tuple(
                            Val(val=steady_out.get(a.val, a.val))
                            if isinstance(a, Val)
                            else Idx(
                                index=Loop(var=cur.var, stride=a.index.stride, off=a.index.off + 1)
                            )
                            if isinstance(a, Idx)
                            and isinstance(a.index, Loop)
                            and a.index.var == cur.var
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
                case Fold(carries=carries, body=body):
                    nbody = walk(body)
                    ncarries = tuple(
                        c.model_copy(update={"result": exit_subs.get(c.result, c.result)})
                        for c in carries
                    )
                    out.append(cur.model_copy(update={"carries": ncarries, "body": nbody}))
                case Branch(merges=merges, then_body=tb, else_body=eb):
                    ntb, neb = walk(tb), walk(eb)
                    nmerges = tuple(
                        m.model_copy(
                            update={
                                "then_val": exit_subs.get(m.then_val, m.then_val),
                                "else_val": exit_subs.get(m.else_val, m.else_val),
                            }
                        )
                        for m in merges
                    )
                    out.append(
                        cur.model_copy(
                            update={"merges": nmerges, "then_body": ntb, "else_body": neb}
                        )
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
