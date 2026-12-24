"""Deterministic SSA-valid `Branch` composition shared by `partition` and `certify`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ..ir.schedule import ir as sc
from ..ir.schedule.rewrite.common import IdPool
from ..result import Err, Result

__all__ = ["compose_branch", "moved_finals"]


def moved_finals(
    stmts: tuple[sc.Stmt, ...], inputs: tuple[sc.ValId, ...]
) -> tuple[set[sc.ValId], dict[sc.ValId, sc.ValId]]:
    """Tracks inputs moved by `Fold.carries`, `Op.aliases`, or nested `Branch` to final `ValId`."""
    cur = {v: v for v in inputs}
    rev = {v: v for v in inputs}
    moved: set[sc.ValId] = set()

    def advance(src: sc.ValId, dst: sc.ValId) -> None:
        if (root := rev.get(src)) is not None:
            moved.add(root)
            cur[root] = dst
            rev[dst] = root

    for st in stmts:
        match st:
            case sc.Empty():
                pass
            case sc.Op(args=args, outs=outs, aliases=aliases):
                for ai, oi in aliases:
                    arg = args[ai]
                    if isinstance(arg, sc.Val):
                        advance(arg.val, outs[oi])
            case sc.Fold(carries=carries):
                for c in carries:
                    advance(c.init, c.out)
            case sc.Branch(inputs=b_inps, merges=b_ms):
                for bi, bm in zip(b_inps, b_ms, strict=False):
                    advance(bi, bm.out)
    return moved, cur


def compose_branch(
    axis: str,
    threshold: int,
    then_sched: sc.ScheduleIr,
    else_sched: sc.ScheduleIr,
) -> Result[sc.ScheduleIr, sc.Violation]:
    """Deterministically composes two regime `ScheduleIr`s under one `Branch` with fresh SSA IDs."""
    if then_sched.family != else_sched.family or then_sched.chips != else_sched.chips:
        return Err(sc.Violation("Branch", "mismatched family or chips across branch arms"))
    if then_sched.inputs != else_sched.inputs:
        return Err(sc.Violation("Branch", "mismatched inputs across branch arms"))
    if len(then_sched.outputs) != len(else_sched.outputs):
        return Err(sc.Violation("Branch", "mismatched output arity across branch arms"))
    for vid in then_sched.inputs:
        if then_sched.values.get(vid) != else_sched.values.get(vid):
            return Err(sc.Violation("Branch", f"input ValId {vid} type mismatch across arms"))
    for t_o, e_o in zip(then_sched.outputs, else_sched.outputs, strict=True):
        if then_sched.values.get(t_o) != else_sched.values.get(e_o):
            return Err(sc.Violation("Branch", "output ValueType mismatch across branch arms"))

    pool = IdPool.of(then_sched)
    else_vals = else_sched.values

    def clone_else(
        stmts: tuple[sc.Stmt, ...], subs: PyMapping[sc.ValId, sc.ValId]
    ) -> tuple[tuple[sc.Stmt, ...], dict[sc.ValId, sc.ValId]]:
        env = dict(subs)
        out: list[sc.Stmt] = []
        for st in stmts:
            match st:
                case sc.Empty(out=vid):
                    nv = pool.fresh_val(else_vals[vid])
                    env[vid] = nv
                    out.append(sc.Empty(out=nv))
                case sc.Op(args=args, outs=outs):
                    nargs: tuple[sc.Arg, ...] = tuple(
                        sc.Val(val=env.get(a.val, a.val)) if isinstance(a, sc.Val) else a
                        for a in args
                    )
                    nouts: list[sc.ValId] = []
                    for vid in outs:
                        nv = pool.fresh_val(else_vals[vid])
                        env[vid] = nv
                        nouts.append(nv)
                    orig = st.origin if st.origin is not None else st.id
                    out.append(
                        st.model_copy(
                            update={
                                "id": pool.fresh_op(),
                                "origin": orig,
                                "args": nargs,
                                "outs": tuple(nouts),
                            }
                        )
                    )
                case sc.Fold(carries=carries, body=body):
                    inner_env = dict(env)
                    params = [pool.fresh_val(else_vals[c.param]) for c in carries]
                    for c, pv in zip(carries, params, strict=True):
                        inner_env[c.param] = pv
                    nbody, inner_env = clone_else(body, inner_env)
                    ncarries: list[sc.Carry] = []
                    for c, pv in zip(carries, params, strict=True):
                        ov = pool.fresh_val(else_vals[c.out])
                        env[c.out] = ov
                        ncarries.append(
                            sc.Carry(
                                init=env.get(c.init, c.init),
                                param=pv,
                                result=inner_env.get(c.result, c.result),
                                out=ov,
                            )
                        )
                    out.append(st.model_copy(update={"carries": tuple(ncarries), "body": nbody}))
                case sc.Branch(inputs=inps, merges=ms, then_body=tb, else_body=eb):
                    ntb, t_env = clone_else(tb, env)
                    neb, e_env = clone_else(eb, env)
                    nms: list[sc.Merge] = []
                    for m in ms:
                        ov = pool.fresh_val(else_vals[m.out])
                        env[m.out] = ov
                        nms.append(
                            sc.Merge(
                                then_val=t_env.get(m.then_val, m.then_val),
                                else_val=e_env.get(m.else_val, m.else_val),
                                out=ov,
                            )
                        )
                    out.append(
                        st.model_copy(
                            update={
                                "inputs": tuple(env.get(v, v) for v in inps),
                                "merges": tuple(nms),
                                "then_body": ntb,
                                "else_body": neb,
                            }
                        )
                    )
        return tuple(out), env

    else_body, e_env = clone_else(else_sched.body, {v: v for v in else_sched.inputs})
    t_moved, t_cur = moved_finals(then_sched.body, then_sched.inputs)
    e_moved, e_cur = moved_finals(else_body, then_sched.inputs)
    moved_inps = tuple(v for v in then_sched.inputs if v in (t_moved | e_moved))

    merges: list[sc.Merge] = []
    pair_out: dict[tuple[sc.ValId, sc.ValId], sc.ValId] = {}
    for inp in moved_inps:
        tv, ev = t_cur[inp], e_cur[inp]
        if pool.values[tv] != pool.values[ev]:
            return Err(sc.Violation("Branch", f"moved input ValId {inp} type mismatch across arms"))
        m_out = pool.fresh_val(pool.values[tv])
        merges.append(sc.Merge(then_val=tv, else_val=ev, out=m_out))
        pair_out[(tv, ev)] = m_out

    outs: list[sc.ValId] = []
    for t_o, e_o in zip(then_sched.outputs, else_sched.outputs, strict=True):
        ev = e_env.get(e_o, e_o)
        if (existing := pair_out.get((t_o, ev))) is not None:
            outs.append(existing)
        else:
            m_out = pool.fresh_val(then_sched.values[t_o])
            merges.append(sc.Merge(then_val=t_o, else_val=ev, out=m_out))
            outs.append(m_out)

    branch = sc.Branch(
        axis=axis,
        threshold=threshold,
        inputs=moved_inps,
        merges=tuple(merges),
        then_body=then_sched.body,
        else_body=else_body,
    )
    return then_sched.model_copy(
        update={"values": pool.values, "outputs": tuple(outs), "body": (branch,)}
    ).check()
