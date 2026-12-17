"""Deterministic SSA-valid `Branch` composition shared by `partition` and `certify`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...ir.schedule import ir as sc
from ...ir.schedule.rewrites.common import IdPool
from ...result import Err, Result

__all__ = ["compose_branch"]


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
                    out.append(
                        st.model_copy(
                            update={"id": pool.fresh_op(), "args": nargs, "outs": tuple(nouts)}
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
    merges: list[sc.Merge] = []
    for t_o, e_o in zip(then_sched.outputs, else_sched.outputs, strict=True):
        m_out = pool.fresh_val(then_sched.values[t_o])
        merges.append(sc.Merge(then_val=t_o, else_val=e_env.get(e_o, e_o), out=m_out))
    branch = sc.Branch(
        axis=axis,
        threshold=threshold,
        inputs=then_sched.inputs,
        merges=tuple(merges),
        then_body=then_sched.body,
        else_body=else_body,
    )
    outs = tuple(m.out for m in merges)
    return then_sched.model_copy(
        update={"values": pool.values, "outputs": outs, "body": (branch,)}
    ).check()
