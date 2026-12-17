"""Pure SSA cloning, structural layout comparison, and hardware capacity checks."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ....machine import Machine
from .. import layout as ly
from ..ir import (
    Arg,
    Branch,
    Carry,
    Empty,
    Fold,
    Merge,
    Op,
    Opaque,
    Scaled,
    Stmt,
    Val,
    ValId,
    ValueType,
    Violation,
)
from .common import IdPool

__all__ = ["check_capacity", "clone_stmts", "same_layout"]


def clone_stmts(
    stmts: tuple[Stmt, ...], pool: IdPool, subs: PyMapping[ValId, ValId]
) -> tuple[tuple[Stmt, ...], dict[ValId, ValId]]:
    """Clones `stmts` with fresh `OpId`s and `ValId`s, returning `(cloned, mapping)`."""
    env = dict(subs)
    out: list[Stmt] = []
    for st in stmts:
        match st:
            case Empty(out=vid):
                nv = pool.fresh_val(pool.values[vid])
                env[vid] = nv
                out.append(Empty(out=nv))
            case Op(args=args, outs=outs):
                nargs: tuple[Arg, ...] = tuple(
                    Val(val=env.get(a.val, a.val)) if isinstance(a, Val) else a for a in args
                )
                nouts: list[ValId] = []
                for vid in outs:
                    nv = pool.fresh_val(pool.values[vid])
                    env[vid] = nv
                    nouts.append(nv)
                out.append(
                    st.model_copy(
                        update={"id": pool.fresh_op(), "args": nargs, "outs": tuple(nouts)}
                    )
                )
            case Fold(carries=carries, body=body):
                inner_env = dict(env)
                params = [pool.fresh_val(pool.values[c.param]) for c in carries]
                for c, pv in zip(carries, params, strict=True):
                    inner_env[c.param] = pv
                nbody, inner_env = clone_stmts(body, pool, inner_env)
                ncarries: list[Carry] = []
                for c, pv in zip(carries, params, strict=True):
                    ov = pool.fresh_val(pool.values[c.out])
                    env[c.out] = ov
                    ncarries.append(
                        Carry(
                            init=env.get(c.init, c.init),
                            param=pv,
                            result=inner_env.get(c.result, c.result),
                            out=ov,
                        )
                    )
                out.append(st.model_copy(update={"carries": tuple(ncarries), "body": nbody}))
            case Branch(inputs=inps, merges=merges, then_body=tb, else_body=eb):
                ntb, t_env = clone_stmts(tb, pool, env)
                neb, e_env = clone_stmts(eb, pool, env)
                nmerges: list[Merge] = []
                for m in merges:
                    ov = pool.fresh_val(pool.values[m.out])
                    env[m.out] = ov
                    nmerges.append(
                        Merge(
                            then_val=t_env.get(m.then_val, m.then_val),
                            else_val=e_env.get(m.else_val, m.else_val),
                            out=ov,
                        )
                    )
                out.append(
                    st.model_copy(
                        update={
                            "inputs": tuple(env.get(v, v) for v in inps),
                            "merges": tuple(nmerges),
                            "then_body": ntb,
                            "else_body": neb,
                        }
                    )
                )
    return tuple(out), env


def same_layout(a: ValueType, b: ValueType) -> bool:
    """Returns `True` iff `a` and `b` have identical physical layout ignoring `.name`."""
    if isinstance(a, Scaled) and isinstance(b, Scaled):
        return same_layout(a.data, b.data) and same_layout(a.scale, b.scale)
    if isinstance(a, Opaque) and isinstance(b, Opaque):
        return a.rust_type == b.rust_type
    if isinstance(a, Scaled | Opaque) or isinstance(b, Scaled | Opaque):
        return False
    return a.model_copy(update={"name": ""}) == b.model_copy(update={"name": ""})


def check_capacity(
    val: ValueType,
    rule: str,
    target: Machine | None,
    bounds: PyMapping[str, int] | None = None,
) -> Violation | None:
    """Checks hardware memory capacity limits (`DM`, `TRF`, `VRF`) for `val` on `target`."""
    if target is None or isinstance(val, Opaque):
        return None
    sram = target.chip.cluster.pe.sram
    if isinstance(val, Scaled):
        if (err := check_capacity(val.data, rule, target, bounds)) is not None:
            return err
        if (err := check_capacity(val.scale, rule, target, bounds)) is not None:
            return err
        if (
            isinstance(val.data, ly.DmTensor)
            and isinstance(val.scale, ly.DmTensor)
            and (val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > target.chip.dm)
        ):
            return Violation(rule, f"{val.name} scaled DM exceeds chip capacity")
        return None
    if isinstance(val, ly.TrfTensor) and val.slice_size(bounds) > sram.trf:
        return Violation(rule, f"{val.name} TRF {val.slice_size(bounds)} > {sram.trf}")
    if isinstance(val, ly.VrfTensor) and val.slice_size(bounds) > sram.vrf_usable:
        return Violation(rule, f"{val.name} VRF {val.slice_size(bounds)} > {sram.vrf_usable}")
    if isinstance(val, ly.DmTensor) and (
        val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > target.chip.dm
    ):
        return Violation(rule, f"{val.name} DM exceeds chip capacity")
    return None
