"""Pure SSA cloning and hardware capacity checks."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ....machine import Machine
from ....result import Err, Ok, Result
from ..algebra import iter_folds
from ..ir import (
    Arg,
    Branch,
    Carry,
    Count,
    Dm,
    Empty,
    Fold,
    Idx,
    Loop,
    LoopIndex,
    Merge,
    Op,
    Opaque,
    Scaled,
    ScheduleIr,
    Stmt,
    Trf,
    Val,
    ValId,
    ValueType,
    Violation,
    Vrf,
)
from .common import IdPool, collect_ops

__all__ = ["check_capacity", "clone_stmts", "rewire_transfer_args"]


def rewire_transfer_args(
    ir: ScheduleIr, prod_op: Op, new_src: ValId
) -> Result[tuple[Arg, ...], Violation]:
    """Rewires a 1-Val `Transfer` to `new_src`, preserving or validating every `Idx` argument."""
    old_src = next(a.val for a in prod_op.args if isinstance(a, Val))
    idx_args = tuple(a for a in prod_op.args if isinstance(a, Idx))
    if not idx_args:
        return Ok((Val(val=new_src),))
    fold_ax: dict[str, str] = {}
    fold_ops: dict[str, dict[ValId, Op]] = {}
    for f in iter_folds(ir.body):
        fold_ax[f.var] = f.axis
        prods = fold_ops.setdefault(f.var, {})
        for op in collect_ops(f.body):
            for ov in op.outs:
                prods[ov] = op

    def has_loop_witness(vid: ValId, var: str, off: int) -> bool:
        prods = fold_ops.get(var)
        if not prods:
            return False
        stack, seen = [vid], set[ValId]()
        matched = False
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if (src_op := prods.get(cur)) is None:
                continue
            for arg in src_op.args:
                if isinstance(arg, Idx) and isinstance(arg.index, Loop) and arg.index.var == var:
                    if arg.index.off != off:
                        return False
                    matched = True
                elif isinstance(arg, Val) and arg.val in prods:
                    stack.append(arg.val)
        return matched

    old_axes = ir.values[old_src].axis_sizes()
    new_axes = ir.values[new_src].axis_sizes()
    kept: list[Arg] = [Val(val=new_src)]
    for a in idx_args:
        if not isinstance(a.index, Loop) or (ax := fold_ax.get(a.index.var)) is None:
            return Err(Violation("Relayout", f"cannot rewire non-loop Idx on {prod_op.tag}"))
        old_has, new_has = ax in old_axes, ax in new_axes
        in_fold_prods = fold_ops.get(a.index.var, ())
        sliced_in_fold = (
            old_has
            and old_src not in in_fold_prods
            and (not new_has or new_axes[ax] < old_axes[ax])
            and has_loop_witness(new_src, a.index.var, a.index.off)
        )
        if sliced_in_fold:
            continue
        if old_has and new_has:
            kept.append(a)
            continue
        return Err(Violation("Relayout", f"mismatched Idx {a.index.var} for source {new_src}"))
    return Ok(tuple(kept))


def clone_stmts(
    stmts: tuple[Stmt, ...], pool: IdPool, subs: PyMapping[ValId, ValId]
) -> tuple[tuple[Stmt, ...], dict[ValId, ValId]]:
    """Clones `stmts` with fresh `OpId`s and `ValId`s, returning `(cloned, mapping)`."""

    def remap_idx(idx: LoopIndex, mapping: PyMapping[ValId, ValId]) -> LoopIndex:
        if isinstance(idx, Count):
            nv = mapping.get(idx.value, idx.value)
            return idx.model_copy(update={"value": nv}) if nv != idx.value else idx
        return idx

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
                    Val(val=env.get(a.val, a.val))
                    if isinstance(a, Val)
                    else Idx(index=remap_idx(a.index, env))
                    if isinstance(a, Idx)
                    else a
                    for a in args
                )
                nouts: list[ValId] = []
                for vid in outs:
                    nv = pool.fresh_val(pool.values[vid])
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
            case Fold(carries=carries, body=body):
                nstart, nend = remap_idx(st.start, env), remap_idx(st.end, env)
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
                out.append(
                    st.model_copy(
                        update={
                            "start": nstart,
                            "end": nend,
                            "carries": tuple(ncarries),
                            "body": nbody,
                        }
                    )
                )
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
            isinstance(val.data, Dm)
            and isinstance(val.scale, Dm)
            and (val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > target.chip.dm)
        ):
            return Violation(rule, "scaled DM exceeds chip capacity")
        return None
    if isinstance(val, Trf) and val.slice_size(bounds) > sram.trf:
        return Violation(rule, f"TRF {val.slice_size(bounds)} > {sram.trf}")
    if isinstance(val, Vrf) and val.slice_size(bounds) > sram.vrf_usable:
        return Violation(rule, f"VRF {val.slice_size(bounds)} > {sram.vrf_usable}")
    if isinstance(val, Dm) and (
        val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > target.chip.dm
    ):
        return Violation(rule, "DM exceeds chip capacity")
    return None
