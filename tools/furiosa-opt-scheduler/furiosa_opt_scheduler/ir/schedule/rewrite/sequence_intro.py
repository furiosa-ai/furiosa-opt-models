"""Automatic `Fold(axis, factor)` introduction over flat `Op` spans for `Tile`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ....machine import Machine
from ....result import Err, Result
from ...mapping import Modulo, Pair, Symbol
from ..algebra import iter_stmts
from ..ir import (
    AxisParam,
    Branch,
    Carry,
    Dm,
    Empty,
    End,
    Fold,
    Hbm,
    Idx,
    Loop,
    MappingParam,
    Op,
    Opaque,
    OpId,
    OpName,
    Param,
    Scaled,
    ScheduleIr,
    Start,
    Stmt,
    TensorParam,
    Trf,
    Val,
    ValId,
    ValueType,
    Violation,
    Vrf,
)  # fmt: skip
from ..method import ComputeUnit, DirectMethod, TdmaMethod
from .axis_sem import AxisRole, axis_extent, chunk_map, chunk_vt, op_axis_role
from .clone import check_capacity
from .common import IdPool, collect_defs, collect_uses, subst_vals

__all__ = ["introduce_fold"]


def introduce_fold(
    ir: ScheduleIr,
    axis: str,
    factor: int,
    span_ops: tuple[OpId, ...],
    check_ctx: tuple[Machine | None, PyMapping[str, int] | None] = (None, None),
) -> Result[ScheduleIr, Violation]:
    """Wraps a contiguous flat `Op` span in `Fold(axis, factor)` with `Zero`+`Add` reductions."""
    target, bounds = check_ctx
    full_size = axis_extent(ir, axis)
    if full_size <= 0 or full_size % factor != 0:
        return Err(Violation("Tile", f"axis {axis!r} extent {full_size} not divisible by {factor}"))
    want = frozenset(span_ops)
    pool = IdPool.of(ir)
    used_vars = {st.var for st in iter_stmts(ir.body) if isinstance(st, Fold)}
    var = next(v for v in ("k", "k1", "k2", "k3", "r0", "r1") if v not in used_vars)
    done, err = [False], list[Violation]()

    def rescale_param(p: Param) -> Param:
        match p:
            case AxisParam(axis=ax) if ax.symbol == axis:
                return AxisParam(axis=ax.model_copy(update={"size": factor}))
            case MappingParam(mapping=m):
                nm = chunk_map(m, axis, full_size, factor)
                return p if nm == m else MappingParam(mapping=nm)
            case TensorParam(tensor=t) if not isinstance(t, Hbm | Opaque):
                nt = chunk_vt(t, axis, full_size, factor)
                return p if nt == t else TensorParam(tensor=nt)
            case _:
                return p

    def walk(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        if done[0]:
            return stmts
        idxs = [i for i, st in enumerate(stmts) if isinstance(st, Op) and st.id in want]
        if idxs:
            if len(idxs) != len(want) or idxs != list(range(idxs[0], idxs[-1] + 1)):
                err.append(Violation("Tile", f"span {span_ops} is not contiguous in one block"))
                return stmts
            lo, hi = idxs[0], idxs[-1] + 1
            seg = tuple(s for s in stmts[lo:hi] if isinstance(s, Op))
            if any(op.aliases for op in seg):
                err.append(Violation("Tile", "cannot tile span containing aliasing ops"))
                return stmts
            for op in seg:
                if op_axis_role(op, ir, axis) in (AxisRole.NONE, AxisRole.REDUCE):
                    msg = f"{op.tag} is not parallel/sum-reducible on {axis}"
                    err.append(Violation("Tile", msg))
                    return stmts
            seg_defs = collect_defs(seg)
            after_uses = collect_uses(stmts[hi:]) | frozenset(ir.outputs)
            out_vids = tuple(v for op in seg for v in op.outs if v in after_uses)
            prod_by = {v: op for op in seg for v in op.outs}
            for ov in out_vids:
                is_sum = op_axis_role(prod_by[ov], ir, axis) == AxisRole.SUM_REDUCE
                if axis in ir.values[ov].axes() or not is_sum:
                    err.append(Violation("Tile", f"escaped ValId {ov} is not a SumReduce output"))
                    return stmts
            sliced_in = tuple(
                dict.fromkeys(
                    a.val for op in seg for a in op.args
                    if isinstance(a, Val) and a.val not in seg_defs
                    and axis in ir.values[a.val].axes()
                )
            )  # fmt: skip
            t_bounds = {**(bounds or {}), axis: factor}
            el_mods: list[int] = []
            for sv in sliced_in:
                sv_val = pool.values[sv]
                dm = sv_val.data if isinstance(sv_val, Scaled) else sv_val
                if (
                    isinstance(dm, Dm)
                    and isinstance(el := chunk_map(dm.element, axis, full_size, factor), Pair)
                    and isinstance(el.right, Modulo)
                    and isinstance(el.right.inner, Symbol)
                    and el.right.inner.symbol == axis
                ):
                    el_mods.append(el.right.modulo)
            split_blk, f_bounds = min(el_mods, default=0), {**(bounds or {}), axis: full_size}

            def sl_cnt(vt: ValueType, b: PyMapping[str, int]) -> int:
                d = vt.data if isinstance(vt, Scaled) else vt
                return d.slice.allocated(b) if isinstance(d, Dm | Trf | Vrf) else 0

            in_subs, slice_ops = dict[ValId, ValId](), list[Stmt]()
            for sv in sliced_in:
                sv_t = pool.values[sv]
                chunk_t = chunk_vt(sv_t, axis, full_size, factor, split_blk)
                if sl_cnt(chunk_t, t_bounds) != sl_cnt(sv_t, f_bounds):
                    err.append(Violation("Tile", f"chunking {axis!r} changes slice count on v{sv}"))
                    return stmts
                if (bad := check_capacity(chunk_t, "Tile", target, t_bounds)) is not None:
                    err.append(bad)
                    return stmts
                cv = pool.fresh_val(chunk_t)
                in_subs[sv] = cv
                meth = TdmaMethod() if isinstance(sv_t, Hbm) else DirectMethod(tu=ComputeUnit.SUB)
                slice_ops.append(
                    Op(
                        id=pool.fresh_op(), op=OpName.TRANSFER,
                        params=(TensorParam(tensor=chunk_t),), method=meth,
                        args=(Val(val=sv), Idx(index=Loop(var=var))), outs=(cv,),
                    )
                )  # fmt: skip
            for dv in seg_defs:
                cur_t = pool.values[dv]
                if not isinstance(cur_t, Hbm | Opaque):
                    blk = -1 if isinstance(cur_t, Dm) else 0
                    upd_t = chunk_vt(cur_t, axis, full_size, factor, blk)
                    if (
                        upd_t != cur_t
                        and (bad := check_capacity(upd_t, "Tile", target, t_bounds)) is not None
                    ):
                        err.append(bad)
                        return stmts
                    pool.values[dv] = upd_t
            pre_ops: list[Stmt] = []
            carries: list[Carry] = []
            post_ops: list[Stmt] = []
            out_remap: dict[ValId, ValId] = {}
            for ov in out_vids:
                ov_t = pool.values[ov]
                z_v, acc_v = pool.fresh_val(ov_t), pool.fresh_val(ov_t)
                part_v, sum_v = pool.fresh_val(ov_t), pool.fresh_val(ov_t)
                carry_v = pool.fresh_val(ov_t)
                pre_ops.append(
                    Op(
                        id=pool.fresh_op(),
                        op=OpName.ZERO,
                        params=(TensorParam(tensor=ov_t),),
                        method=DirectMethod(tu=ComputeUnit.SUB),
                        args=(),
                        outs=(z_v,),
                    )
                )
                carries.append(Carry(init=z_v, param=acc_v, result=carry_v, out=ov))
                out_remap[ov] = part_v
                post_ops.append(
                    Op(
                        id=pool.fresh_op(),
                        op=OpName.ADD,
                        params=(),
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=acc_v), Val(val=part_v)),
                        outs=(sum_v,),
                    )
                )
                post_ops.append(
                    Op(
                        id=pool.fresh_op(),
                        op=OpName.TRANSFER,
                        params=(TensorParam(tensor=ov_t),),
                        method=TdmaMethod(),
                        args=(Val(val=sum_v),),
                        outs=(carry_v,),
                    )
                )
            direct_rf: list[Stmt] = []
            for op in seg:
                np = tuple(rescale_param(p) for p in op.params)
                no = tuple(out_remap.get(v, v) for v in op.outs)
                if (
                    op.is_transfer
                    and len(op.args) == 1
                    and isinstance(op.args[0], Val)
                    and op.args[0].val in in_subs
                    and op.outs
                    and isinstance(pool.values[op.outs[0]], Trf | Vrf)
                ):
                    na = (op.args[0], Idx(index=Loop(var=var)))
                    direct_rf.append(op.model_copy(update={"params": np, "outs": no, "args": na}))
                else:
                    cp = op.model_copy(update={"params": np, "outs": no})
                    direct_rf.append(subst_vals((cp,), in_subs)[0] if in_subs else cp)
            rewired = tuple(direct_rf)
            fold = Fold(
                axis=axis,
                tile=factor,
                start=Start(axis=axis),
                end=End(axis=axis),
                var=var,
                carries=tuple(carries),
                body=(*slice_ops, *rewired, *post_ops),
            )
            done[0] = True
            return (*stmts[:lo], *pre_ops, fold, *stmts[hi:])
        out: list[Stmt] = []
        for st in stmts:
            match st:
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
        return Err(Violation("Tile", f"span {span_ops} not found in ScheduleIr"))
    return ir.model_copy(update={"values": pool.values, "body": body}).check()
