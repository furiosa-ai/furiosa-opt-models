"""Axis 2 (`Tensor`) pure monadic rewrites: `Relayout`, `InsertTransfer`, `RemoveTransfer`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....machine import Machine
from ....result import Err, Ok, Result
from .. import ir as sc
from ..algebra import iter_ops, rewrite_stmts
from ..method import DirectMethod, ExecMethod, SwitchMethod, TdmaMethod
from .clone import check_capacity, rewire_transfer_args
from .common import collect_uses, next_op_id, subst_vals

__all__ = ["InsertTransfer", "Relayout", "RemoveTransfer", "TensorRewrite", "apply_tensor"]

BlockPath = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class Relayout:
    """Rewrites the `ValueType` of `val`, optionally rewiring a 1-value `Transfer` source."""

    val: sc.ValId
    layout: sc.ValueType
    source: sc.ValId | None = None


@dataclass(frozen=True, slots=True)
class InsertTransfer:
    """Inserts a unified `Transfer` op from `producer` into fresh `val` for `consumers`."""

    producer: sc.ValId
    consumers: tuple[sc.OpId, ...]
    val: sc.ValId
    layout: sc.ValueType
    method: ExecMethod


@dataclass(frozen=True, slots=True)
class RemoveTransfer:
    """Elides a matching-layout `Transfer` op and rewires all downstream uses to its source."""

    op_id: sc.OpId


TensorRewrite = Relayout | InsertTransfer | RemoveTransfer


def apply_tensor(
    ir: sc.ScheduleIr,
    rule: TensorRewrite,
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[sc.ScheduleIr, sc.Violation]:
    """Applies one Axis-2 `TensorRewrite` to `ir`, enforcing hardware capacity and SSA dominance."""

    def locate(
        target_val: sc.ValId, want_ops: frozenset[sc.OpId]
    ) -> tuple[list[tuple[BlockPath, int]], dict[sc.OpId, tuple[BlockPath, int, sc.Op]]]:
        p_loc: list[tuple[BlockPath, int]] = [((), -1)] if target_val in ir.inputs else []
        c_locs: dict[sc.OpId, tuple[BlockPath, int, sc.Op]] = {}

        def scan(stmts: tuple[sc.Stmt, ...], path: BlockPath) -> None:
            for i, st in enumerate(stmts):
                match st:
                    case sc.Empty(out=out):
                        if out == target_val:
                            p_loc.append((path, i))
                    case sc.Op(id=oid, outs=outs):
                        if target_val in outs:
                            p_loc.append((path, i))
                        if oid in want_ops:
                            c_locs[oid] = (path, i, st)
                    case sc.Fold(carries=carries, body=body):
                        if any(c.param == target_val for c in carries):
                            p_loc.append(((*path, (i, 0)), -1))
                        if any(c.out == target_val for c in carries):
                            p_loc.append((path, i))
                        scan(body, (*path, (i, 0)))
                    case sc.Branch(merges=merges, then_body=tb, else_body=eb):
                        if any(m.out == target_val for m in merges):
                            p_loc.append((path, i))
                        scan(tb, (*path, (i, 0)))
                        scan(eb, (*path, (i, 1)))

        scan(ir.body, ())
        return p_loc, c_locs

    def dominates(p_path: BlockPath, p_idx: int, c_path: BlockPath, c_idx: int) -> bool:
        return (p_path == c_path and p_idx < c_idx) or (
            len(p_path) < len(c_path)
            and c_path[: len(p_path)] == p_path
            and p_idx < c_path[len(p_path)][0]
        )

    match rule:
        case Relayout(val=vid, layout=new_layout, source=new_src):
            if vid not in ir.values:
                return Err(sc.Violation("Relayout", f"unknown ValId {vid}"))
            cur = ir.values[vid]
            if isinstance(cur, sc.Dpe):
                return Err(sc.Violation("Relayout", f"cannot relocate Dpe ValId {vid}"))
            if isinstance(cur, sc.Opaque) != isinstance(new_layout, sc.Opaque):
                return Err(sc.Violation("Relayout", f"cannot switch Opaque status on ValId {vid}"))
            if (bad := check_capacity(new_layout, "Relayout", target, bounds)) is not None:
                return Err(bad)
            values = dict(ir.values)
            values[vid] = new_layout
            rewire_id: sc.OpId | None = None
            rewire_args: tuple[sc.Arg, ...] | None = None
            if new_src is not None:
                if new_src not in ir.values:
                    return Err(sc.Violation("Relayout", f"unknown source ValId {new_src}"))
                prod_op = next((o for o in iter_ops(ir.body) if o.outs == (vid,)), None)
                if prod_op is None or not prod_op.is_transfer:
                    msg = f"ValId {vid} is not produced by a Transfer"
                    return Err(sc.Violation("Relayout", msg))
                if sum(1 for a in prod_op.args if isinstance(a, sc.Val)) != 1:
                    msg = f"{prod_op.tag} must take exactly 1 Val arg"
                    return Err(sc.Violation("Relayout", msg))
                s_loc, o_locs = locate(new_src, frozenset({prod_op.id}))
                if not s_loc or prod_op.id not in o_locs:
                    msg = f"source ValId {new_src} has no definition"
                    return Err(sc.Violation("Relayout", msg))
                if not dominates(*s_loc[0], o_locs[prod_op.id][0], o_locs[prod_op.id][1]):
                    msg = f"ValId {new_src} does not dominate {prod_op.tag}"
                    return Err(sc.Violation("Relayout", msg))
                old_src = next(a.val for a in prod_op.args if isinstance(a, sc.Val))
                if new_src != old_src:
                    all_ops = tuple(iter_ops(ir.body))
                    prod_by = {v: o for o in all_ops for v in o.outs}

                    def copy_root(val_id: sc.ValId) -> sc.ValId:
                        cur_v, seen_v = val_id, set[sc.ValId]()
                        while cur_v not in seen_v and (po := prod_by.get(cur_v)) is not None:
                            seen_v.add(cur_v)
                            if (
                                not po.is_transfer
                                or po.aliases
                                or sum(1 for a in po.args if isinstance(a, sc.Val)) != 1
                            ):
                                break
                            cur_v = next(a.val for a in po.args if isinstance(a, sc.Val))
                        return cur_v

                    def same_contract_scale_partner() -> bool:
                        if not isinstance(new_layout, sc.Vrf):
                            return False
                        cons = [
                            o
                            for o in all_ops
                            if any(isinstance(a, sc.Val) and a.val == vid for a in o.args)
                        ]
                        if len(cons) != 1 or not cons[0].is_contract:
                            return False
                        c_vals = [a.val for a in cons[0].args if isinstance(a, sc.Val)]
                        if len(c_vals) != 3 or c_vals[2] != vid:
                            return False
                        roots = {copy_root(c_vals[0]), copy_root(c_vals[1])}
                        return copy_root(old_src) in roots and copy_root(new_src) in roots

                    if (
                        copy_root(new_src) != copy_root(old_src)
                        and not same_contract_scale_partner()
                    ):
                        msg = f"source ValId {new_src} has no proven equivalence to {old_src}"
                        return Err(sc.Violation("Relayout", msg))
                arg_res = rewire_transfer_args(ir, prod_op, new_src)
                if isinstance(arg_res, Err):
                    return arg_res
                rewire_id, rewire_args = prod_op.id, arg_res.value

            def update_op(st: sc.Stmt) -> tuple[sc.Stmt, ...] | None:
                if not isinstance(st, sc.Op):
                    return None
                if (rewire_id is not None and st.id == rewire_id) or (
                    rewire_id is None and vid in st.outs and st.params
                ):
                    np = tuple(
                        sc.TensorParam(tensor=new_layout)
                        if isinstance(p, sc.TensorParam) and p.tensor == cur
                        else p
                        for p in st.params
                    )
                    if rewire_id is not None and rewire_args is not None:
                        return (st.model_copy(update={"args": rewire_args, "params": np}),)
                    if np != st.params:
                        return (st.model_copy(update={"params": np}),)
                return None

            upd_b = {"values": values, "body": rewrite_stmts(ir.body, update_op)}
            return Ok(ir.model_copy(update=upd_b))

        case InsertTransfer(producer=prod, consumers=cids, val=new_val, layout=dst, method=meth):
            if prod not in ir.values:
                return Err(sc.Violation("InsertTransfer", f"unknown producer ValId {prod}"))
            if new_val < 0 or new_val in ir.values:
                msg = f"ValId {new_val} already defined/invalid"
                return Err(sc.Violation("InsertTransfer", msg))
            if not cids or len(set(cids)) != len(cids):
                return Err(sc.Violation("InsertTransfer", "consumers must be non-empty and unique"))
            if (bad := check_capacity(dst, "InsertTransfer", target, bounds)) is not None:
                return Err(bad)

            want_c = frozenset(cids)
            prod_loc, cons_locs = locate(prod, want_c)
            if not prod_loc:
                msg = f"producer ValId {prod} has no definition"
                return Err(sc.Violation("InsertTransfer", msg))
            p_path, p_idx = prod_loc[0]
            for cid in cids:
                if (hit := cons_locs.get(cid)) is None:
                    return Err(sc.Violation("InsertTransfer", f"unknown consumer OpId {cid}"))
                c_path, c_idx, c_op = hit
                if not any(isinstance(a, sc.Val) and a.val == prod for a in c_op.args):
                    return Err(sc.Violation("InsertTransfer", f"{sc.op_tag(cid)} omits Val {prod}"))
                if not dominates(p_path, p_idx, c_path, c_idx):
                    msg = f"ValId {prod} does not dominate {cid}"
                    return Err(sc.Violation("InsertTransfer", msg))

            xfer = sc.Op(
                id=next_op_id(ir), op=sc.OpName.TRANSFER, params=(sc.TensorParam(tensor=dst),),
                method=meth, args=(sc.Val(val=prod),), outs=(new_val,), aliases=(),
            )  # fmt: skip

            def rewrite_block(stmts: tuple[sc.Stmt, ...], path: BlockPath) -> tuple[sc.Stmt, ...]:
                out: list[sc.Stmt] = []
                if path == p_path and p_idx == -1:
                    out.append(xfer)
                for i, st in enumerate(stmts):
                    match st:
                        case sc.Op(id=oid, args=args) if oid in want_c:
                            nargs: tuple[sc.Arg, ...] = tuple(
                                sc.Val(val=new_val)
                                if isinstance(a, sc.Val) and a.val == prod
                                else a
                                for a in args
                            )
                            out.append(st.model_copy(update={"args": nargs}))
                        case sc.Fold(body=body):
                            nb = rewrite_block(body, (*path, (i, 0)))
                            out.append(st.model_copy(update={"body": nb}))
                        case sc.Branch(then_body=tb, else_body=eb):
                            ntb = rewrite_block(tb, (*path, (i, 0)))
                            neb = rewrite_block(eb, (*path, (i, 1)))
                            out.append(st.model_copy(update={"then_body": ntb, "else_body": neb}))
                        case sc.Empty() | sc.Op():
                            out.append(st)
                    if path == p_path and i == p_idx:
                        out.append(xfer)
                return tuple(out)

            values = dict(ir.values)
            values[new_val] = dst
            return Ok(ir.model_copy(update={"values": values, "body": rewrite_block(ir.body, ())}))

        case RemoveTransfer(op_id=oid):
            op = next((o for o in iter_ops(ir.body) if o.id == oid), None)
            if op is None:
                return Err(sc.Violation("RemoveTransfer", f"unknown OpId {oid}"))
            if not op.is_transfer or len(op.args) != 1 or not isinstance(op.args[0], sc.Val):
                return Err(sc.Violation("RemoveTransfer", f"{op.tag} is not a 1-arg Transfer"))
            if not isinstance(op.method, TdmaMethod | DirectMethod | SwitchMethod):
                msg = f"{op.tag} collective method {op.method.kind!r} cannot be removed"
                return Err(sc.Violation("RemoveTransfer", msg))
            if len(op.outs) != 1:
                return Err(sc.Violation("RemoveTransfer", f"{op.tag} must have exactly 1 output"))
            src_val, out_val = op.args[0].val, op.outs[0]
            if ir.values[src_val] != ir.values[out_val]:
                msg = f"mismatched layout ValId {src_val} -> {out_val}"
                return Err(sc.Violation("RemoveTransfer", msg))

            dropped = rewrite_stmts(
                ir.body, lambda st: () if isinstance(st, sc.Op) and st.id == oid else None
            )
            rewired = subst_vals(dropped, {out_val: src_val})
            new_outs = tuple(src_val if v == out_val else v for v in ir.outputs)
            live = collect_uses(rewired) | set(ir.inputs) | set(new_outs)
            values = {k: v for k, v in ir.values.items() if k != out_val or k in live}
            upd = {"values": values, "outputs": new_outs, "body": rewired}
            return Ok(ir.model_copy(update=upd))
