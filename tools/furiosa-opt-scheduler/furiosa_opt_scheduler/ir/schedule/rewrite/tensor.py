"""Axis 2 (`Tensor`) pure monadic rewrites: `Relayout`, `InsertTransfer`, `RemoveTransfer`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....machine import Machine
from ....result import Err, Ok, Result
from .. import ir as sc
from ..algebra import iter_ops, rewrite_stmts
from ..method import DirectMethod, ExecMethod, SwitchMethod, TdmaMethod
from .clone import check_capacity
from .common import collect_uses, next_op_id, subst_vals

__all__ = ["InsertTransfer", "Relayout", "RemoveTransfer", "TensorRewrite", "apply_tensor"]

BlockPath = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class Relayout:
    """Rewrites the `ValueType` layout/residency of `val` in `ScheduleIr.values`."""

    val: sc.ValId
    layout: sc.ValueType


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
    match rule:
        case Relayout(val=vid, layout=new_layout):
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
            return Ok(ir.model_copy(update={"values": values}))

        case InsertTransfer(producer=prod, consumers=cids, val=new_val, layout=dst, method=meth):
            if prod not in ir.values:
                return Err(sc.Violation("InsertTransfer", f"unknown producer ValId {prod}"))
            if new_val < 0 or new_val in ir.values:
                return Err(
                    sc.Violation("InsertTransfer", f"ValId {new_val} already defined/invalid")
                )
            if not cids or len(set(cids)) != len(cids):
                return Err(sc.Violation("InsertTransfer", "consumers must be non-empty and unique"))
            if (bad := check_capacity(dst, "InsertTransfer", target, bounds)) is not None:
                return Err(bad)

            prod_loc: list[tuple[BlockPath, int]] = [((), -1)] if prod in ir.inputs else []
            cons_locs: dict[sc.OpId, tuple[BlockPath, int, sc.Op]] = {}
            want_c = frozenset(cids)

            def scan(stmts: tuple[sc.Stmt, ...], path: BlockPath) -> None:
                for i, st in enumerate(stmts):
                    match st:
                        case sc.Empty(out=out):
                            if out == prod:
                                prod_loc.append((path, i))
                        case sc.Op(id=oid, outs=outs):
                            if prod in outs:
                                prod_loc.append((path, i))
                            if oid in want_c:
                                cons_locs[oid] = (path, i, st)
                        case sc.Fold(carries=carries, body=body):
                            if any(c.param == prod for c in carries):
                                prod_loc.append(((*path, (i, 0)), -1))
                            if any(c.out == prod for c in carries):
                                prod_loc.append((path, i))
                            scan(body, (*path, (i, 0)))
                        case sc.Branch(merges=merges, then_body=tb, else_body=eb):
                            if any(m.out == prod for m in merges):
                                prod_loc.append((path, i))
                            scan(tb, (*path, (i, 0)))
                            scan(eb, (*path, (i, 1)))

            scan(ir.body, ())
            if not prod_loc:
                return Err(
                    sc.Violation("InsertTransfer", f"producer ValId {prod} has no definition")
                )
            p_path, p_idx = prod_loc[0]
            for cid in cids:
                if (hit := cons_locs.get(cid)) is None:
                    return Err(sc.Violation("InsertTransfer", f"unknown consumer OpId {cid}"))
                c_path, c_idx, c_op = hit
                if not any(isinstance(a, sc.Val) and a.val == prod for a in c_op.args):
                    msg = f"{sc.op_tag(cid)} does not read ValId {prod}"
                    return Err(sc.Violation("InsertTransfer", msg))
                in_same = p_path == c_path and p_idx < c_idx
                in_outer = (
                    len(p_path) < len(c_path)
                    and c_path[: len(p_path)] == p_path
                    and p_idx < c_path[len(p_path)][0]
                )
                if not (in_same or in_outer):
                    return Err(
                        sc.Violation("InsertTransfer", f"ValId {prod} does not dominate {cid}")
                    )

            c_paths = {cons_locs[cid][0] for cid in cids}
            first_c_path, first_c_idx = min((cons_locs[cid][0], cons_locs[cid][1]) for cid in cids)
            place_before_c = len(c_paths) == 1 and first_c_path != p_path
            xfer = sc.Op(
                id=next_op_id(ir),
                op=sc.OpName.TRANSFER,
                params=(sc.TensorParam(tensor=dst),),
                method=meth,
                args=(sc.Val(val=prod),),
                outs=(new_val,),
                aliases=(),
            )

            def rewrite_block(stmts: tuple[sc.Stmt, ...], path: BlockPath) -> tuple[sc.Stmt, ...]:
                out: list[sc.Stmt] = []
                if not place_before_c and path == p_path and p_idx == -1:
                    out.append(xfer)
                for i, st in enumerate(stmts):
                    if place_before_c and path == first_c_path and i == first_c_idx:
                        out.append(xfer)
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
                    if not place_before_c and path == p_path and i == p_idx:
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
                return Err(
                    sc.Violation(
                        "RemoveTransfer",
                        f"{op.tag} collective method {op.method.kind!r} cannot be removed",
                    )
                )
            if len(op.outs) != 1:
                return Err(sc.Violation("RemoveTransfer", f"{op.tag} must have exactly 1 output"))
            src_val, out_val = op.args[0].val, op.outs[0]
            if ir.values[src_val] != ir.values[out_val]:
                return Err(
                    sc.Violation(
                        "RemoveTransfer", f"mismatched layout ValId {src_val} -> {out_val}"
                    )
                )

            dropped = rewrite_stmts(
                ir.body, lambda st: () if isinstance(st, sc.Op) and st.id == oid else None
            )
            rewired = subst_vals(dropped, {out_val: src_val})
            new_outs = tuple(src_val if v == out_val else v for v in ir.outputs)
            live = collect_uses(rewired) | set(ir.inputs) | set(new_outs)
            values = {k: v for k, v in ir.values.items() if k != out_val or k in live}
            upd = {"values": values, "outputs": new_outs, "body": rewired}
            return Ok(ir.model_copy(update=upd))
