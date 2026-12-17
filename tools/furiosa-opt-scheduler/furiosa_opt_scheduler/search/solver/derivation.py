"""Pure `Result` Kleisli lowering from 3-axis `Solution` to canonical 13-rule `Derivation`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...ir.schedule import ir as sc
from ...ir.schedule import rewrite as rw
from ...ir.schedule.method import SwitchMethod
from ...ir.schedule.rewrite.common import collect_ops, next_val_id
from ...machine import Machine
from ...result import Derivation, Err, Ok, Result
from ..program.model import Program, Solution
from ..space import switch
from ..space.sequence import collect_folds
from .order import collect_transfer_groups, order_block_ops, rescale_for_fold

__all__ = ["lower_derivation"]


def lower_derivation(
    source: sc.ScheduleIr,
    program: Program,
    solution: Solution,
    machine: Machine,
    bounds: PyMapping[str, int],
) -> Result[Derivation[sc.ScheduleIr, rw.Rewrite], sc.Violation]:
    """Mechanically translates `Solution(sequence, tensor, method)` into 13-rule `Derivation`."""
    deriv: Derivation[sc.ScheduleIr, rw.Rewrite] = Derivation(source)
    vars_p = program.variables
    seq_v, ten_v, meth_v = vars_p.sequence, vars_p.tensor, vars_p.method
    orig_folds = collect_folds(source)
    fold_by_id = {f.fold_id: f for f in orig_folds}

    def apply_rule(rule: rw.Rewrite) -> sc.Violation | None:
        nonlocal deriv
        match deriv.step(rule, lambda cur: rw.apply(cur, rule, machine, bounds)):
            case Ok(nxt):
                deriv = nxt
                return None
            case Err(viol):
                return viol

    tiled_idx: dict[str, int] = {}
    for f in orig_folds:
        if f.tile is None:
            continue
        idx = tiled_idx.get(f.axis, 0)
        tiled_idx[f.axis] = idx + 1
        chosen = solution.sequence.tiles.get(f.fold_id, f.tile)
        if chosen != f.tile and (err := apply_rule(rw.Tile(f.axis, chosen, idx))) is not None:
            return Err(err)

    elide_idx: dict[str, int] = {}
    elided_folds: set[int] = set()
    for f in collect_folds(deriv.value):
        if f.tile is None:
            continue
        idx = elide_idx.get(f.axis, 0)
        cap = bounds.get(f.axis)
        has_in_sh = any(
            solution.sequence.shifts.get(int(oid), 0) > 0 and oid in seq_v.inner_shift
            for oid in f.direct_op_ids
        )
        if cap is not None and cap <= f.tile and not has_in_sh:
            if (err := apply_rule(rw.Elide(f.axis, idx))) is not None:
                return Err(err)
            elided_folds.add(f.fold_id)
        else:
            elide_idx[f.axis] = idx + 1

    for oid in vars_p.op_ids:
        if not solution.sequence.hoists.get(int(oid), False):
            continue
        fid = seq_v.fold_of.get(oid)
        if fid is None or fid in elided_folds:
            continue
        if (err := apply_rule(rw.Hoist(oid, fold_by_id[fid].axis))) is not None:
            return Err(err)

    cur_ops = {op.id: op for op in collect_ops(deriv.value.body)}
    for oid in vars_p.op_ids:
        op = cur_ops.get(oid)
        if op is None:
            continue
        fid = seq_v.fold_of.get(oid)
        f_info = fold_by_id.get(fid) if fid is not None else None
        chosen_t = solution.sequence.tiles.get(fid) if fid is not None else None
        lu = solution.tensor.layouts.get(int(oid), 0)
        lc = ten_v.layouts[oid][lu]
        if not lc.elided and op.outs and (out_v := op.outs[0]) in deriv.value.values:
            tgt_vt = rescale_for_fold(lc.out_layout, f_info, chosen_t)
            cur_vt = deriv.value.values[out_v]
            if (
                lu != 0
                and tgt_vt != cur_vt
                and not isinstance(cur_vt, sc.Dpe)
                and (err := apply_rule(rw.Relayout(out_v, tgt_vt))) is not None
            ):
                return Err(err)
        mu = solution.method.methods.get(int(oid), 0)
        meth = meth_v.methods[oid][mu]
        if (
            not lc.elided
            and lu != 0
            and op.is_transfer
            and isinstance(meth, SwitchMethod)
            and op.args
            and isinstance(op.args[0], sc.Val)
            and op.outs
        ):
            src_dm = deriv.value.values.get(op.args[0].val)
            dst_dm = deriv.value.values.get(op.outs[0])
            if isinstance(src_dm, sc.Dm) and isinstance(dst_dm, sc.Dm):
                eff = {**src_dm.axis_sizes(), **dst_dm.axis_sizes(), **bounds}
                cfgs = switch.configs(
                    switch.SliceDelta(src_dm.slice, src_dm.element, dst_dm.slice, dst_dm.element),
                    eff,
                    machine,
                )
                if cfgs:
                    meth = SwitchMethod(tu=meth.tu, switch=cfgs[0][0])
        if (
            not lc.elided
            and meth != op.method
            and (err := apply_rule(rw.Route(oid, meth))) is not None
        ):
            return Err(err)

    for grp in collect_transfer_groups(deriv.value, program, solution, fold_by_id, machine):
        live_ops = {op.id: op for op in collect_ops(deriv.value.body)}
        valid_c = tuple(
            cid
            for cid in grp.consumers
            if (cop := live_ops.get(cid)) is not None
            and any(isinstance(a, sc.Val) and a.val == grp.producer for a in cop.args)
        )
        if not valid_c:
            continue
        fresh_v = next_val_id(deriv.value)
        rule = rw.InsertTransfer(grp.producer, valid_c, fresh_v, grp.layout, grp.method)
        if (err := apply_rule(rule)) is not None:
            return Err(err)

    for oid in vars_p.op_ids:
        lu = solution.tensor.layouts.get(int(oid), 0)
        if not ten_v.layouts[oid][lu].elided:
            continue
        live_ops = {op.id: op for op in collect_ops(deriv.value.body)}
        op = live_ops.get(oid)
        if (
            op is not None
            and op.is_transfer
            and len(op.args) == 1
            and isinstance(op.args[0], sc.Val)
            and len(op.outs) == 1
            and deriv.value.values.get(op.args[0].val) == deriv.value.values.get(op.outs[0])
            and (err := apply_rule(rw.RemoveTransfer(oid))) is not None
        ):
            return Err(err)

    live_folds = sorted(collect_folds(deriv.value), key=lambda x: -x.depth)
    for f in live_folds:
        cur_fold_ops = {op.id: op for op in collect_ops(deriv.value.body)}
        cand = {
            oid
            for oid in f.direct_op_ids
            if solution.sequence.shifts.get(int(oid), 0) > 0
            and oid in cur_fold_ops
            and not cur_fold_ops[oid].aliases
        }
        while cand:
            unsh_defs = {
                v
                for oid in f.direct_op_ids
                if oid not in cand and oid in cur_fold_ops
                for v in cur_fold_ops[oid].outs
            } | f.carry_params
            bad = {
                oid
                for oid in cand
                if any(isinstance(a, sc.Val) and a.val in unsh_defs for a in cur_fold_ops[oid].args)
            }
            if not bad:
                break
            cand -= bad
        if cand:
            pairs = tuple((oid, 1) for oid in f.direct_op_ids if oid in cand)
            if (err := apply_rule(rw.Shift(f.axis, pairs))) is not None:
                return Err(err)

    last_t = solution.sequence.timings[-1] if solution.sequence.timings else None
    if last_t is not None:
        prios: dict[sc.OpId, int] = {
            sc.OpId(oid_int): st_tick for oid_int, st_tick in last_t.starts.items()
        }
        prod_end = {
            v: last_t.ends[int(op.id)]
            for op in collect_ops(deriv.value.body)
            if int(op.id) in last_t.ends
            for v in op.outs
        }
        for op in collect_ops(deriv.value.body):
            if op.id not in prios:
                if op.origin is not None and op.origin in prios:
                    prios[op.id] = prios[op.origin]
                else:
                    in_ends = [
                        prod_end[a.val]
                        for a in op.args
                        if isinstance(a, sc.Val) and a.val in prod_end
                    ]
                    prios[op.id] = max(in_ends, default=0)

        def reorder_scopes(stmts: tuple[sc.Stmt, ...], scope: str) -> sc.Violation | None:
            for st in stmts:
                match st:
                    case sc.Fold(axis=ax, body=body):
                        if (err := reorder_scopes(body, ax)) is not None:
                            return err
                    case sc.Branch(then_body=tb, else_body=eb):
                        if (err := reorder_scopes(tb, "")) is not None:
                            return err
                        if (err := reorder_scopes(eb, "")) is not None:
                            return err
                    case sc.Empty() | sc.Op():
                        pass
            direct = tuple(st.id for st in stmts if isinstance(st, sc.Op))
            if len(direct) >= 2:
                des = order_block_ops(stmts, prios)
                if des != direct:
                    return apply_rule(rw.Reorder(scope, des))
            return None

        if (err := reorder_scopes(deriv.value.body, "")) is not None:
            return Err(err)

    return deriv.value.check().map(lambda valid: Derivation(valid, deriv.steps))
