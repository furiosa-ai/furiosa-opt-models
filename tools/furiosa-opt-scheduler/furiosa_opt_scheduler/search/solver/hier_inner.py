"""Stage 1 of the 2-stage hierarchical solver: exact per-inner-fold 1-tile modulo scheduling."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...cost.events import fold_trips
from ...ir.schedule import ir as sc
from ...ir.schedule import rewrite as rw
from ...ir.schedule.rewrite.common import collect_defs, collect_ops, collect_uses, next_val_id
from ...ir.visa.ir import VisaIr
from ...machine import Compiler, Machine
from ...optimization import csp
from ...result import Derivation, Err, Ok, Result
from ..certificate import envelope_bounds
from ..program import BuildConfig, build_program
from ..program.model import Program, Solution
from ..space.proof import AxisRange, Envelope
from ..space.sequence import collect_folds
from .derivation import validate_ranked_order
from .groups import collect_transfer_groups

__all__ = ["InnerFoldResult", "apply_inner_solution", "extract_fold_ir", "solve_inner_folds"]


@dataclass(frozen=True, slots=True)
class InnerFoldResult:
    """Proven steady-state duration for one Stage-1-solved inner `Fold`."""

    fold_index: int
    axis: str
    tile: int
    trips: int
    period_ticks: int


def extract_fold_ir(
    ir: sc.ScheduleIr,
    outer_f: sc.Fold,
    inner_f: sc.Fold,
    ext_ops: tuple[sc.Op, ...],
) -> sc.ScheduleIr:
    """Extracts a self-contained single-fold `ScheduleIr` preserving original `OpId`/`ValId`s."""
    ext_defs = {v for op in ext_ops for v in op.outs}
    inner_uses = collect_uses((inner_f,))
    ext_uses = collect_uses(ext_ops)
    init_ids = {c.init for c in inner_f.carries}
    empty_stmts: list[sc.Stmt] = []
    empty_defs: set[sc.ValId] = set()
    for st in outer_f.body:
        if isinstance(st, sc.Empty) and st.out in init_ids:
            empty_stmts.append(st)
            empty_defs.add(st.out)
    local_defs = collect_defs((inner_f,)) | ext_defs | empty_defs
    all_uses = inner_uses | ext_uses | init_ids
    sub_inputs = tuple(sorted(all_uses - local_defs, key=int))
    sub_outputs = tuple(c.out for c in inner_f.carries)
    if not sub_outputs:
        sub_outputs = tuple(sorted(collect_defs(inner_f.body), key=int)[:1])
    used_vals = set(sub_inputs) | local_defs | set(sub_outputs)
    sub_vals = {vid: vt for vid, vt in ir.values.items() if vid in used_vals}
    outer_wrap = outer_f.model_copy(
        update={
            "carries": (),
            "body": (*empty_stmts, *ext_ops, inner_f),
        }
    )
    return sc.ScheduleIr(
        family=f"{ir.family}::inner_{inner_f.axis}",
        chips=ir.chips,
        inputs=sub_inputs,
        outputs=(),
        values=sub_vals,
        body=(outer_wrap,),
    )


def apply_inner_solution(
    deriv: Derivation[sc.ScheduleIr, rw.Rewrite],
    inner_idx: int,
    sub_prog: Program,
    sub_sol: Solution,
    ctx: tuple[Machine, PyMapping[str, int], sc.ScheduleIr],
) -> Result[Derivation[sc.ScheduleIr, rw.Rewrite], sc.Violation]:
    """Applies Stage-1 `Tile`/`Layout`/`Route`/`Shift`/`Reorder` for inner fold `inner_idx`."""
    machine, bounds, sub_ir = ctx
    ten_v, meth_v = sub_prog.variables.tensor, sub_prog.variables.method

    def apply_rule(rule: rw.Rewrite) -> sc.Violation | None:
        nonlocal deriv
        match deriv.step(rule, lambda cur: rw.apply(cur, rule, machine, bounds)):
            case Ok(nxt):
                deriv = nxt
                return None
            case Err(viol):
                return viol

    outer_f = next(st for st in deriv.value.body if isinstance(st, sc.Fold))
    inner_folds = [st for st in outer_f.body if isinstance(st, sc.Fold)]
    target_f = inner_folds[inner_idx]
    fold_by_id = {f.fold_id: f for f in collect_folds(sub_ir)}
    sub_f0 = next(
        (f.fold_id for f in fold_by_id.values() if f.tile is not None),
        None,
    )
    if sub_f0 is not None and target_f.tile is not None:
        chosen_t = sub_sol.sequence.tiles.get(sub_f0, target_f.tile)
        if chosen_t != target_f.tile:
            ax_idx = sum(1 for f in inner_folds[:inner_idx] if f.axis == target_f.axis)
            if (err := apply_rule(rw.Tile(target_f.axis, chosen_t, ax_idx))) is not None:
                return Err(err)

    by_op = {op.id: op for op in collect_ops(deriv.value.body)}
    for oid in sub_prog.variables.op_ids:
        if oid not in by_op:
            continue
        op = by_op[oid]
        lu, mu = sub_sol.tensor.layouts[int(oid)], sub_sol.method.methods[int(oid)]
        lc = ten_v.layouts[oid][lu]
        if not lc.elided:
            for o_idx, vid in enumerate(op.outs):
                tgt_vt = lc.out_for(vid)
                src_ov = lc.source if o_idx == 0 else None
                if (deriv.value.values.get(vid) != tgt_vt or src_ov is not None) and (
                    err := apply_rule(rw.Relayout(vid, tgt_vt, src_ov))
                ) is not None:
                    return Err(err)
            meth = meth_v.methods[oid][mu]
            if meth != op.method and (err := apply_rule(rw.Route(oid, meth))) is not None:
                return Err(err)

    grp_res = collect_transfer_groups(deriv.value, sub_prog, sub_sol, fold_by_id)
    if isinstance(grp_res, Err):
        return grp_res
    for grp in grp_res.value:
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
        rule_t = rw.InsertTransfer(grp.producer, valid_c, fresh_v, grp.layout, grp.method)
        if (err := apply_rule(rule_t)) is not None:
            return Err(err)

    outer_f2 = next(st for st in deriv.value.body if isinstance(st, sc.Fold))
    cur_f = [st for st in outer_f2.body if isinstance(st, sc.Fold)][inner_idx]
    f_op_ids = [st.id for st in cur_f.body if isinstance(st, sc.Op)]
    sh_map = sub_sol.sequence.shifts
    max_s = max((sh_map.get(int(o), 0) for o in f_op_ids), default=0)
    for lv in range(1, max_s + 1):
        pairs = tuple((o, 1) for o in f_op_ids if sh_map.get(int(o), 0) >= lv)
        if pairs and (err := apply_rule(rw.Shift(cur_f.axis, pairs))) is not None:
            return Err(err)

    outer_f3 = next(st for st in deriv.value.body if isinstance(st, sc.Fold))
    cur_f3 = [st for st in outer_f3.body if isinstance(st, sc.Fold)][inner_idx]
    direct_set = {st.id for st in cur_f3.body if isinstance(st, sc.Op)}
    seg_rk = next(
        (
            rk
            for rk in sub_sol.sequence.ranks.values()
            if rk and {sc.OpId(o) for o in rk} == direct_set
        ),
        None,
    )
    if seg_rk is not None:
        tgt_ord = tuple(sc.OpId(o) for o in seg_rk)
        if (
            validate_ranked_order(cur_f3.body, tgt_ord) is None
            and (err := apply_rule(rw.Reorder(cur_f3.axis, tgt_ord))) is not None
        ):
            return Err(err)
    return Ok(deriv)


def solve_inner_folds(
    deriv: Derivation[sc.ScheduleIr, rw.Rewrite],
    visa: VisaIr,
    env: Envelope,
    target: tuple[Machine, Compiler],
    budget_s: float = 12.0,
) -> Result[tuple[Derivation[sc.ScheduleIr, rw.Rewrite], tuple[InnerFoldResult, ...]], str]:
    """Solves each multi-tile inner `Fold` to optimality and peels its prologue/epilogue."""
    machine, compiler = target
    bounds = envelope_bounds(env)
    outer_f = next((st for st in deriv.value.body if isinstance(st, sc.Fold)), None)
    if outer_f is None or outer_f.tile is not None:
        return Err("no outer untiled Fold")
    inner_folds = [st for st in outer_f.body if isinstance(st, sc.Fold) and st.tile is not None]
    if not inner_folds:
        return Err("no inner tiled Folds")
    if any(fold_trips(f, bounds, {}, deriv.value) < 2 for f in inner_folds):
        return Err("single-tile inner Fold")

    inner_env = Envelope(
        axes=tuple(
            AxisRange(a.axis, range(1, 2)) if a.axis == outer_f.axis else a
            for a in env.axes
        )
    )
    per_budget = max(2.0, budget_s / len(inner_folds))
    results: list[InnerFoldResult] = []
    cur = deriv

    for k in range(len(inner_folds)):
        cur_outer = next(st for st in cur.value.body if isinstance(st, sc.Fold))
        cur_inners = [st for st in cur_outer.body if isinstance(st, sc.Fold)]
        fk = cur_inners[k]
        fk_uses = collect_uses((fk,))
        other_uses = collect_uses(
            tuple(st for idx_s, st in enumerate(cur_inners) if idx_s != k)
        )
        ext_ops = tuple(
            st
            for st in cur_outer.body
            if isinstance(st, sc.Op)
            and not st.aliases
            and set(st.outs) & fk_uses
            and not (set(st.outs) & other_uses)
            and all(a.val in cur.value.inputs for a in st.args if isinstance(a, sc.Val))
        )
        sub_ir = extract_fold_ir(cur.value, cur_outer, fk, ext_ops)
        sub_prog = build_program(
            sub_ir, visa, inner_env, machine, BuildConfig(compiler=compiler)
        )
        res = csp.solve_program(sub_prog, budget=per_budget)
        if not isinstance(res, csp.Optimal | csp.Bounded):
            return Err(f"inner fold {k} failed: {type(res).__name__}")
        sol = res.solution
        upd = apply_inner_solution(cur, k, sub_prog, sol, (machine, bounds, sub_ir))
        if isinstance(upd, Err):
            return Err(f"inner fold {k} apply failed: {upd.error.rule}:{upd.error.reason}")
        cur = upd.value
        post_outer = next(st for st in cur.value.body if isinstance(st, sc.Fold))
        post_fk = [st for st in post_outer.body if isinstance(st, sc.Fold)][k]
        t_chosen = post_fk.tile or 1
        trips = fold_trips(post_fk, bounds, {}, cur.value)
        full_b = {**bounds, fk.axis: bounds.get(fk.axis, t_chosen)}
        full_trips = max(1, fold_trips(fk, full_b, {}, cur.value))
        per_ticks = sol.sequence.timings[0].period
        steady_ticks = max(1, (per_ticks * trips) // max(1, full_trips))
        results.append(InnerFoldResult(k, post_fk.axis, t_chosen, trips, steady_ticks))
    return Ok((cur, tuple(results)))
