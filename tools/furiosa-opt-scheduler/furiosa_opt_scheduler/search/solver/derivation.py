"""Literal `Result` Kleisli lowering from 3-axis `Solution` + witnessed 1D rank to `Derivation`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.schedule import rewrite as rw
from ...ir.schedule.rewrite.common import collect_defs, collect_ops, collect_uses, next_val_id
from ...machine import Machine
from ...result import Derivation, Err, Ok, Result
from ..program.model import Program, SegmentSpec, Solution
from ..space import legality as leg
from ..space.operand import LayoutChoice, op_vals, scale_owner_ok
from ..space.sequence import collect_folds
from .groups import collect_transfer_groups, rescale_for_op

__all__ = ["lower_derivation", "validate_ranked_order"]


def validate_ranked_order(
    stmts: tuple[sc.Stmt, ...], target: tuple[sc.OpId, ...]
) -> sc.Violation | None:
    """Strict rank-keyed Kahn check: rejects unready ops; never picks a substitute."""
    seg = [st for st in stmts if isinstance(st, sc.Op)]
    by_id = {op.id: op for op in seg}
    if len(target) != len(seg) or set(target) != set(by_id):
        return sc.Violation("Reorder", "witnessed rank does not match block op set")
    prod_of: dict[sc.ValId, sc.OpId] = {}
    root_of: dict[sc.ValId, sc.ValId] = {}
    last_w: dict[sc.ValId, sc.OpId] = {}
    readers: dict[sc.ValId, list[sc.OpId]] = {}
    preds: dict[sc.OpId, set[sc.OpId]] = {op.id: set() for op in seg}

    def add_dep(src: sc.OpId, dst: sc.OpId) -> None:
        if src != dst and src in by_id and dst in by_id:
            preds[dst].add(src)

    for op in seg:
        oid, aliased = op.id, frozenset(ai for ai, _ in op.aliases)
        for idx, a in enumerate(op.args):
            if not isinstance(a, sc.Val):
                continue
            if (p := prod_of.get(a.val)) is not None:
                add_dep(p, oid)
            buf = root_of.get(a.val, a.val)
            if (w := last_w.get(buf)) is not None:
                add_dep(w, oid)
            if idx not in aliased:
                readers.setdefault(buf, []).append(oid)
        for ai, oi in op.aliases:
            if ai < len(op.args) and isinstance(arg := op.args[ai], sc.Val):
                buf = root_of.get(arg.val, arg.val)
                for r in readers.get(buf, ()):
                    add_dep(r, oid)
                if (w := last_w.get(buf)) is not None:
                    add_dep(w, oid)
                readers[buf], last_w[buf] = [], oid
                if oi < len(op.outs):
                    root_of[op.outs[oi]] = buf
        for o in op.outs:
            prod_of[o], root_of[o] = oid, root_of.get(o, o)
            last_w.setdefault(root_of[o], oid)

    emitted: set[sc.OpId] = set()
    for oid in target:
        unready = preds[oid] - emitted
        if unready:
            return sc.Violation("Reorder", f"witnessed rank places {sc.op_tag(oid)} before dep")
        emitted.add(oid)
    return None


def lower_derivation(
    source: sc.ScheduleIr,
    program: Program,
    solution: Solution,
    machine: Machine,
    bounds: PyMapping[str, int],
) -> Result[Derivation[sc.ScheduleIr, rw.Rewrite], sc.Violation]:
    """Mechanically projects `Solution` into a 13-rule `Derivation` (zero repair or clock reads)."""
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
        if cap is not None and cap <= f.tile and not has_in_sh and not f.has_count:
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

    tiled_syms = frozenset(
        f.tile_sym
        for f in orig_folds
        if f.tile is not None
        and f.tile_sym
        and solution.sequence.tiles.get(f.fold_id, f.tile) != f.tile
    )
    cur_ops = {op.id: op for op in collect_ops(deriv.value.body)}
    for oid in vars_p.op_ids:
        oi = int(oid)
        if oi not in solution.tensor.layouts:
            return Err(sc.Violation("Relayout", f"missing explicit layout for {sc.op_tag(oid)}"))
        lu = solution.tensor.layouts[oi]
        if lu < 0 or lu >= len(ten_v.layouts[oid]):
            return Err(sc.Violation("Relayout", f"{sc.op_tag(oid)} layout {lu} out of domain"))
        if oi not in solution.method.methods:
            return Err(sc.Violation("Route", f"missing explicit method for {sc.op_tag(oid)}"))
        mu = solution.method.methods[oi]
        if mu < 0 or mu >= len(meth_v.methods[oid]):
            return Err(sc.Violation("Route", f"{sc.op_tag(oid)} method {mu} out of domain"))
        op = cur_ops.get(oid)
        if op is None:
            continue
        lc = ten_v.layouts[oid][lu]
        for o_idx, out_v in enumerate(op.outs):
            if out_v not in deriv.value.values:
                continue
            raw_out = lc.out_for(out_v)
            tgt_vt = rescale_for_op(raw_out, oid, fold_by_id, solution.sequence.tiles)
            cur_vt = deriv.value.values[out_v]
            if (
                tiled_syms
                and not isinstance(tgt_vt, sc.Hbm | sc.Opaque)
                and not isinstance(cur_vt, sc.Hbm | sc.Opaque)
            ):
                cur_ax = cur_vt.axis_sizes()
                for sym, old_sz in tgt_vt.axis_sizes().items():
                    if (
                        sym in tiled_syms
                        and (new_sz := cur_ax.get(sym)) is not None
                        and new_sz != old_sz
                    ):
                        tgt_vt = tgt_vt.rescale(sym, old_sz, new_sz)
            src_override = lc.source if o_idx == 0 else None
            if (
                not lc.is_base
                and (tgt_vt != cur_vt or src_override is not None)
                and not isinstance(cur_vt, sc.Dpe)
                and (err := apply_rule(rw.Relayout(out_v, tgt_vt, src_override))) is not None
            ):
                return Err(err)
        meth = meth_v.methods[oid][mu]
        if (
            isinstance(meth, mt.SwitchMethod)
            and op.is_transfer
            and len(op.args) == 1
            and isinstance(op.args[0], sc.Val)
            and len(op.outs) == 1
            and isinstance(s_vt := deriv.value.values.get(op.args[0].val), sc.Dm)
            and isinstance(d_vt := deriv.value.values.get(op.outs[0]), sc.Dm)
            and leg.switch_transfer_legal(s_vt, d_vt, machine) is None
        ):
            meth = mt.TdmaMethod()
        if (
            not lc.elided
            and meth != op.method
            and (err := apply_rule(rw.Route(oid, meth))) is not None
        ):
            return Err(err)

    grp_res = collect_transfer_groups(deriv.value, program, solution, fold_by_id)
    if isinstance(grp_res, Err):
        return grp_res
    ins_edge: dict[sc.OpId, int] = {}
    for grp in grp_res.value:
        live_ops = {op.id: op for op in collect_ops(deriv.value.body)}
        valid_c = tuple(
            cid
            for cid in grp.consumers
            if (cop := live_ops.get(cid)) is not None
            and any(isinstance(a, sc.Val) and a.val == grp.producer for a in cop.args)
        )
        if not valid_c:
            return Err(
                sc.Violation("InsertTransfer", f"edge:{grp.edge_id} has zero live consumers")
            )
        before_ids = set(live_ops)
        fresh_v = next_val_id(deriv.value)
        rule = rw.InsertTransfer(grp.producer, valid_c, fresh_v, grp.layout, grp.method)
        if (err := apply_rule(rule)) is not None:
            return Err(err)
        after_ids = {op.id for op in collect_ops(deriv.value.body)}
        new_ids = sorted(after_ids - before_ids)
        if len(new_ids) != 1:
            return Err(
                sc.Violation("InsertTransfer", f"edge:{grp.edge_id} did not insert exactly 1 op")
            )
        ins_edge[new_ids[0]] = int(grp.edge_id)

    for oid in vars_p.op_ids:
        oi = int(oid)
        if oi not in solution.tensor.layouts:
            return Err(
                sc.Violation("RemoveTransfer", f"missing explicit layout for {sc.op_tag(oid)}")
            )
        lc = ten_v.layouts[oid][solution.tensor.layouts[oi]]
        if not lc.elided:
            continue
        op = {cur.id: cur for cur in collect_ops(deriv.value.body)}.get(oid)
        if (
            op is None or not op.is_transfer or len(op.args) != 1
            or not isinstance(op.args[0], sc.Val) or len(op.outs) != 1
        ):  # fmt: skip
            continue
        arg_vt, out_vt = deriv.value.values.get(op.args[0].val), deriv.value.values.get(op.outs[0])
        tgt_vt = rescale_for_op(lc.out_layout, oid, fold_by_id, solution.sequence.tiles)
        if (
            arg_vt is not None and out_vt is not None and arg_vt != out_vt and arg_vt == tgt_vt
            and (err := apply_rule(rw.Relayout(op.outs[0], arg_vt))) is not None
        ):  # fmt: skip
            return Err(err)
        if (
            deriv.value.values.get(op.args[0].val) == deriv.value.values.get(op.outs[0])
            and (err := apply_rule(rw.RemoveTransfer(oid))) is not None
        ):
            return Err(err)

    final_ops = collect_ops(deriv.value.body)
    final_prod = {v: op for op in final_ops for v in op.outs}
    for cop in final_ops:
        if not cop.is_contract or len(cvals := op_vals(cop)) != 3:
            continue
        if (so := final_prod.get(cvals[2])) is None or not so.is_transfer:
            continue
        so_lc = LayoutChoice(
            {v: deriv.value.values[v] for v in op_vals(so)},
            deriv.value.values[so.outs[0]],
        )
        co_lc = LayoutChoice(
            {v: deriv.value.values[v] for v in cvals},
            deriv.value.values[cop.outs[0]],
        )
        if not scale_owner_ok(so, so_lc, cop, co_lc, final_prod):
            return Err(
                sc.Violation(
                    "ScaleOwnership",
                    f"{cop.tag} scale producer {so.tag} does not match DM contraction operand",
                )
            )

    sh_map = solution.sequence.shifts
    esh_map = solution.sequence.edge_shifts
    for eid in ins_edge.values():
        if eid not in esh_map:
            return Err(
                sc.Violation("Shift", f"missing explicit edge_shift for inserted edge:{eid}")
            )
    peeled_ops: set[sc.OpId] = set()
    for f in sorted(collect_folds(deriv.value), key=lambda x: -x.depth):
        d_shifts: dict[sc.OpId, int] = {}
        for o in f.direct_op_ids:
            if o in ins_edge:
                d_shifts[o] = esh_map[ins_edge[o]]
            elif int(o) in sh_map:
                d_shifts[o] = sh_map[int(o)]
            else:
                return Err(sc.Violation("Shift", f"missing explicit shift for {sc.op_tag(o)}"))
        max_s = max(d_shifts.values(), default=0)
        for lv in range(1, max_s + 1):
            cf = next((x for x in collect_folds(deriv.value) if x.fold_id == f.fold_id), None)
            if cf is None:
                break
            d_ids = cf.direct_op_ids
            cand = {o for o in d_ids if d_shifts.get(o, 0) >= lv}
            pairs = tuple((o, 1) for o in d_ids if o in cand)
            if pairs:
                before_sh = {op.id for op in collect_ops(deriv.value.body)}
                if (err := apply_rule(rw.Shift(cf.axis, pairs))) is not None:
                    return Err(err)
                after_sh = {op.id for op in collect_ops(deriv.value.body)}
                peeled_ops.update(after_sh - before_sh)

    default_segs: list[SegmentSpec] = (
        [SegmentSpec((), "", tuple(int(o) for o in vars_p.op_ids), None)] if vars_p.op_ids else []
    )
    raw_segs: list[SegmentSpec] = list(seq_v.segments) if seq_v.segments else default_segs
    edge_by_id = {int(ed.id): ed for ed in ten_v.edges}
    if any(
        edge_by_id[eid].producer is None for eid in ins_edge.values()
    ) and not any(sg.path == () for sg in raw_segs):
        raw_segs.insert(0, SegmentSpec((), "", (), None))
    top_seg = next((i for i, sg in enumerate(raw_segs) if sg.path == ()), 0)
    seg_of: dict[int, int] = {o: i for i, sg in enumerate(raw_segs) for o in sg.op_ids}
    edge_seg_of: dict[int, int] = {}
    seg_edges: dict[int, list[tuple[sc.OpId, int]]] = {i: [] for i in range(len(raw_segs))}
    for new_oid, eid in ins_edge.items():
        ed = edge_by_id[eid]
        es = top_seg if ed.producer is None else seg_of.get(int(ed.producer), top_seg)
        edge_seg_of[eid] = es
        seg_edges[es].append((new_oid, eid))

    exp_paths = {sg.path for sg in raw_segs}
    if set(solution.sequence.ranks) != exp_paths:
        return Err(sc.Violation("Reorder", "ranks segment paths do not match Program segments"))
    occ_pos: dict[sc.OpId, int] = {}
    occ_grp: dict[sc.OpId, tuple[int, bool]] = {}
    for seg_i, sg in enumerate(raw_segs):
        perm = solution.sequence.ranks[sg.path]
        if len(perm) != len(sg.op_ids) or set(perm) != set(sg.op_ids):
            return Err(
                sc.Violation("Reorder", f"segment {sg.path} rank is not a valid permutation")
            )
        s_ins = seg_edges[seg_i]
        total_n = len(perm) + len(s_ins)
        taken: set[int] = set()
        for new_oid, eid in s_ins:
            if eid not in solution.sequence.edge_ranks:
                return Err(sc.Violation("Reorder", f"missing explicit edge_rank for edge:{eid}"))
            pos = solution.sequence.edge_ranks[eid]
            if pos < 0 or pos >= total_n or pos in taken:
                return Err(sc.Violation("Reorder", f"edge:{eid} rank {pos} invalid in segment"))
            taken.add(pos)
            ed = edge_by_id[eid]
            ho_e = (
                False
                if ed.producer is None
                else solution.sequence.hoists.get(int(ed.producer), False)
            )
            occ_pos[new_oid] = pos
            occ_grp[new_oid] = (seg_i, ho_e)
        free_slots = [idx for idx in range(total_n) if idx not in taken]
        for slot, oi in zip(free_slots, perm, strict=True):
            oid = sc.OpId(oi)
            occ_pos[oid] = slot
            occ_grp[oid] = (seg_i, solution.sequence.hoists.get(oi, False))

    ext_in_vals = frozenset(deriv.value.inputs)
    tm0 = solution.sequence.timings[0] if solution.sequence.timings else None

    def op_start_tick(oid: sc.OpId) -> int:
        if tm0 is None:
            return 0
        if oid in ins_edge:
            return tm0.edge_starts.get(ins_edge[oid], 0)
        return tm0.starts.get(int(oid), 0)

    def op_end_tick(oid: sc.OpId) -> int:
        if tm0 is None:
            return 0
        if oid in ins_edge:
            return tm0.edge_starts.get(ins_edge[oid], 0)
        return tm0.ends.get(int(oid), 0)

    def is_pure_tdma(op: sc.Op) -> bool:
        return (
            op.is_transfer
            and not op.aliases
            and not any(isinstance(deriv.value.values[v], sc.Hbm) for v in op.outs)
            and all(a.val in ext_in_vals for a in op.args if isinstance(a, sc.Val))
        )

    def is_dep_tdma(op: sc.Op) -> bool:
        return isinstance(op.method, mt.TdmaMethod | mt.ClusterSwapMethod) and not is_pure_tdma(op)

    def kahn_merge_flat(
        seg: list[sc.Op],
    ) -> tuple[sc.OpId, ...] | None:
        if len(seg) < 2:
            return None
        by_id = {op.id: op for op in seg}
        orig_idx = {op.id: i for i, op in enumerate(seg)}
        preds: dict[sc.OpId, set[sc.OpId]] = {op.id: set() for op in seg}
        succs: dict[sc.OpId, list[sc.OpId]] = {op.id: [] for op in seg}

        def add_e(src: sc.OpId, dst: sc.OpId) -> None:
            if src != dst and src in by_id and dst in by_id and src not in preds[dst]:
                preds[dst].add(src)
                succs[src].append(dst)

        prod_of: dict[sc.ValId, sc.OpId] = {}
        root_of: dict[sc.ValId, sc.ValId] = {}
        last_w: dict[sc.ValId, sc.OpId] = {}
        readers: dict[sc.ValId, list[sc.OpId]] = {}
        for op in seg:
            oid, aliased = op.id, frozenset(ai for ai, _ in op.aliases)
            for idx, a in enumerate(op.args):
                if not isinstance(a, sc.Val):
                    continue
                if (p := prod_of.get(a.val)) is not None:
                    add_e(p, oid)
                buf = root_of.get(a.val, a.val)
                if (w := last_w.get(buf)) is not None:
                    add_e(w, oid)
                if idx not in aliased:
                    readers.setdefault(buf, []).append(oid)
            for ai, oi in op.aliases:
                if ai < len(op.args) and isinstance(arg := op.args[ai], sc.Val):
                    buf = root_of.get(arg.val, arg.val)
                    for r in readers.get(buf, ()):
                        add_e(r, oid)
                    if (w := last_w.get(buf)) is not None:
                        add_e(w, oid)
                    readers[buf], last_w[buf] = [], oid
                    if oi < len(op.outs):
                        root_of[op.outs[oi]] = buf
            for o in op.outs:
                prod_of[o], root_of[o] = oid, root_of.get(o, o)
                last_w.setdefault(root_of[o], oid)

        by_grp: dict[tuple[int, bool], list[sc.OpId]] = {}
        peel_seq: list[sc.OpId] = []
        for op in seg:
            if op.id in peeled_ops or op.id not in occ_grp:
                peel_seq.append(op.id)
            else:
                by_grp.setdefault(occ_grp[op.id], []).append(op.id)
        for g_ops in by_grp.values():
            g_sorted = sorted(g_ops, key=lambda o: occ_pos[o])
            for a_id, b_id in zip(g_sorted, g_sorted[1:], strict=False):
                add_e(a_id, b_id)
        for a_id, b_id in zip(peel_seq, peel_seq[1:], strict=False):
            add_e(a_id, b_id)

        indeg = {oid: len(ps) for oid, ps in preds.items()}
        dur_of = {op.id: max(0, op_end_tick(op.id) - op_start_tick(op.id)) for op in seg}
        feeds_dep = {
            op.id: any(is_dep_tdma(by_id[v]) for v in succs[op.id])
            for op in seg
        }
        key_of = {
            op.id: (
                op_start_tick(op.id),
                0 if is_dep_tdma(op) else (2 if is_pure_tdma(op) else 1),
                occ_pos.get(op.id, orig_idx[op.id]),
                orig_idx[op.id],
            )
            for op in seg
        }
        ready = sorted((oid for oid, d in indeg.items() if d == 0), key=lambda o: key_of[o])
        out_ord: list[sc.OpId] = []
        while ready:
            pick = 0
            if is_pure_tdma(by_id[ready[0]]):
                dep_i = next((i for i, o in enumerate(ready) if is_dep_tdma(by_id[o])), None)
                if dep_i is not None:
                    pick = dep_i
                elif not any(indeg[v] == 1 for v in succs[ready[0]]):
                    u_dur = dur_of[ready[0]]
                    feed_i = next(
                        (
                            i
                            for i, o in enumerate(ready)
                            if not is_pure_tdma(by_id[o])
                            and feeds_dep[o]
                            and dur_of[o] * 4 <= u_dur
                        ),
                        None,
                    )
                    if feed_i is not None:
                        pick = feed_i
            u = ready.pop(pick)
            out_ord.append(u)
            for v in succs[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
                    ready.sort(key=lambda o: key_of[o])
        return tuple(out_ord) if len(out_ord) == len(seg) else None

    def reorder_scopes(
        stmts: tuple[sc.Stmt, ...],
        scope: str,
    ) -> sc.Violation | None:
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

        direct_ops = [st for st in stmts if isinstance(st, sc.Op)]
        if len(direct_ops) < 2:
            return None
        ctrls = [st for st in stmts if not isinstance(st, sc.Empty | sc.Op)]
        distinct_grps = {
            occ_grp[op.id] for op in direct_ops if op.id not in peeled_ops and op.id in occ_grp
        }
        if not ctrls and len(distinct_grps) > 1 and tm0 is not None:
            merged_ord = kahn_merge_flat(direct_ops)
            if merged_ord is not None and validate_ranked_order(stmts, merged_ord) is None:
                return apply_rule(rw.Reorder(scope, merged_ord))

        runs: list[tuple[bool, tuple[int, bool] | None, list[sc.Op]]] = []
        cur_ops_run: list[sc.Op] = []
        cur_grp: tuple[int, bool] | None = None

        def flush() -> None:
            nonlocal cur_ops_run, cur_grp
            if cur_ops_run:
                runs.append((True, cur_grp, cur_ops_run))
                cur_ops_run = []
                cur_grp = None

        for st in stmts:
            if isinstance(st, sc.Op):
                if st.id in peeled_ops:
                    flush()
                    runs.append((False, None, [st]))
                    continue
                if st.id not in occ_pos:
                    return sc.Violation("Reorder", f"missing explicit rank for {st.tag}")
                grp = occ_grp[st.id]
                if cur_grp is not None and grp != cur_grp:
                    flush()
                cur_grp = grp
                cur_ops_run.append(st)
            elif isinstance(st, sc.Branch):
                flush()
        flush()

        for r_idx in range(len(runs)):
            is_rk, grp, ops_r = runs[r_idx]
            if not is_rk or grp is None:
                continue
            kept: list[sc.Op] = []
            for op in ops_r:
                op_in = {a.val for a in op.args if isinstance(a, sc.Val)}
                pure_in = (
                    not op.aliases
                    and not any(isinstance(deriv.value.values[v], sc.Hbm) for v in op.outs)
                    and op_in <= ext_in_vals
                )
                target_r: int | None = None
                if pure_in:
                    pos_o = occ_pos[op.id]
                    for prev_i in range(r_idx):
                        p_rk, p_grp, p_ops = runs[prev_i]
                        if p_rk and p_grp == grp and any(occ_pos[po.id] > pos_o for po in p_ops):
                            target_r = prev_i
                            break
                if target_r is not None:
                    runs[target_r][2].append(op)
                else:
                    kept.append(op)
            runs[r_idx] = (is_rk, grp, kept)

        ordered: list[sc.OpId] = []
        any_witnessed = False
        for is_ranked, _grp, run in runs:
            if is_ranked:
                any_witnessed = True
                ordered.extend(op.id for op in sorted(run, key=lambda o: occ_pos[o.id]))
            else:
                ordered.extend(op.id for op in run)
        if not any_witnessed:
            return None
        target_order = tuple(ordered)
        if (err := validate_ranked_order(stmts, target_order)) is not None:
            return err
        ctrl_slots: list[tuple[sc.OpId, int]] = []
        if ctrls and tm0 is not None:
            c_ens: list[int] = []
            for c_st in ctrls:
                c_ops = [o.id for o in collect_ops((c_st,)) if int(o.id) in tm0.ends]
                c_ens.append(max((op_end_tick(o) for o in c_ops), default=0))
            by_oid = {op.id: op for op in direct_ops}
            slot_map: dict[sc.OpId, int] = {}
            for oid in target_order:
                if oid in peeled_ops:
                    continue
                op = by_oid[oid]
                op_in = {a.val for a in op.args if isinstance(a, sc.Val)}
                pure_in = (
                    not op.aliases
                    and not any(isinstance(deriv.value.values[v], sc.Hbm) for v in op.outs)
                    and op_in <= ext_in_vals
                )
                if not pure_in:
                    continue
                st_t = op_start_tick(oid)
                slot = next((ci for ci, ce in enumerate(c_ens) if ce > 0 and st_t < ce), len(ctrls))
                slot_map[oid] = slot
            if slot_map:
                c_uses = [collect_uses((c,)) for c in ctrls]
                dm_cap_pin = leg.pinned_dm_budget(machine)
                n_c0 = len(ctrls)
                pinned = [0] * n_c0

                def op_dm_slice_bytes(op: sc.Op) -> int:
                    tot = 0
                    for v in op.outs:
                        vt = deriv.value.values.get(v)
                        if isinstance(vt, sc.Dm):
                            tot += vt.slice_size()
                        elif isinstance(vt, sc.Scaled):
                            if isinstance(vt.data, sc.Dm):
                                tot += vt.data.slice_size()
                            if isinstance(vt.scale, sc.Dm):
                                tot += vt.scale.slice_size()
                    return tot

                use_span: dict[sc.OpId, tuple[int, int, int]] = {}
                for oid in slot_map:
                    op = by_oid[oid]
                    dm_b = op_dm_slice_bytes(op)
                    outs_s = set(op.outs)
                    used_cs = [ci for ci in range(n_c0) if outs_s & c_uses[ci]]
                    if not used_cs or dm_b <= 0:
                        continue
                    lo_c, hi_c = used_cs[0], used_cs[-1]
                    use_span[oid] = (lo_c, hi_c, dm_b)
                    for ci in range(lo_c, hi_c + 1):
                        pinned[ci] += dm_b
                for oid in sorted(
                    use_span,
                    key=lambda o: (slot_map[o], use_span[o][0], use_span[o][2]),
                ):
                    lo_c, _hi_c, dm_b = use_span[oid]
                    sl = min(slot_map[oid], lo_c)
                    while sl < lo_c and any(
                        pinned[ci] + dm_b > dm_cap_pin for ci in range(sl, lo_c)
                    ):
                        sl += 1
                    slot_map[oid] = sl
                    for ci in range(sl, lo_c):
                        pinned[ci] += dm_b
                ctrl_slots = [(oid, slot_map[oid]) for oid in target_order if oid in slot_map]
            has_peeled = any(o.id in peeled_ops for o in direct_ops)
            if len(distinct_grps) > 1 or (distinct_grps and has_peeled):
                c_pos = [i for i, st in enumerate(stmts) if not isinstance(st, sc.Empty | sc.Op)]
                o_pos = {st.id: i for i, st in enumerate(stmts) if isinstance(st, sc.Op)}
                c_defs = [collect_defs((c,)) for c in ctrls]
                n_c = len(ctrls)
                op_slot: list[int] = []
                for oid in target_order:
                    op = by_oid[oid]
                    op_in = {a.val for a in op.args if isinstance(a, sc.Val)}
                    min_ci = 0
                    for j in range(n_c):
                        if op_in & c_defs[j]:
                            min_ci = j + 1
                    if oid in slot_map:
                        op_slot.append(max(min_ci, min(n_c, slot_map[oid])))
                    else:
                        orig_ci = sum(1 for cp in c_pos if o_pos[oid] > cp)
                        op_slot.append(max(min_ci, orig_ci))
                for i in range(len(op_slot) - 2, -1, -1):
                    if target_order[i] in slot_map:
                        continue
                    if op_slot[i] > op_slot[i + 1]:
                        op = by_oid[target_order[i]]
                        op_in = {a.val for a in op.args if isinstance(a, sc.Val)}
                        min_ci = 0
                        for j in range(n_c):
                            if op_in & c_defs[j]:
                                min_ci = j + 1
                        if op_slot[i + 1] >= min_ci:
                            op_slot[i] = op_slot[i + 1]
                slot_by_id = {oid: sl for oid, sl in zip(target_order, op_slot, strict=True)}
                prod_in_blk = {v: o.id for o in direct_ops for v in o.outs}
                for oid in target_order:
                    op = by_oid[oid]
                    dep_sl = max(
                        (
                            slot_by_id[p]
                            for a in op.args
                            if isinstance(a, sc.Val)
                            and (p := prod_in_blk.get(a.val)) is not None
                            and p in slot_by_id
                        ),
                        default=0,
                    )
                    if dep_sl > slot_by_id[oid]:
                        slot_by_id[oid] = dep_sl
                op_slot = [slot_by_id[oid] for oid in target_order]
                buckets: list[list[sc.Op]] = [[] for _ in range(n_c + 1)]
                for oid, sl_i in zip(target_order, op_slot, strict=True):
                    buckets[sl_i].append(by_oid[oid])
                merged_slots: list[sc.OpId] = []
                for b_ops in buckets:
                    b_grps = {
                        occ_grp[o.id] for o in b_ops if o.id not in peeled_ops and o.id in occ_grp
                    }
                    b_has_p = any(o.id in peeled_ops for o in b_ops)
                    if (len(b_grps) > 1 or (b_grps and b_has_p)) and (
                        m_ord := kahn_merge_flat(b_ops)
                    ) is not None:
                        merged_slots.extend(m_ord)
                    else:
                        merged_slots.extend(o.id for o in b_ops)
                cand_ord = tuple(merged_slots)
                if validate_ranked_order(stmts, cand_ord) is None:
                    target_order = cand_ord
        return apply_rule(rw.Reorder(scope, target_order, tuple(ctrl_slots)))

    if (err := reorder_scopes(deriv.value.body, "")) is not None:
        return Err(err)

    return Ok(deriv)
