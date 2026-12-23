"""SSA dataflow, loop-carry, `Op.aliases` WAR `Precedence`, and `Coupling` builders."""

from __future__ import annotations

from ...ir.schedule.algebra import iter_folds
from ...ir.schedule.ir import (
    Branch,
    Count,
    Dm,
    Fold,
    Hbm,
    Idx,
    Op,
    OpId,
    Scaled,
    ScheduleIr,
    Stmt,
    Trf,
    Val,
    ValId,
    Vrf,
)
from ...ir.schedule.rewrite.common import collect_ops
from .law import Coupling, CouplingKind, Precedence, ShiftScope
from .model import Variables

__all__ = ["build_couplings", "build_precedences"]


def build_precedences(
    schedule: ScheduleIr,
    ops: tuple[Op, ...],
    vars_p: Variables,
    trf_cap: int = 64 * 1024,
    big_scratch: tuple[frozenset[int], frozenset[int]] = (frozenset(), frozenset()),
) -> tuple[Precedence, ...]:
    """Builds SSA dataflow, loop-carry, and `Op.aliases` WAR hazard `Precedence` constraints."""
    seq_v = vars_p.sequence
    edge_by_pair = {
        (int(e.producer), int(e.consumer)): int(e.id)
        for e in vars_p.tensor.edges
        if e.producer is not None
    }
    prod_of: dict[ValId, int] = {v: int(op.id) for op in ops for v in op.outs}
    folds = tuple(iter_folds(schedule.body))
    carry_in_map: dict[ValId, ValId] = {c.param: c.init for f in folds for c in f.carries}
    carry_out_map: dict[ValId, ValId] = {c.out: c.result for f in folds for c in f.carries}

    def resolve_prod(vid: ValId) -> int | None:
        cur, seen = vid, set[ValId]()
        while cur not in prod_of and cur not in seen:
            seen.add(cur)
            if cur in carry_in_map:
                cur = carry_in_map[cur]
            elif cur in carry_out_map:
                cur = carry_out_map[cur]
            else:
                return None
        return prod_of.get(cur)

    def edge_scope(src: int, dst: int) -> ShiftScope:
        s_in = OpId(src) in seq_v.inner_shift
        d_in = OpId(dst) in seq_v.inner_shift
        s_f = seq_v.fold_of.get(OpId(src))
        d_f = seq_v.fold_of.get(OpId(dst))
        if s_in and not d_in:
            return ShiftScope.PRODUCER if s_f == d_f else ShiftScope.CONSUMER
        if s_in and d_in and s_f != d_f:
            return ShiftScope.NONE
        if d_in and not s_in and (s_f != d_f or seq_v.shift_max.get(OpId(src), 0) > 0):
            return ShiftScope.PRODUCER
        return ShiftScope.BOTH

    def needs_rf_war(vt: object) -> bool:
        inner = vt.data if isinstance(vt, Scaled) else vt
        if isinstance(inner, Vrf):
            return True
        return isinstance(inner, Trf) and 2 * inner.slice_size() >= trf_cap

    def is_ping_pong_trf(vt: object) -> bool:
        inner = vt.data if isinstance(vt, Scaled) else vt
        return isinstance(inner, Trf) and 2 * inner.slice_size() < trf_cap

    rf_prods = frozenset(
        int(op.id)
        for op in ops
        if any(needs_rf_war(schedule.values[v]) for v in op.outs)
    )
    dm_prods = frozenset(
        int(op.id)
        for op in ops
        if any(
            isinstance(vt := schedule.values[v], Dm)
            or (isinstance(vt, Scaled) and isinstance(vt.data, Dm))
            for v in op.outs
        )
    )
    pp_trf_prods = frozenset(
        int(op.id)
        for op in ops
        if any(is_ping_pong_trf(schedule.values[v]) for v in op.outs)
    )
    first_pp_cons: dict[int, int] = {}
    for op in ops:
        for a in op.args:
            if (
                isinstance(a, Val)
                and (p := resolve_prod(a.val)) is not None
                and p in pp_trf_prods
                and p != int(op.id)
                and p not in first_pp_cons
            ):
                first_pp_cons[p] = int(op.id)
    seen_p: dict[tuple[int, int], Precedence] = {}
    guarded_p: list[Precedence] = []

    def add_p(
        src: int, dst: int, dist: int, cons_layouts: frozenset[int] | None = None
    ) -> None:
        if src == dst and dist == 0:
            return
        key = (src, dst)
        eid = edge_by_pair.get(key)
        sc_e = edge_scope(src, dst)
        rf_w = dist == 0 and src != dst and src in rf_prods and sc_e is ShiftScope.BOTH
        dm_w = (
            src != dst
            and (src in dm_prods or first_pp_cons.get(src) == dst)
            and (dist > 0 or sc_e in (ShiftScope.BOTH, ShiftScope.PRODUCER))
        )
        cand = Precedence(
            src, dst, eid, dist, sc_e, rf_war=rf_w, consumer_layouts=cons_layouts, dm_war=dm_w
        )
        if cons_layouts is not None:
            if key not in seen_p or seen_p[key].distance > dist:
                guarded_p.append(cand)
            return
        if key not in seen_p or dist < seen_p[key].distance:
            seen_p[key] = cand

    readers: dict[ValId, list[int]] = {}
    for op in ops:
        oid = int(op.id)
        for a in op.args:
            if isinstance(a, Val):
                readers.setdefault(a.val, []).append(oid)
                if (p := resolve_prod(a.val)) is not None:
                    add_p(p, oid, 0)
            elif isinstance(a, Idx) and isinstance(a.index, Count):
                readers.setdefault(a.index.value, []).append(oid)
                if (p := resolve_prod(a.index.value)) is not None:
                    add_p(p, oid, 0)
        op_lays = vars_p.tensor.layouts.get(op.id, ())
        src_lays: dict[ValId, list[int]] = {}
        for lu, lc in enumerate(op_lays):
            if lc.source is not None:
                src_lays.setdefault(lc.source, []).append(lu)
        for src_v, l_idxs in src_lays.items():
            readers.setdefault(src_v, []).append(oid)
            if (p := resolve_prod(src_v)) is not None:
                guard = None if len(l_idxs) == len(op_lays) else frozenset(l_idxs)
                add_p(p, oid, 0, guard)
        for ai, _oi in op.aliases:
            if ai < len(op.args) and isinstance(arg := op.args[ai], Val):
                for prev_r in readers.get(arg.val, ()):
                    if prev_r != oid:
                        add_p(prev_r, oid, 0)

    ext_inputs = frozenset(schedule.inputs)
    pure_in_ops = frozenset(
        int(op.id)
        for op in ops
        if not op.aliases
        and not any(isinstance(schedule.values[v], Hbm) for v in op.outs)
        and all(a.val in ext_inputs for a in op.args if isinstance(a, Val))
    )

    def add_ctrl_barriers(stmts: tuple[Stmt, ...]) -> None:
        before_ops: list[int] = []
        seen_ctrl = False
        for st in stmts:
            if isinstance(st, Op):
                if seen_ctrl:
                    cid = int(st.id)
                    for b_op in before_ops:
                        if (
                            (b_op, cid) not in seen_p
                            and b_op not in pure_in_ops
                            and cid not in pure_in_ops
                        ):
                            seen_p[(b_op, cid)] = Precedence(
                                b_op, cid, None, 0, ShiftScope.BOTH, barrier=True
                            )
                else:
                    before_ops.append(int(st.id))
            elif isinstance(st, Fold):
                seen_ctrl = True
                add_ctrl_barriers(st.body)
            elif isinstance(st, Branch):
                seen_ctrl = True
                add_ctrl_barriers(st.then_body)
                add_ctrl_barriers(st.else_body)

    add_ctrl_barriers(schedule.body)

    for f in folds:
        for b in (f.start, f.end):
            if isinstance(b, Count) and (cp := resolve_prod(b.value)) is not None:
                for body_op in collect_ops(f.body):
                    add_p(cp, int(body_op.id), 0)
        for c in f.carries:
            if (rp := resolve_prod(c.result)) is not None:
                for cons in readers.get(c.param, ()):
                    if (rp, cons) not in seen_p:
                        add_p(rp, cons, 1)

    f_ops_by_id = [
        frozenset(int(o.id) for o in collect_ops(f.body)) for f in folds if f.tile is not None
    ]
    adj: dict[int, list[int]] = {}
    for s, d in seen_p:
        if seen_p[(s, d)].distance == 0:
            adj.setdefault(s, []).append(d)
    for f_ops in f_ops_by_id:
        ext_in = [
            (s, d) for (s, d), p in seen_p.items()
            if p.distance == 0 and s not in f_ops and d in f_ops and OpId(d) in seq_v.inner_shift
        ]  # fmt: skip
        for ext_p, entry in ext_in:
            stack, vis = [entry], {entry}
            while stack:
                cur = stack.pop()
                for nxt in adj.get(cur, ()):
                    if nxt in f_ops and nxt not in vis:
                        vis.add(nxt)
                        stack.append(nxt)
                        if (ext_p, nxt) not in seen_p:
                            seen_p[(ext_p, nxt)] = Precedence(ext_p, nxt, None, 0, ShiftScope.NONE)
        ext_out = [
            (s, d) for (s, d), p in seen_p.items()
            if p.distance == 0 and s in f_ops and d not in f_ops
        ]  # fmt: skip
        for _exit_p, ext_c in ext_out:
            for member in f_ops:
                if (member, ext_c) not in seen_p:
                    seen_p[(member, ext_c)] = Precedence(member, ext_c, None, 0, ShiftScope.NONE)
    # Preserve same-block relative order across nested `Fold`/`Branch` barriers (cannot reorder),
    # while allowing pure input-only ops to hoist across sibling folds under shift-partition rank.
    def emit_blk_barrier(p_o: int, c_o: int) -> None:
        if (p_o, c_o) in seen_p or p_o in pure_in_ops or c_o in pure_in_ops:
            return
        seen_p[(p_o, c_o)] = Precedence(p_o, c_o, None, 0, ShiftScope.BOTH, barrier=True)

    def add_block_barriers(stmts: tuple[Stmt, ...]) -> None:
        prev_run: list[int] = []
        cur_run: list[int] = []
        pre_fold_ops: list[int] = []
        seen_barrier = False
        direct_ids = [int(st.id) for st in stmts if isinstance(st, Op)]
        for st in stmts:
            if isinstance(st, Op):
                cur_run.append(int(st.id))
            elif isinstance(st, Fold):
                if cur_run:
                    if seen_barrier:
                        for p_o in prev_run:
                            for c_o in cur_run:
                                emit_blk_barrier(p_o, c_o)
                    pre_fold_ops.extend(cur_run)
                    prev_run = cur_run
                    cur_run = []
                # Unshifted ops syntactically before `st` execute before `st` in emitted Rust.
                fold_body_ops = [int(o.id) for o in collect_ops(st.body)]
                for p_o in pre_fold_ops:
                    for f_o in fold_body_ops:
                        if (p_o, f_o) not in seen_p:
                            seen_p[(p_o, f_o)] = Precedence(
                                p_o, f_o, None, 0, ShiftScope.PRODUCER, barrier=True
                            )
                seen_barrier = True
                add_block_barriers(st.body)
            elif isinstance(st, Branch):
                if cur_run:
                    if seen_barrier:
                        for p_o in prev_run:
                            for c_o in cur_run:
                                emit_blk_barrier(p_o, c_o)
                    pre_fold_ops.extend(cur_run)
                    prev_run = cur_run
                    cur_run = []
                seen_barrier = True
                add_block_barriers(st.then_body)
                add_block_barriers(st.else_body)
        if seen_barrier and prev_run and cur_run:
            for p_o in prev_run:
                for c_o in cur_run:
                    emit_blk_barrier(p_o, c_o)
        if seen_barrier and any(seq_v.shift_max.get(OpId(o), 0) > 0 for o in direct_ids):
            for i_a, oa in enumerate(direct_ids):
                if oa in pure_in_ops:
                    continue
                sa = seq_v.shift_max.get(OpId(oa), 0)
                for ob in direct_ids[i_a + 1 :]:
                    if ob in pure_in_ops:
                        continue
                    sb = seq_v.shift_max.get(OpId(ob), 0)
                    if (sa > 0 or sb > 0) and (oa, ob) not in seen_p and (ob, oa) not in seen_p:
                        seen_p[(oa, ob)] = Precedence(
                            oa, ob, None, 0, ShiftScope.BOTH, shift_barrier=True
                        )

    add_block_barriers(schedule.body)

    big_vrf_ops, big_dm_ops = big_scratch
    if big_vrf_ops or big_dm_ops:
        vrf_adj: dict[int, list[int]] = {}
        for (p_src, p_dst), pr in seen_p.items():
            if pr.distance == 0 and not pr.barrier and not pr.shift_barrier:
                vrf_adj.setdefault(p_src, []).append(p_dst)
        for g in guarded_p:
            if g.distance == 0:
                vrf_adj.setdefault(g.producer, []).append(g.consumer)

        def reach_from(src_id: int) -> set[int]:
            seen_r: set[int] = set()
            st_r = list(vrf_adj.get(src_id, ()))
            while st_r:
                cur = st_r.pop()
                if cur not in seen_r:
                    seen_r.add(cur)
                    st_r.extend(vrf_adj.get(cur, ()))
            return seen_r

        def add_scratch_barriers(
            big_ids: frozenset[int], prods: tuple[Op, ...], *, check_indirect: bool
        ) -> None:
            for big_id in sorted(big_ids):
                big_f = seq_v.fold_of.get(OpId(big_id))
                reach = reach_from(big_id)
                for vp in prods:
                    vid = int(vp.id)
                    if (
                        vid == big_id
                        or vid in reach
                        or seq_v.fold_of.get(OpId(vid)) != big_f
                        or (big_id, vid) in seen_p
                        or (vid, big_id) in seen_p
                        or big_id in reach_from(vid)
                    ):
                        continue
                    v_readers = [r for out_v in vp.outs for r in readers.get(out_v, ())]
                    if v_readers and all(
                        r in reach or (check_indirect and bool(reach_from(r) & reach))
                        for r in v_readers
                    ):
                        seen_p[(big_id, vid)] = Precedence(
                            big_id, vid, None, 0, ShiftScope.BOTH, barrier=False
                        )

        if big_vrf_ops:
            vrf_prods = tuple(
                op for op in ops if any(isinstance(schedule.values[v], Vrf) for v in op.outs)
            )
            add_scratch_barriers(big_vrf_ops, vrf_prods, check_indirect=False)
        if big_dm_ops:
            dm_lim = 64 * 1024

            def dm_sz(vt: object) -> int:
                if isinstance(vt, Dm):
                    return vt.slice_size()
                if isinstance(vt, Scaled) and isinstance(vt.data, Dm):
                    return vt.data.slice_size()
                return 0

            dm_all: list[Op] = []
            dm_guarded: list[tuple[Op, frozenset[int]]] = []
            for op in ops:
                lcs = vars_p.tensor.layouts.get(op.id, ())
                if lcs:
                    big_ls = frozenset(
                        li
                        for li, lc in enumerate(lcs)
                        if any(dm_sz(lc.out_for(v)) > dm_lim for v in op.outs)
                    )
                    if len(big_ls) == len(lcs):
                        dm_all.append(op)
                    elif big_ls:
                        dm_guarded.append((op, big_ls))
                elif any(dm_sz(schedule.values[v]) > dm_lim for v in op.outs):
                    dm_all.append(op)
            add_scratch_barriers(big_dm_ops, tuple(dm_all), check_indirect=True)
            for big_id in sorted(big_dm_ops):
                big_f = seq_v.fold_of.get(OpId(big_id))
                reach = reach_from(big_id)
                for vp, big_ls in dm_guarded:
                    vid = int(vp.id)
                    if (
                        vid == big_id
                        or vid in reach
                        or seq_v.fold_of.get(OpId(vid)) != big_f
                        or (big_id, vid) in seen_p
                        or (vid, big_id) in seen_p
                        or big_id in reach_from(vid)
                    ):
                        continue
                    v_readers = [r for out_v in vp.outs for r in readers.get(out_v, ())]
                    if v_readers and all(
                        r in reach or bool(reach_from(r) & reach) for r in v_readers
                    ):
                        guarded_p.append(
                            Precedence(
                                big_id,
                                vid,
                                None,
                                0,
                                ShiftScope.BOTH,
                                consumer_layouts=big_ls,
                                barrier=False,
                            )
                        )

    op_pos = {int(op.id): idx for idx, op in enumerate(ops)}
    by_fold_wt: dict[int | None, list[tuple[int, int]]] = {}
    for op in ops:
        oid = int(op.id)
        if (
            oid in pure_in_ops
            and op.is_transfer
            and op.method.kind == "Tdma"
            and seq_v.shift_max.get(op.id, 0) == 0
            and any(
                isinstance(vt := schedule.values[v], Dm)
                or (isinstance(vt, Scaled) and isinstance(vt.data, Dm))
                for v in op.outs
            )
        ):
            c_pos = [
                op_pos[r]
                for out_v in op.outs
                for r in readers.get(out_v, ())
                if r in op_pos
            ]
            if c_pos:
                by_fold_wt.setdefault(seq_v.fold_of.get(op.id), []).append((min(c_pos), oid))
    for w_list in by_fold_wt.values():
        w_list.sort()
        for idx_a, (ca, wa) in enumerate(w_list):
            for cb, wb in w_list[idx_a + 1 :]:
                if ca < cb and (wa, wb) not in seen_p and (wb, wa) not in seen_p:
                    seen_p[(wa, wb)] = Precedence(
                        wa, wb, None, 0, ShiftScope.BOTH, barrier=False
                    )

    final_guarded = tuple(
        g for g in guarded_p if (g.producer, g.consumer) not in seen_p
    )
    return (*seen_p.values(), *final_guarded)


def build_couplings(
    schedule: ScheduleIr,
    ops: tuple[Op, ...],
    hoistable: frozenset[OpId],
    hoist_shift: frozenset[OpId] = frozenset(),
) -> tuple[Coupling, ...]:
    """Emits `HOIST_EQ` for carry pairs and `SHIFT_IMPLIES_HOIST` for outer-shifted child ops."""
    prod_of: dict[ValId, OpId] = {v: op.id for op in ops for v in op.outs}
    eq = tuple(
        Coupling(int(p_in), int(p_res), CouplingKind.HOIST_EQ)
        for f in iter_folds(schedule.body)
        for c in f.carries
        if (p_in := prod_of.get(c.init)) is not None
        and (p_res := prod_of.get(c.result)) is not None
        and p_in != p_res
        and p_in in hoistable
        and p_res in hoistable
    )
    sh = tuple(
        Coupling(int(oid), int(oid), CouplingKind.SHIFT_IMPLIES_HOIST)
        for oid in sorted(hoist_shift)
    )
    cons_by_v: dict[ValId, list[Op]] = {}
    for op in ops:
        for a in op.args:
            if isinstance(a, Val):
                cons_by_v.setdefault(a.val, []).append(op)
    vrf_eq = tuple(
        Coupling(int(op.id), int(cs[0].id), CouplingKind.SHIFT_EQ)
        for op in ops
        if any(isinstance(schedule.values[v], Vrf) for v in op.outs)
        and len(cs := [c for v in op.outs for c in cons_by_v.get(v, ())]) == 1
        and (cs[0].is_contract or cs[0].op == "Encode")
    )
    return (*eq, *sh, *vrf_eq)
