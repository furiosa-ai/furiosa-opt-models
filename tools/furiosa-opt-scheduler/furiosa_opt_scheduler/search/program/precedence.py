"""SSA dataflow, loop-carry, `Op.aliases` WAR `Precedence`, and `Coupling` builders."""

from __future__ import annotations

from ...ir.schedule.algebra import iter_folds
from ...ir.schedule.ir import Op, OpId, ScheduleIr, Val, ValId
from .law import Coupling, CouplingKind, Precedence, ShiftScope
from .model import Variables

__all__ = ["build_couplings", "build_precedences"]


def build_precedences(
    schedule: ScheduleIr, ops: tuple[Op, ...], vars_p: Variables
) -> tuple[Precedence, ...]:
    """Builds SSA dataflow, loop-carry, and `Op.aliases` WAR hazard `Precedence` constraints."""
    seq_v = vars_p.sequence
    edge_by_pair = {(int(e.producer), int(e.consumer)): int(e.id) for e in vars_p.tensor.edges}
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
        if d_in and not s_in and s_f != d_f:
            return ShiftScope.PRODUCER
        return ShiftScope.BOTH

    seen_p: dict[tuple[int, int], Precedence] = {}

    def add_p(src: int, dst: int, dist: int) -> None:
        if src == dst and dist == 0:
            return
        key = (src, dst)
        eid = edge_by_pair.get(key)
        cand = Precedence(src, dst, eid, dist, edge_scope(src, dst))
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
        for ai, _oi in op.aliases:
            if ai < len(op.args) and isinstance(arg := op.args[ai], Val):
                for prev_r in readers.get(arg.val, ()):
                    if prev_r != oid:
                        add_p(prev_r, oid, 0)

    for f in folds:
        for c in f.carries:
            if (rp := resolve_prod(c.result)) is not None:
                for cons in readers.get(c.param, ()):
                    if (rp, cons) not in seen_p:
                        add_p(rp, cons, 1)
    return tuple(seen_p.values())


def build_couplings(
    schedule: ScheduleIr, ops: tuple[Op, ...], hoistable: frozenset[OpId]
) -> tuple[Coupling, ...]:
    """Emits `Coupling(HOIST_EQ)` for paired carry-init and carry-result hoistable ops."""
    prod_of: dict[ValId, OpId] = {v: op.id for op in ops for v in op.outs}
    return tuple(
        Coupling(int(p_in), int(p_res), CouplingKind.HOIST_EQ)
        for f in iter_folds(schedule.body)
        for c in f.carries
        if (p_in := prod_of.get(c.init)) is not None
        and (p_res := prod_of.get(c.result)) is not None
        and p_in != p_res
        and p_in in hoistable
        and p_res in hoistable
    )
