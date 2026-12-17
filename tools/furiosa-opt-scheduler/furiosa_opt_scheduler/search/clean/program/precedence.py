"""Clean SSA dataflow, loop-carry, `Op.aliases` WAR `Precedence`, and `Coupling` builders."""

from __future__ import annotations

from ....ir.schedule.ir import Branch, Empty, Fold, Op, OpId, ScheduleIr, Stmt, Val, ValId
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
    carry_in_map: dict[ValId, ValId] = {}
    carry_out_map: dict[ValId, ValId] = {}
    carry_back: list[tuple[int, int]] = []

    def scan_carries(stmts: tuple[Stmt, ...]) -> None:
        for st in stmts:
            match st:
                case Fold(carries=carries, body=body):
                    for c in carries:
                        carry_in_map[c.param] = c.init
                        carry_out_map[c.out] = c.result
                    scan_carries(body)
                case Branch(then_body=tb, else_body=eb):
                    scan_carries(tb)
                    scan_carries(eb)
                case Empty() | Op():
                    pass

    scan_carries(schedule.body)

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

    def collect_carry_back(stmts: tuple[Stmt, ...]) -> None:
        for st in stmts:
            match st:
                case Fold(carries=carries, body=body):
                    for c in carries:
                        if (rp := resolve_prod(c.result)) is not None:
                            for cons in readers.get(c.param, ()):
                                carry_back.append((rp, cons))
                    collect_carry_back(body)
                case Branch(then_body=tb, else_body=eb):
                    collect_carry_back(tb)
                    collect_carry_back(eb)
                case Empty() | Op():
                    pass

    collect_carry_back(schedule.body)
    for src, dst in carry_back:
        if (src, dst) not in seen_p:
            add_p(src, dst, 1)
    return tuple(seen_p.values())


def build_couplings(
    schedule: ScheduleIr, ops: tuple[Op, ...], hoistable: frozenset[OpId]
) -> tuple[Coupling, ...]:
    """Emits `Coupling(HOIST_EQ)` for paired carry-init and carry-result hoistable ops."""
    prod_of: dict[ValId, OpId] = {v: op.id for op in ops for v in op.outs}
    out: list[Coupling] = []

    def walk(stmts: tuple[Stmt, ...]) -> None:
        for st in stmts:
            match st:
                case Fold(carries=carries, body=body):
                    for c in carries:
                        p_in, p_res = prod_of.get(c.init), prod_of.get(c.result)
                        if (
                            p_in is not None
                            and p_res is not None
                            and p_in != p_res
                            and p_in in hoistable
                            and p_res in hoistable
                        ):
                            out.append(Coupling(int(p_in), int(p_res), CouplingKind.HOIST_EQ))
                    walk(body)
                case Branch(then_body=tb, else_body=eb):
                    walk(tb)
                    walk(eb)
                case Empty() | Op():
                    pass

    walk(schedule.body)
    return tuple(out)
