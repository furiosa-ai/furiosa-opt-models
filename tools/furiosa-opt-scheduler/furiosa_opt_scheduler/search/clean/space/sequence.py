"""Axis 1 (`Sequence`) monadic spaces: `loop_nests`, `fold_tiles`, `hoistable_ops`, `shift_caps`."""

from __future__ import annotations

from ....ir import work
from ....ir.schedule import rewrites as rw
from ....ir.schedule.ir import (
    Branch,
    Empty,
    Fold,
    Hbm,
    Idx,
    Loop,
    Op,
    OpId,
    ScheduleIr,
    Stmt,
    Val,
    ValId,
)
from ....ir.schedule.rewrites.common import collect_ops
from ....ir.visa.ir import VisaIr
from ....machine import Machine
from ....result import Derivation, Err, Ok
from ....space import Space
from .proof import Envelope, Funnel, Proof, dedup_space, pure_space
from .tiles import FoldInfo, collect_folds, fold_tiles, value_tile_error

__all__ = [
    "FoldInfo",
    "collect_folds",
    "fold_tiles",
    "hoistable_ops",
    "loop_nests",
    "shift_caps",
    "value_tile_error",
]


def loop_nests(
    schedule: ScheduleIr, visa: VisaIr, machine: Machine
) -> Space[Derivation[ScheduleIr, rw.Rewrite], Proof]:
    """Enumerates legal outer `LoopNest` skeletons via `ir.schedule.rewrites` `Derivation`s."""
    del visa

    def nest_sig(ir: ScheduleIr) -> tuple[tuple[str, int | None, int], ...]:
        return tuple((f.axis, f.tile, len(f.op_ids)) for f in collect_folds(ir))

    def propose_rules(ir: ScheduleIr) -> tuple[rw.Rewrite, ...]:
        rules: list[rw.Rewrite] = []

        def scan(stmts: tuple[Stmt, ...]) -> None:
            ax_seen: dict[str, int] = {}
            pair_seen: dict[str, int] = {}
            for i, st in enumerate(stmts):
                match st:
                    case Fold(axis=ax, tile=t, body=body):
                        idx = ax_seen.get(ax, 0)
                        ax_seen[ax] = idx + 1
                        if (
                            i + 1 < len(stmts)
                            and isinstance(nxt := stmts[i + 1], Fold)
                            and nxt.axis == ax
                            and nxt.tile == t
                        ):
                            pidx = pair_seen.get(ax, 0)
                            pair_seen[ax] = pidx + 1
                            rules.append(rw.Fuse(axis=ax, index=pidx))
                        if len(body) >= 2:
                            for cut in range(1, len(body)):
                                rules.append(rw.Fission(axis=ax, cut=cut, index=idx))
                        if len(body) == 1 and isinstance(body[0], Fold):
                            rules.append(rw.Interchange(outer=ax, inner=body[0].axis))
                        if t is not None and t >= 16 and t % 2 == 0:
                            rules.append(rw.Split(axis=ax, factor=t // 2, index=idx))
                        scan(body)
                    case Branch(then_body=tb, else_body=eb):
                        scan(tb)
                        scan(eb)
                    case Empty() | Op():
                        pass

        scan(ir.body)
        return tuple(rules)

    def expand(
        deriv: Derivation[ScheduleIr, rw.Rewrite],
    ) -> Space[Derivation[ScheduleIr, rw.Rewrite], Proof]:
        rules = propose_rules(deriv.value)
        out: list[Derivation[ScheduleIr, rw.Rewrite]] = [deriv]
        reasons: list[str] = []
        for rule in rules:
            match deriv.step(rule, lambda cur, r=rule: rw.apply(cur, r, machine)):
                case Ok(nxt):
                    out.append(nxt)
                case Err(v):
                    reasons.append(f"{v.rule}:{v.reason}")
        log = Proof(funnel=Funnel(raw=len(rules), valid=len(out)), reasons=tuple(reasons))
        return Space.of(out, log)

    return dedup_space(pure_space(Derivation(schedule)).bind(expand), lambda d: nest_sig(d.value))


def hoistable_ops(schedule: ScheduleIr) -> frozenset[OpId]:
    """Returns native SSA loop-invariant `OpId`s eligible to hoist out of their enclosing `Fold`."""
    ops_by_id = {op.id: op for op in collect_ops(schedule.body)}
    hoist: set[OpId] = set()
    for info in collect_folds(schedule):
        inner_defs = info.def_ids
        for oid in info.direct_op_ids:
            op = ops_by_id[oid]
            if op.aliases:
                continue
            uses_var = any(
                isinstance(a, Idx) and isinstance(a.index, Loop) and a.index.var == info.var
                for a in op.args
            )
            if uses_var or any(isinstance(a, Val) and a.val in inner_defs for a in op.args):
                continue
            out_dep = any(
                info.tile_sym in schedule.values[v].axes() or info.axis in schedule.values[v].axes()
                for v in op.outs
            )
            if not out_dep and not any(v in info.carry_results for v in op.outs):
                hoist.add(oid)
    return frozenset(hoist)


def shift_caps(schedule: ScheduleIr, visa: VisaIr, envelope: Envelope) -> dict[OpId, int]:
    """Returns per-`OpId` shift ceiling (up to 8-stage inner prefix + 1-stage outer prefetch)."""
    ops = collect_ops(schedule.body)
    ops_by_id = {op.id: op for op in ops}
    prod_of: dict[ValId, OpId] = {v: op.id for op in ops for v in op.outs}
    caps: dict[OpId, int] = {op.id: 0 for op in ops}
    hoist_set = hoistable_ops(schedule)

    def is_blocked(op: Op) -> bool:
        if op.aliases or op.op == "Contract":
            return True
        if any(isinstance(schedule.values[v], Hbm) for v in op.outs):
            return True
        ow = visa.ops.get(op.id)
        return ow is not None and any(isinstance(it, work.Dpe) for it in ow.items)

    for info in collect_folds(schedule):
        if info.tile is not None:
            if envelope.max_extent(info.axis, info.tile) <= info.tile:
                continue
            direct_outs = frozenset(v for oid in info.direct_op_ids for v in ops_by_id[oid].outs)
            body_defs = direct_outs | info.carry_params
            prefix: set[OpId] = set()
            for depth in range(8):
                added: list[OpId] = []
                for oid in info.direct_op_ids:
                    if oid in prefix:
                        continue
                    op = ops_by_id[oid]
                    if is_blocked(op) or any(v in info.carry_results for v in op.outs):
                        continue
                    val_args = tuple(a.val for a in op.args if isinstance(a, Val))
                    if any(v in info.carry_params for v in val_args):
                        continue
                    if depth == 0:
                        has_idx = any(
                            isinstance(a, Idx)
                            and isinstance(a.index, Loop)
                            and a.index.var == info.var
                            for a in op.args
                        )
                        if has_idx and not any(v in body_defs for v in val_args):
                            added.append(oid)
                    else:
                        local_in = [v for v in val_args if v in body_defs]
                        if (
                            local_in
                            and any(prod_of.get(v) in prefix for v in local_in)
                            and all(
                                prod_of.get(v) in prefix or prod_of.get(v) in hoist_set
                                for v in local_in
                            )
                        ):
                            added.append(oid)
                if not added:
                    break
                prefix.update(added)
            for oid in prefix:
                caps[oid] = max(caps[oid], 1)
        elif info.depth == 0:
            for oid in info.direct_op_ids:
                op = ops_by_id[oid]
                if not is_blocked(op) and all(
                    a.val in schedule.inputs for a in op.args if isinstance(a, Val)
                ):
                    caps[oid] = max(caps[oid], 1)
    return caps
