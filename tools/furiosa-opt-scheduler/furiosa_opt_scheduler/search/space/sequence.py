"""Axis 1 (`Sequence`) monadic spaces: `loop_nests`, `fold_tiles`, `hoistable_ops`, `shift_caps`."""

from __future__ import annotations

from ...cost.events import fold_trips
from ...ir import work
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.schedule import rewrite as rw
from ...ir.schedule.algebra import iter_folds
from ...ir.schedule.rewrite.common import collect_ops, collect_uses, next_val_id
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ...result import Derivation, Ok
from ...space import Space
from . import legality as leg
from . import operand as opd
from .proof import Envelope, Funnel, Proof, dedup_space, pure_space
from .reduce_tile import reduce_tile_rewrites, spill_fission_cuts
from .tiles import FoldInfo, collect_folds, fold_tiles, value_tile_error

__all__ = [
    "FoldInfo",
    "collect_folds",
    "fold_tiles",
    "hoistable_ops",
    "loop_nests",
    "outer_hoist_shifts",
    "shift_caps",
    "value_tile_error",
]


def loop_nests(
    ir0: sc.ScheduleIr,
    visa: VisaIr,
    mach: Machine,
    envelope: Envelope | None = None,
) -> Space[Derivation[sc.ScheduleIr, rw.Rewrite], Proof]:
    def topo_key(ir: sc.ScheduleIr) -> tuple[object, ...]:
        def walk(stmts: tuple[sc.Stmt, ...]) -> tuple[object, ...]:
            out: list[object] = []
            for st in stmts:
                match st:
                    case sc.Empty(out=v):
                        out.append(("E", int(v)))
                    case sc.Op(id=oid, op=name, args=args, outs=outs):
                        uses = tuple(int(a.val) for a in args if isinstance(a, sc.Val))
                        out.append(("O", int(oid), name, uses, tuple(int(o) for o in outs)))
                    case sc.Fold(axis=ax, tile=tl, start=s, end=e, body=b):
                        out.append(("F", ax, tl, repr(s), repr(e), walk(b)))
                    case sc.Branch(axis=ax, threshold=th, then_body=tb, else_body=eb):
                        out.append(("B", ax, th, walk(tb), walk(eb)))
            return tuple(out)

        return walk(ir.body)

    def expand(
        deriv: Derivation[sc.ScheduleIr, rw.Rewrite],
    ) -> Space[Derivation[sc.ScheduleIr, rw.Rewrite], Proof]:
        ir, rules = deriv.value, list[rw.Rewrite]()
        ax_n, pair_n = dict[str, int](), dict[str, int]()

        def scan(stmts: tuple[sc.Stmt, ...]) -> None:
            for i, st in enumerate(stmts):
                if isinstance(st, sc.Fold):
                    idx = ax_n.get(st.axis, 0)
                    ax_n[st.axis] = idx + 1
                    if (
                        i + 1 < len(stmts)
                        and isinstance(nxt := stmts[i + 1], sc.Fold)
                        and nxt.axis == st.axis
                        and nxt.tile == st.tile
                    ):
                        pidx = pair_n.get(st.axis, 0)
                        pair_n[st.axis] = pidx + 1
                        rules.append(rw.Fuse(axis=st.axis, index=pidx))
                    if len(st.body) >= 2 and not (
                        envelope is not None
                        and st.tile is not None
                        and envelope.max_extent(st.axis, st.tile) <= st.tile
                    ):
                        rules.extend(spill_fission_cuts(ir, st, idx, mach))
                    if len(st.body) == 1 and isinstance(st.body[0], sc.Fold):
                        rules.append(rw.Interchange(outer=st.axis, inner=st.body[0].axis))
                    scan(st.body)
                elif isinstance(st, sc.Branch):
                    scan(st.then_body)
                    scan(st.else_body)

        scan(ir.body)
        rules.extend(reduce_tile_rewrites(ir, visa, mach))
        out, reasons = [deriv], list[str]()
        for rule in rules:
            res = deriv.step(rule, lambda cur, r=rule: rw.apply(cur, r, mach))
            out.append(res.value) if isinstance(res, Ok) else reasons.append(
                f"{res.error.rule}:{res.error.reason}"
            )
        if envelope is not None:
            for d_cand in list(out):
                c_ir = d_cand.value
                c_folds = list(iter_folds(c_ir.body))
                ax_groups: dict[str, list[tuple[int, int, int]]] = {}
                ax_seen: dict[str, int] = {}
                for fid, cf in enumerate(c_folds):
                    if cf.tile is None:
                        continue
                    c_idx = ax_seen.get(cf.axis, 0)
                    ax_seen[cf.axis] = c_idx + 1
                    ax_groups.setdefault(cf.axis, []).append((fid, c_idx, cf.tile))
                for ax, flist in ax_groups.items():
                    max_e = envelope.max_extent(ax, flist[0][2])
                    big_ts = sorted(
                        {
                            t_v
                            for fid, _ci, cur_t in flist
                            for t_v in fold_tiles(c_ir, fid, envelope, mach, visa=visa).items
                            if t_v > cur_t and t_v <= max_e
                        }
                    )
                    for t_big in big_ts:
                        d_br = d_cand
                        ok_br = True
                        for fid, c_idx, cur_t in flist:
                            if (
                                t_big in fold_tiles(c_ir, fid, envelope, mach, visa=visa).items
                                and t_big != cur_t
                            ):
                                stp = d_br.step(
                                    rw.Tile(ax, t_big, c_idx),
                                    lambda cur, a=ax, tb=t_big, ci=c_idx: rw.apply(
                                        cur, rw.Tile(a, tb, ci), mach
                                    ),
                                )
                                if isinstance(stp, Ok):
                                    d_br = stp.value
                                else:
                                    ok_br = False
                                    break
                        if not ok_br:
                            continue
                        n_ins = 0
                        for op in collect_ops(d_br.value.body):
                            if (
                                op.is_transfer
                                and isinstance(op.method, mt.SwitchMethod)
                                and len(op.args) == 1
                                and isinstance(op.args[0], sc.Val)
                                and len(op.outs) == 1
                                and isinstance(s_vt := d_br.value.values.get(op.args[0].val), sc.Dm)
                                and isinstance(d_vt := d_br.value.values.get(op.outs[0]), sc.Trf)
                                and not leg.trf_switch_legal(s_vt, d_vt, mach)
                                and (rdm := leg.route_dm_for_trf(s_vt, d_vt, mach)) is not None
                            ):
                                b_rule = rw.InsertTransfer(
                                    op.args[0].val,
                                    (op.id,),
                                    next_val_id(d_br.value),
                                    rdm,
                                    mt.TdmaMethod(),
                                )
                                stp_b = d_br.step(
                                    b_rule,
                                    lambda cur, r=b_rule: rw.apply(cur, r, mach),
                                )
                                if isinstance(stp_b, Ok):
                                    d_br = stp_b.value
                                    n_ins += 1
                        if n_ins > 0:
                            out.append(d_br)
        return Space.of(
            out, Proof(funnel=Funnel(raw=len(rules), valid=len(out)), reasons=tuple(reasons))
        )

    return dedup_space(pure_space(Derivation(ir0)).bind(expand), lambda d: topo_key(d.value))


def hoistable_ops(ir: sc.ScheduleIr) -> frozenset[sc.OpId]:
    ops_by = {op.id: op for op in collect_ops(ir.body)}
    return frozenset(
        oid
        for info in collect_folds(ir)
        for oid in info.direct_op_ids
        if not (op := ops_by[oid]).aliases
        and not any(isinstance(ir.values[v], sc.Vrf | sc.Trf) for v in op.outs)
        and not any(
            (isinstance(a, sc.Idx) and isinstance(a.index, sc.Loop) and a.index.var == info.var)
            or (isinstance(a, sc.Val) and a.val in info.def_ids)
            for a in op.args
        )
        and not any(
            info.tile_sym in ir.values[v].axes()
            or info.axis in ir.values[v].axes()
            or v in info.carry_results
            for v in op.outs
        )
    )


def shift_caps(ir: sc.ScheduleIr, visa: VisaIr, envelope: Envelope) -> dict[sc.OpId, int]:
    ops = collect_ops(ir.body)
    ops_by, prod_of = {op.id: op for op in ops}, {v: op.id for op in ops for v in op.outs}
    caps, hoist_set = {op.id: 0 for op in ops}, hoistable_ops(ir)

    def blocked(op: sc.Op, *, allow_ct: bool = False, vrf_ok: bool = False) -> bool:
        ow = visa.ops.get(op.id)
        hbm_out = any(isinstance(ir.values[v], sc.Hbm) for v in op.outs)
        link_ok = (
            op.is_transfer
            and allow_ct
            and isinstance(op.method, mt.PdmaMethod | mt.TdmaMethod)
            and ow is not None
            and any(isinstance(it, work.Link) for it in ow.items)
        )
        return (
            bool(op.aliases)
            or (hbm_out and not link_ok)
            or (not vrf_ok and any(isinstance(ir.values[v], sc.Vrf) for v in op.outs))
            or (
                not allow_ct
                if op.is_contract
                else (ow is not None and any(isinstance(it, work.Dpe) for it in ow.items))
            )
        )

    folds = collect_folds(ir)
    for info, raw_f in zip(folds, iter_folds(ir.body), strict=True):
        if not isinstance(raw_f.start, sc.Start) or not isinstance(raw_f.end, sc.End):
            continue
        if info.tile is not None:
            min_ext = envelope.min_extent(info.axis, info.tile)
            if (
                fold_trips(raw_f, {info.axis: min_ext}, {}, ir) < 2
                or envelope.max_extent(info.axis, info.tile) <= info.tile
            ):
                continue
            bdefs = (
                frozenset(v for o in info.direct_op_ids for v in ops_by[o].outs) | info.carry_params
            )
            fcons: dict[sc.ValId, list[sc.Op]] = {}
            for oid in info.direct_op_ids:
                for v in opd.op_vals(cop := ops_by[oid]):
                    fcons.setdefault(v, []).append(cop)
            body_half_vrf = any(
                (ow := visa.ops.get(oid)) is not None and ow.scratch.vrf > 4096
                for oid in info.direct_op_ids
            )
            prefix, ct_ids = set[sc.OpId](), set[sc.OpId]()
            for depth in range(12):
                added: list[sc.OpId] = []
                for oid in info.direct_op_ids:
                    if oid in prefix:
                        continue
                    op, vargs = ops_by[oid], opd.op_vals(ops_by[oid])
                    cops = [c for v in op.outs for c in fcons.get(v, ())]
                    vrf_ok = (
                        bool(cops)
                        and (not body_half_vrf or len(cops) == 1)
                        and all(not any(v in info.carry_results for v in c.outs) for c in cops)
                    )
                    if (
                        blocked(op, allow_ct=bool(cops), vrf_ok=vrf_ok)
                        or any(v in info.carry_results for v in op.outs)
                        or any(v in info.carry_params for v in vargs)
                    ):
                        continue
                    if depth == 0:
                        has_i = any(
                            isinstance(a, sc.Idx)
                            and isinstance(a.index, sc.Loop)
                            and a.index.var == info.var
                            for a in op.args
                        )
                        if (has_i or (vrf_ok and not body_half_vrf)) and not (bdefs & set(vargs)):
                            added.append(oid)
                    else:
                        prods = [prod_of.get(v) for v in vargs if v in bdefs]
                        if (
                            prods
                            and not (op.is_transfer and any(p in ct_ids for p in prods))
                            and any(p in prefix for p in prods)
                            and all(p in prefix or p in hoist_set for p in prods)
                        ):
                            added.append(oid)
                if not added:
                    break
                prefix.update(added)
                ct_ids.update(
                    o
                    for o in added
                    if ops_by[o].is_contract
                    or any(prod_of.get(v) in ct_ids for v in opd.op_vals(ops_by[o]))
                )
            pre_ct: set[sc.OpId] = set()
            all_ct = ct_ids | {o for o in info.direct_op_ids if ops_by[o].is_contract}
            if all_ct and min_ext >= 3 * info.tile:
                q = [
                    p
                    for cid in all_ct
                    for v in opd.op_vals(ops_by[cid])
                    if (p := prod_of.get(v)) is not None and p not in all_ct and p not in hoist_set
                ]
                seen: set[sc.OpId] = set()
                while q:
                    if (cur := q.pop()) in seen:
                        continue
                    seen.add(cur)
                    if cur in prefix and not any(
                        isinstance(ir.values[v], sc.Vrf) for v in ops_by[cur].outs
                    ):
                        pre_ct.add(cur)
                    q.extend(
                        p
                        for v in opd.op_vals(ops_by[cur])
                        if (p := prod_of.get(v)) is not None
                        and p not in seen
                        and p not in all_ct
                        and p not in hoist_set
                    )
                for oid in prefix:
                    if oid not in pre_ct and any(
                        isinstance(ir.values[v], sc.Vrf) for v in ops_by[oid].outs
                    ):
                        cops = [c for v in ops_by[oid].outs for c in fcons.get(v, ())]
                        if cops and all(c.id in pre_ct for c in cops):
                            pre_ct.add(oid)
            for oid in prefix:
                caps[oid] = max(caps[oid], 2 if oid in pre_ct else 1)
        else:
            min_ext = envelope.min_extent(info.axis, 1)
            if fold_trips(raw_f, {info.axis: min_ext}, {}, ir) < 2:
                continue
            bdefs = (
                frozenset(v for o in info.direct_op_ids for v in ops_by[o].outs) | info.carry_params
            )
            fcons: dict[sc.ValId, list[sc.Op]] = {}
            for oid in info.direct_op_ids:
                for v in opd.op_vals(cop := ops_by[oid]):
                    fcons.setdefault(v, []).append(cop)
            for oid in info.direct_op_ids:
                op, vargs = ops_by[oid], opd.op_vals(ops_by[oid])
                cops = [c for v in op.outs for c in fcons.get(v, ())]
                has_i = any(
                    isinstance(a, sc.Idx)
                    and isinstance(a.index, sc.Loop)
                    and a.index.var == info.var
                    for a in op.args
                )
                if (
                    has_i
                    and cops
                    and not (bdefs & set(vargs))
                    and not blocked(op, allow_ct=True)
                    and not any(v in info.carry_results for v in op.outs)
                    and not any(v in info.carry_params for v in vargs)
                ):
                    caps[oid] = max(caps[oid], 1)
            if info.depth != 0:
                continue
            big_dm_lim = leg.large_dm_scratch_limit()
            big_pos = next(
                (
                    i
                    for i, st in enumerate(raw_f.body)
                    if isinstance(st, sc.Op)
                    and (ow := visa.ops.get(st.id)) is not None
                    and ow.scratch.slice_dm > big_dm_lim
                ),
                None,
            )
            post_big_uses: frozenset[sc.ValId] = (
                frozenset(collect_uses(raw_f.body[big_pos:]))
                if big_pos is not None
                else frozenset()
            )
            for oid in (
                *info.direct_op_ids,
                *(
                    oid
                    for ch in folds
                    if ch.parent == info.fold_id
                    for oid in ch.direct_op_ids
                    if oid in hoist_set
                ),
            ):
                op = ops_by[oid]
                if (
                    not blocked(op)
                    and all(v in ir.inputs for v in opd.op_vals(op))
                    and not (set(op.outs) & post_big_uses)
                ):
                    caps[oid] = max(caps[oid], 1)
    return caps


def outer_hoist_shifts(
    ir: sc.ScheduleIr, caps: dict[sc.OpId, int], hoistable: frozenset[sc.OpId]
) -> frozenset[sc.OpId]:
    folds = collect_folds(ir)
    by_id, ops_by = {f.fold_id: f for f in folds}, {o.id: o for o in collect_ops(ir.body)}
    return frozenset(
        oid
        for f in folds
        if f.depth == 1
        and f.parent is not None
        and by_id[f.parent].depth == 0
        and by_id[f.parent].tile is None
        for oid in f.direct_op_ids
        if oid in hoistable
        and caps.get(oid, 0) > 0
        and all(v in ir.inputs for v in opd.op_vals(ops_by[oid]))
    )
