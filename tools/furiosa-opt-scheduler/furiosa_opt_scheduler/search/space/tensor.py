"""Axis 2 (`Tensor`) monadic space: def-use worklist propagation over `LayoutChoice`."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

from ...cost.events import Shape
from ...cost.transfer_synth import synth_op_items, synth_transfer_items
from ...ir import mapping as mp
from ...ir import work
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ...space import Space
from . import coordinates as co
from . import operand as opd
from . import route_match as rm
from . import transfer as xf
from .binding import bind_operands
from .factor_space import row_slice_combinations
from .operand import LayoutChoice, layout_key
from .proof import Proof, dedup_space, filter_space, of_space
from .sharding import bcast_fusion_map, bcast_shard_layouts, slice_factor_choices
from .tiles import collect_folds
from .transfer import TransferKind, TransferPlan, dominates_plan, transfer_alternatives

__all__ = [
    "LayoutChoice",
    "TransferKind",
    "TransferPlan",
    "all_tensor_choices",
    "dominates_plan",
    "layout_key",
    "slice_factor_choices",
    "tensor_choices",
    "transfer_alternatives",
]


def build_choices(
    target_ops: tuple[sc.Op, ...] | None,
    ir: sc.ScheduleIr,
    visa: VisaIr,
    shape: Shape,
    mach: Machine,
) -> dict[sc.OpId, Space[LayoutChoice, Proof]]:
    Dm, Trf, Vrf, Scaled = sc.Dm, sc.Trf, sc.Vrf, sc.Scaled
    ctx, all_ops = opd.SpaceCtx(ir, visa, shape, mach), collect_ops(ir.body)
    prod_by_v, op_by_id = {v: c for c in all_ops for v in c.outs}, {o.id: o for o in all_ops}
    uses_of: dict[sc.ValId, list[sc.Op]] = {}
    for cur in all_ops:
        for v in opd.op_vals(cur):
            uses_of.setdefault(v, []).append(cur)
    carry_res = frozenset(v for f in collect_folds(ir) for v in f.carry_results)
    scale_by_op = {p.scale_op: p for p in opd.find_scale_pairs(ir)}
    sf_c: dict[sc.OpId, tuple[LayoutChoice, ...]] = {}
    role_c: dict[sc.OpId, tuple[LayoutChoice, ...]] = {}
    trf_c: dict[sc.OpId, tuple[LayoutChoice, ...]] = {}
    bc_c: dict[opd.StructKey, tuple[sc.Scaled, ...]] = {}
    bf_map = bcast_fusion_map(all_ops, uses_of, ctx)
    rs_map = row_slice_combinations(all_ops, uses_of, ctx)
    versions = opd.ssa_versions(ir)
    chip, ext = mach.chip, dict(shape.axes)
    pkt_b = chip.cluster.switch.packet_bytes

    def get_sf(cur: sc.Op) -> tuple[LayoutChoice, ...]:
        if cur.id not in sf_c:
            sf_c[cur.id] = slice_factor_choices(cur, ir, visa, shape, mach)
        return sf_c[cur.id]

    def get_bc(vt: sc.Scaled) -> tuple[sc.Scaled, ...]:
        vk = opd.value_key(vt)
        if vk not in bc_c:
            bc_c[vk] = bcast_shard_layouts(vt, ir, shape, mach)
        return bc_c[vk]

    def up_sharded(start_v: sc.ValId) -> tuple[sc.ValueType, ...]:
        seen_v, q, res = set[sc.ValId](), deque([start_v]), list[sc.ValueType]()
        while q:
            if (cv := q.popleft()) in seen_v or (p := prod_by_v.get(cv)) is None:
                continue
            seen_v.add(cv)
            res.extend(sh.out_layout for sh in get_sf(p))
            if (av := opd.single_xfer(p)) is not None:
                q.append(av)
        return tuple(res)

    def get_roles(cur: sc.Op) -> tuple[LayoutChoice, ...]:
        if cur.id not in role_c:
            ea = (
                tuple(
                    s
                    for s in up_sharded(cur.args[0].val)
                    if isinstance(s, Scaled) and opd.scaled_dm(s)
                )
                if cur.is_contract and cur.args and isinstance(cur.args[0], sc.Val)
                else ()
            )
            rc, _, ex = bind_operands(cur, ctx, ea)
            role_c[cur.id] = (*rc, *ex)
        return role_c[cur.id]

    def get_trf_sw(cur: sc.Op) -> tuple[LayoutChoice, ...]:
        if cur.id in trf_c:
            return trf_c[cur.id]
        if (av := opd.single_xfer(cur)) is None or not opd.is_trf_vt(
            out_t := ir.values[cur.outs[0]]
        ):
            return trf_c.setdefault(cur.id, ())
        at = ir.values[av]
        bc_l = get_bc(at) if isinstance(at, Scaled) and opd.scaled_dm(at) else ()
        seen, found = set[tuple[opd.StructKey, opd.StructKey]](), list[LayoutChoice]()
        for sh_vt in (at, *bc_l, *up_sharded(av)):
            eff = {**sh_vt.axis_sizes(), **out_t.axis_sizes(), **ext}
            sh_dm = sh_vt.data if isinstance(sh_vt, Scaled) else sh_vt
            out_trf = out_t.data if isinstance(out_t, Scaled) else out_t
            dsts: list[sc.ValueType] = [out_t]
            if (
                isinstance(sh_dm, Dm)
                and isinstance(out_trf, Trf)
                and isinstance(sh_dm.element, mp.Pair)
                and sh_dm.element.left == out_trf.lane
                and isinstance(sh_dm.element.right, mp.Pair)
                and len(out_trf.lane.axes()) == 1
            ):
                ax = next(iter(out_trf.lane.axes()))
                outer_r, k_map = sh_dm.element.right.left, sh_dm.element.right.right
                pkt_el = max(1, (pkt_b * 8) // max(1, sh_dm.scalar.bits))
                sh_r: mp.Mapping | None = sh_dm.slice if ax in sh_dm.slice.axes() else None
                while isinstance(sh_r, mp.Pair) and (ax in sh_r.left.axes()) != (
                    ax in sh_r.right.axes()
                ):
                    sh_r = sh_r.left if ax in sh_r.left.axes() else sh_r.right
                if (
                    ax not in out_trf.slice.axes()
                    and sh_r is not None
                    and (k_sz := k_map.allocated(eff)) >= pkt_el
                    and k_sz % pkt_el == 0
                ):
                    k_in = k_map.inner if isinstance(k_map, mp.Modulo) else k_map
                    nel = co.pair(
                        outer_r,
                        co.pair(co.stride(k_map, pkt_el), co.pair(sh_r, co.modulo(k_in, pkt_el))),
                    )
                    ntrf = out_trf.model_copy(update={"element": nel})
                    sk = (
                        out_t.model_copy(update={"data": ntrf})
                        if isinstance(out_t, Scaled)
                        else ntrf
                    )
                    if sk != out_t:
                        dsts.append(sk)
            for dv in dsts:
                if (key := (opd.value_key(sh_vt), opd.value_key(dv))) in seen or (
                    hits := rm.trf_switch_pair(sh_vt, dv, eff, mach)
                ) is None:
                    continue
                seen.add(key)
                d_hit, s_hit = hits
                if isinstance(sh_vt, Scaled) and isinstance(dv, Scaled) and s_hit is not None:
                    d_sw = mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=d_hit[0])
                    s_sw = mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=s_hit[0])
                    raw_its = (
                        *synth_transfer_items(sh_vt.data, dv.data, d_sw, cur.tag, (eff, mach)),
                        *synth_transfer_items(sh_vt.scale, dv.scale, s_sw, cur.tag, (eff, mach)),
                    )
                else:
                    m_sw = mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=d_hit[0])
                    raw_its = synth_transfer_items(sh_vt, dv, m_sw, cur.tag, (eff, mach))
                its = tuple(i for i in raw_its if not (isinstance(i, work.Sram) and i.unit is None))
                found.append(opd.mk_choice({av: sh_vt}, {cur.outs[0]: dv}, dv, its))
        return trf_c.setdefault(cur.id, tuple(found))

    def same_kind(a: sc.ValueType, b: sc.ValueType) -> bool:
        if type(a) is not type(b):
            return False
        if isinstance(a, Dm | Trf | Vrf | sc.Spm) and isinstance(b, Dm | Trf | Vrf | sc.Spm):
            return a.scalar == b.scalar
        return (
            isinstance(a, Scaled)
            and isinstance(b, Scaled)
            and a.format == b.format
            and same_kind(a.data, b.data)
            and same_kind(a.scale, b.scale)
        )

    def for_op(op: sc.Op) -> Space[LayoutChoice, Proof]:
        base_in = {v: ir.values[v] for v in opd.op_vals(op)}
        out_map = {v: ir.values[v] for v in op.outs}
        out_t: sc.ValueType = ir.values[op.outs[0]] if op.outs else sc.Opaque(rust_type="()")
        sc_rw: tuple[LayoutChoice, ...] = ()
        if (sp := scale_by_op.get(op.id)) and (cop := op_by_id.get(sp.contract_op)):
            ea = (
                tuple(
                    s
                    for s in up_sharded(cop.args[0].val)
                    if isinstance(s, Scaled) and opd.scaled_dm(s)
                )
                if cop.args and isinstance(cop.args[0], sc.Val)
                else ()
            )
            sc_rw = tuple(
                replace(
                    c, work=tuple(replace(i, origin=op.tag) for i in c.work) if c.work else None
                )
                for c in bind_operands(cop, ctx, ea)[1]
            )
        cands: list[LayoutChoice] = [
            replace(opd.mk_choice(base_in, out_map, out_t), is_base=True),
            *get_sf(op),
            *xf.hbm_endpoint_choices(
                op, ctx, uses_of, prod_by_v, lambda c: (*get_sf(c), *get_roles(c))
            ),
            *get_roles(op),
            *sc_rw,
            *bf_map.get(op.id, ()),
            *rs_map.get(op.id, ()),
            *get_trf_sw(op),
        ]
        if op.is_contract and op.outs:
            cands.extend(
                opd.mk_choice({**base_in, vid: lc.out_layout}, out_map, out_t)
                for vid, vt in base_in.items()
                if (isinstance(vt, Trf) or (isinstance(vt, Scaled) and isinstance(vt.data, Trf)))
                and (p := prod_by_v.get(vid))
                and p.is_transfer
                for lc in get_trf_sw(p)
                if lc.out_layout != vt
            )
        if (
            (av := opd.single_xfer(op)) is not None
            and isinstance(op.method, mt.TdmaMethod | mt.DirectMethod | mt.SwitchMethod)
            and op.outs[0] not in carry_res
            and not isinstance(out_t, sc.Hbm | sc.Opaque)
        ):
            at = ir.values[av]
            if at == out_t or (same_kind(at, out_t) and av in prod_by_v):
                cands.append(
                    opd.mk_choice({av: out_t}, {op.outs[0]: out_t}, out_t, (), elided=True)
                )
            elif (
                isinstance(at, Scaled)
                and isinstance(out_t, Scaled)
                and at.format == out_t.format
                and opd.scaled_dm(at)
                and opd.is_trf_vt(out_t)
            ):
                cands.append(opd.mk_choice({av: at}, {op.outs[0]: at}, at, (), elided=True))
            if isinstance(at, Scaled) and opd.scaled_dm(at):
                shs = (s for s in up_sharded(av) if isinstance(s, Scaled) and opd.scaled_dm(s))
                cands.extend(
                    opd.mk_choice({av: sv}, {op.outs[0]: sv}, sv, (), elided=True)
                    for sv in (*get_bc(at), *shs)
                )
        if (
            (av := opd.single_xfer(op)) is not None
            and isinstance(op.method, mt.TdmaMethod)
            and isinstance(out_t, Scaled)
            and opd.scaled_dm(out_t)
            and (bc_outs := get_bc(out_t))
        ):
            eff = {**out_t.axis_sizes(), **ext}
            srcs = [*reversed(up_sharded(av)), ir.values[av]]
            for bo in reversed(bc_outs):
                assert isinstance(bo.data, Dm) and isinstance(bo.scale, Dm)
                for sv in srcs:
                    if (
                        sv != bo
                        and isinstance(sv, Scaled)
                        and sv.format == bo.format
                        and (sd := opd.scaled_dm(sv))
                        and sd[1].element == bo.scale.element
                    ):
                        its = synth_op_items(op, {av: sv}, bo, op.method, (eff, mach))
                        if its:
                            cands.append(opd.mk_choice({av: sv}, {op.outs[0]: bo}, bo, its))
        if (
            op.is_transfer
            and isinstance(op.method, mt.DirectMethod)
            and len(op.outs) == 1
            and not op.aliases
            and opd.dm_parts(out_t)
        ):
            cands.extend(
                opd.mk_choice(base_in, {op.outs[0]: dst}, dst)
                for c in uses_of.get(op.outs[0], ())
                for rc in get_roles(c)
                if (dst := rc.in_layouts.get(op.outs[0])) is not None and opd.is_rf_vt(dst)
            )
        eff = {**out_t.axis_sizes(), **ext}
        tagged = [
            c if c.provenance else replace(c, provenance=opd.derive_provenance(op, c, ir, versions))
            for c in cands
        ]
        return dedup_space(
            filter_space(
                of_space(tagged),
                lambda c: (
                    c.elided
                    or isinstance(c.out_layout, sc.Opaque)
                    or not (
                        isinstance(c.out_layout, Dm) and c.out_layout.per_chip_size(eff) > chip.dm
                    )
                ),
                lambda _c: f"{op.tag}:dm_overflow",
            ),
            layout_key,
        )

    return {op.id: for_op(op) for op in (all_ops if target_ops is None else target_ops)}


def all_tensor_choices(
    ir: sc.ScheduleIr, visa: VisaIr, shape: Shape, mach: Machine
) -> dict[sc.OpId, tuple[LayoutChoice, ...]]:
    return {oid: sp.items for oid, sp in build_choices(None, ir, visa, shape, mach).items()}


def tensor_choices(
    op: sc.Op, ir: sc.ScheduleIr, visa: VisaIr, shape: Shape, mach: Machine
) -> Space[LayoutChoice, Proof]:
    return build_choices((op,), ir, visa, shape, mach)[op.id]
