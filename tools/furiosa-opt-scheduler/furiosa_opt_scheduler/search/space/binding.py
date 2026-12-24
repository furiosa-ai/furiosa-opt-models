"""Symmetric `{DM, TRF}` contraction operand binding and paired VRF-scale rewires."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping as PyMapping
from dataclasses import replace
from types import MappingProxyType

from ...cost.events import Shape
from ...cost.transfer_synth import synth_transfer_items
from ...ir import mapping as mp
from ...ir import work
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from . import coordinates as co
from . import operand as opd
from . import route_match as rm
from .sharding import bcast_shard_layouts
from .tiles import value_tile_error

__all__ = ["act_scale_vrf", "bind_operands", "role_choices", "scale_rewire_choices"]


def act_scale_vrf(
    act_dm: sc.Scaled,
    wt_trf: sc.Scaled,
    eff: PyMapping[str, int],
    mach: Machine,
    tag: str = "sc",
) -> tuple[sc.Vrf, mt.ExecMethod, tuple[work.Item, ...]] | None:
    if (
        (ad := opd.scaled_dm(act_dm)) is None
        or not isinstance(wd := wt_trf.data, sc.Trf)
        or ad[1].cluster.allocated(eff) != wd.cluster.allocated(eff)
        or ad[1].slice.allocated(eff) != wd.slice.allocated(eff)
    ):
        return None
    pe, sc_dm, sub = mach.chip.cluster.pe, ad[1], work.ComputeUnit.SUB
    sram, flit, pes = pe.sram, pe.instruction_size, mach.chip.cluster.pes

    def mk_vrf(el: mp.Mapping) -> sc.Vrf | None:
        vrf = sc.Vrf(
            scalar=sc_dm.scalar, chip=wd.chip, cluster=wd.cluster, slice=wd.slice, element=el
        )
        sb = vrf.slice_size(eff)
        return vrf if 0 < sb <= sram.vrf_usable and sb % flit == 0 else None

    if rm.covers_slice(sc_dm.slice, wd.slice, eff):
        m: mt.ExecMethod = mt.DirectMethod(tu=sub)
        return (
            (vrf, m, synth_transfer_items(sc_dm, vrf, m, tag, (eff, mach)))
            if (vrf := mk_vrf(sc_dm.element)) is not None
            else None
        )
    if not (
        isinstance(el := ad[0].element, mp.Pair)
        and isinstance(el.left, mp.Stride)
        and isinstance(rs := el.left.inner, mp.Symbol)
        and (k := el.left.stride) >= 2
        and (rsz := eff.get(rs.symbol, rs.size)) >= k * 8
        and rsz % (k * 8) == 0
    ):
        return None
    lr = co.stride(rs, k)
    sc_el = co.pair(co.stride(lr, 8), co.pair(co.modulo(rs, k), co.modulo(lr, 8)))
    if (
        sc_dm.element.allocated(eff) * k != sc_el.allocated(eff)
        or (vrf := mk_vrf(sc_el)) is None
        or (
            hit := rm.switch_route(
                (sc_dm.slice, vrf.slice),
                (sc_dm.element, sc_el),
                eff,
                (pes, pes * pe.slices),
                rm.packet_elems(sc_dm.scalar, mach),
            )
        )
        is None
    ):
        return None
    m = mt.SwitchMethod(tu=sub, switch=hit[0])
    its = tuple(
        i
        for i in synth_transfer_items(sc_dm, vrf, m, tag, (eff, mach))
        if not (isinstance(i, work.Sram) and i.unit is None)
    )
    return (vrf, m, its)


def bind_operands(
    op: sc.Op, ctx: opd.SpaceCtx, extra_acts: tuple[sc.Scaled, ...] = ()
) -> tuple[
    tuple[opd.LayoutChoice, ...], tuple[opd.LayoutChoice, ...], tuple[opd.LayoutChoice, ...]
]:
    Pair, St, Mod, Pad, Sym = mp.Pair, mp.Stride, mp.Modulo, mp.Padding, mp.Symbol
    Dm, Trf, Vrf, Scaled = sc.Dm, sc.Trf, sc.Vrf, sc.Scaled
    ir, visa, shape, mach = ctx.schedule, ctx.visa, ctx.shape, ctx.machine
    ow = visa.ops.get(op.id)
    has_dpe = op.is_contract or (ow is not None and any(isinstance(i, work.Dpe) for i in ow.items))
    if not op.outs or not has_dpe:
        return (), (), ()
    vals, out_t = opd.op_vals(op), ir.values[op.outs[0]]
    base_in, out_map = {v: ir.values[v] for v in vals}, {v: ir.values[v] for v in op.outs}
    eff = {**out_t.axis_sizes(), **dict(shape.axes)}
    for vt in base_in.values():
        eff.update({k: max(eff.get(k, 0), v) for k, v in vt.axis_sizes().items()})
    roles: list[opd.LayoutChoice] = []
    sc_out: list[opd.LayoutChoice] = []
    extras: list[opd.LayoutChoice] = []
    sram, lanes = mach.chip.cluster.pe.sram, mach.chip.cluster.pe.tu.dpe.mac_rows

    def set_cl(vt: sc.ValueType, k_ax: str, k_cl: mp.Mapping) -> sc.ValueType | None:
        if k_ax not in vt.axes():
            return vt
        if isinstance(vt, Trf | Dm):
            u = vt.model_copy(update={"cluster": k_cl})
            return None if isinstance(u, Trf) and u.slice_size(eff) > sram.trf // 2 else u
        if (
            isinstance(vt, Scaled)
            and isinstance(vt.data, Trf | Dm)
            and (ud := set_cl(vt.data, k_ax, k_cl))
        ):
            us = (
                vt.scale.model_copy(update={"cluster": k_cl})
                if isinstance(vt.scale, Dm | Trf | Vrf)
                else vt.scale
            )
            return vt.model_copy(update={"data": ud, "scale": us})
        return None if isinstance(vt, Scaled) else vt

    if (
        isinstance(out_t, Dm)
        and mach.chip.clusters >= 2
        and out_t.cluster.allocated(eff) >= mach.chip.clusters
        and (
            red := sorted(
                ax
                for ax, c in Counter(
                    ax for vt in base_in.values() for ax in vt.axes() - out_t.axes()
                ).items()
                if c >= 2
            )
        )
    ):
        for r_ax in red:
            k_cl = co.modulo(Sym(symbol=r_ax, size=eff.get(r_ax, 0)), mach.chip.clusters)
            nin = {v: u for v, t in base_in.items() if (u := set_cl(t, r_ax, k_cl))}
            if k_cl != out_t.cluster and len(nin) == len(base_in):
                no = out_t.model_copy(update={"cluster": k_cl})
                extras.append(opd.mk_choice(nin, {**out_map, op.outs[0]: no}, no))
    if len(vals) not in (2, 3) or not isinstance(out_t, Dm):
        return tuple(roles), tuple(sc_out), tuple(extras)
    act_v, wt_v, sc_v = vals[0], vals[1], (vals[2] if len(vals) == 3 else None)
    act_t, wt_t = ir.values[act_v], ir.values[wt_v]

    def peel_r(n: mp.Mapping) -> tuple[mp.Mapping, mp.Mapping] | None:
        return (
            None
            if not isinstance(n, Pair)
            else (
                (co.pair(n.left, inn[0]), inn[1])
                if isinstance(n.right, Pair) and (inn := peel_r(n.right))
                else (n.left, n.right)
            )
        )

    def split_l(n: mp.Mapping) -> tuple[mp.Mapping, mp.Mapping] | None:
        if isinstance(n, Pair):
            return (co.pair(n.left, r[0]), r[1]) if (r := split_l(n.right)) else None
        return (
            (co.stride(n, lanes), co.modulo(n, lanes))
            if (sz := n.allocated(eff)) >= lanes and sz % lanes == 0
            else None
        )

    if (
        len(vals) == 2
        and isinstance(act_t, Trf | Dm)
        and isinstance(wt_t, Trf | Dm)
        and type(act_t) is not type(wt_t)
        and act_t.scalar == wt_t.scalar == mp.Scalar.BF16
    ):
        trf_v, dm_v = (act_v, wt_v) if isinstance(act_t, Trf) else (wt_v, act_v)
        trf_t = act_t if isinstance(act_t, Trf) else wt_t
        dm_t = wt_t if isinstance(act_t, Trf) else act_t
        assert isinstance(trf_t, Trf) and isinstance(dm_t, Dm)
        if dm_t.slice_size(eff) <= sram.trf // 2 and isinstance(dm_t.element, Pair):
            trf_k = ap[1] if (ap := peel_r(trf_t.element)) is not None else trf_t.element
            if (
                (wp := peel_r(dm_t.element)) is not None
                and (sp_l := split_l(wp[0])) is not None
                and wp[1] == trf_k
            ):
                new_dm = Dm(
                    scalar=trf_t.scalar,
                    chip=trf_t.chip,
                    cluster=trf_t.cluster,
                    slice=trf_t.slice,
                    element=co.pair(trf_t.lane, trf_t.element),
                )
                new_trf = Trf(
                    scalar=dm_t.scalar,
                    chip=dm_t.chip,
                    cluster=dm_t.cluster,
                    slice=dm_t.slice,
                    lane=sp_l[1],
                    element=co.pair(sp_l[0], wp[1]),
                )
                if (
                    new_dm.cluster.allocated(eff)
                    == new_trf.cluster.allocated(eff)
                    == out_t.cluster.allocated(eff)
                    and new_dm.slice.allocated(eff)
                    == new_trf.slice.allocated(eff)
                    == out_t.slice.allocated(eff)
                    and rm.covers_slice(new_dm.slice, new_trf.slice, eff)
                ):
                    roles.append(
                        opd.mk_choice(
                            {trf_v: new_dm, dm_v: new_trf},
                            {**out_map, op.outs[0]: out_t},
                            out_t,
                            ow.items if ow else None,
                        )
                    )
        return tuple(roles), tuple(sc_out), tuple(extras)
    if (
        isinstance(act_t, Scaled)
        and isinstance(act_t.data, Trf)
        and (pp := co.partial_pad_factor(out_t.slice, eff)) >= 2
        and isinstance(out_t.element, Pair)
        and isinstance(rs := out_t.element.left, Sym)
        and rs.size >= lanes * pp
        and rs.size % (lanes * pp) == 0
    ):
        nsl, rem = co.replace_pad_slots(out_t.slice, rs, pp, lanes)
        cand = opd.upd_dm(
            out_t,
            nsl,
            co.pair(co.pair(co.stride(rs, lanes * pp), co.modulo(rs, lanes)), out_t.element.right),
        )
        if rem == 1 and value_tile_error(cand, rs.symbol, mach.chip, eff) is None:
            its = (
                tuple(
                    replace(i, slice_bytes=max(1, (i.slice_bytes + pp - 1) // pp))
                    if isinstance(i, work.Te) and i.slice_bytes is not None
                    else i
                    for i in ow.items
                )
                if ow
                else None
            )
            extras.append(opd.mk_choice(base_in, {**out_map, op.outs[0]: cand}, cand, its))
    at_p, wt_p = opd.scaled_trf(act_t), opd.scaled_dm(wt_t)
    if not (
        at_p
        and wt_p
        and isinstance(act_t, Scaled)
        and isinstance(wt_t, Scaled)
        and act_t.format == wt_t.format
        and (sc_v is None or isinstance(ir.values[sc_v], Vrf))
    ):
        return tuple(roles), tuple(sc_out), tuple(extras)
    (ad, asc), (w_dm, w_sc) = at_p, wt_p
    if (
        w_dm.slice_size(eff) > sram.trf // 2
        or w_sc.slice_size(eff) > sram.vrf_usable
        or not isinstance(w_dm.element, Pair)
    ):
        return tuple(roles), tuple(sc_out), tuple(extras)
    prod = {v: c for c in collect_ops(ir.body) for v in c.outs}
    paired = next((p for p in opd.find_scale_pairs(ir) if p.contract_op == op.id), None)
    act_k = ap[1] if (ap := peel_r(ad.element)) is not None else ad.element
    if (wp := peel_r(w_dm.element)) is None or (sp_l := split_l(wp[0])) is None or wp[1] != act_k:
        return tuple(roles), tuple(sc_out), tuple(extras)
    pa = prod.get(act_v)
    act_dm = (
        sa
        if (
            pa
            and (av0 := opd.single_xfer(pa)) is not None
            and opd.scaled_dm(sa := ir.values[av0]) is not None
            and isinstance(sa, Scaled)
        )
        else act_t.model_copy(
            update={
                "data": Dm(
                    scalar=ad.scalar,
                    chip=ad.chip,
                    cluster=ad.cluster,
                    slice=ad.slice,
                    element=co.pair(ad.lane, ad.element),
                ),
                "scale": Dm(
                    scalar=asc.scalar,
                    chip=asc.chip,
                    cluster=asc.cluster,
                    slice=asc.slice,
                    element=asc.element,
                ),
            }
        )
    )

    def make_w(wt_sl: mp.Mapping) -> sc.Scaled:
        return wt_t.model_copy(
            update={
                "data": Trf(
                    scalar=w_dm.scalar,
                    chip=w_dm.chip,
                    cluster=w_dm.cluster,
                    slice=wt_sl,
                    lane=sp_l[1],
                    element=co.pair(sp_l[0], wp[1]),
                ),
                "scale": Vrf(
                    scalar=w_sc.scalar,
                    chip=w_sc.chip,
                    cluster=w_sc.cluster,
                    slice=wt_sl,
                    element=w_sc.element,
                ),
            }
        )

    def emit_role(
        a_dm: sc.Scaled,
        w_trf: sc.Scaled,
        ct_w: tuple[work.Item, ...] | None,
        out_vts: tuple[sc.ValueType, ...],
    ) -> None:
        sc_r = act_scale_vrf(a_dm, w_trf, eff, mach, op.tag) if (sc_v and paired) else None
        if sc_v is not None and sc_r is None:
            return
        nin_r: dict[sc.ValId, sc.ValueType] = {act_v: a_dm, wt_v: w_trf}
        if sc_v is not None and sc_r is not None:
            nin_r[sc_v] = sc_r[0]
            sc_out.append(
                opd.LayoutChoice(MappingProxyType({act_v: a_dm}), sc_r[0], sc_r[2], False, act_v)
            )
        roles.extend(opd.mk_choice(nin_r, {**out_map, op.outs[0]: ol}, ol, ct_w) for ol in out_vts)

    assert isinstance(act_dm.data, Dm)
    sh_acts = (*bcast_shard_layouts(act_dm, ir, shape, mach), *extra_acts)
    same_sp = ad.cluster.allocated(eff) == w_dm.cluster.allocated(eff) == out_t.cluster.allocated(
        eff
    ) and ad.slice.allocated(eff) == w_dm.slice.allocated(eff) == out_t.slice.allocated(eff)
    if same_sp and rm.covers_slice(act_dm.data.slice, w_dm.slice, eff):
        w_trf = make_w(w_dm.slice)
        emit_role(act_dm, w_trf, ow.items if ow else None, (out_t,))
        assert isinstance(w_trf.data, Trf)
        for sv in sh_acts:
            if isinstance(sv.data, Dm) and isinstance(
                sw_c := rm.switch_weight_config(sv.data, w_trf.data, eff, mach),
                mt.Broadcast1 | mt.TransposedBroadcast1 | mt.CustomBroadcast,
            ):
                ring = (
                    sw_c.ring_size
                    if isinstance(sw_c, mt.CustomBroadcast)
                    else max(1, sw_c.slice1 * sw_c.slice0)
                )
                f_sw = opd.make_sw(
                    op.tag,
                    (sw_c, ring),
                    max(1, sv.data.per_chip_size(eff)),
                    max(1, sv.data.slice_size(eff)),
                    work.ComputeUnit.MAIN,
                )
                fused = tuple(
                    replace(i, fetch=f_sw) if isinstance(i, work.Dpe) else i
                    for i in (ow.items if ow else ())
                )
                emit_role(sv, w_trf, fused, (out_t,))
    if (
        isinstance(w_dm.slice, Pair)
        and (pf := co.is_unit_pad(w_dm.slice.left))
        and isinstance(w_dm.slice.right, Pair)
    ):
        for sh_a in sh_acts:
            if not (
                isinstance(sh_a.data, Dm)
                and isinstance(sh_a.data.element, Pair)
                and isinstance(el_l := sh_a.data.element.left, St)
                and isinstance(el_l.inner, Sym)
                and el_l.stride == pf
            ):
                continue
            rm_m = co.modulo(el_l.inner, pf)
            wt_sl = co.pair(w_dm.slice.right.left, co.pair(rm_m, w_dm.slice.right.right))
            if not rm.covers_slice(sh_a.data.slice, wt_sl, eff):
                continue
            ct_w = (
                tuple(
                    replace(i, macs=max(1, i.macs // pf), active_slices=mach.chip.slices)
                    if isinstance(i, work.Dpe)
                    else i
                    for i in ow.items
                )
                if ow
                else None
            )
            ols: list[sc.ValueType] = [out_t]
            if (
                isinstance(osl := out_t.slice, Pair)
                and isinstance(osl.left, Pad)
                and isinstance(osl.right, Pair)
                and isinstance(osl.right.right, Pad)
                and isinstance(osl.right.right.inner, St)
                and isinstance(out_t.element, Pair)
                and isinstance(out_t.element.left, Mod)
                and out_t.element.left.modulo >= pf * 2
            ):
                sl_p, st_n = osl.right.right.padding, osl.right.right.inner.stride // 2
                st_m: mp.Mapping = co.stride(el_l.inner, st_n)
                ps = co.pad(st_m, sl_p) if el_l.inner.size // st_n < sl_p else st_m
                dsl = co.pair(osl.right.left, co.pair(rm_m, ps))
                dl = co.modulo(co.stride(el_l.inner, pf), out_t.element.left.modulo // (pf * 2))
                ols.append(opd.upd_dm(out_t, dsl, co.pair(dl, out_t.element.right)))
            emit_role(sh_a, make_w(wt_sl), ct_w, tuple(ols))
    return tuple(roles), tuple(sc_out), tuple(extras)


def role_choices(
    op: sc.Op, ir: sc.ScheduleIr, visa: VisaIr, shape: Shape, mach: Machine
) -> tuple[opd.LayoutChoice, ...]:
    return bind_operands(op, opd.SpaceCtx(ir, visa, shape, mach))[0]


def scale_rewire_choices(
    op: sc.Op, ir: sc.ScheduleIr, visa: VisaIr, shape: Shape, mach: Machine
) -> tuple[opd.LayoutChoice, ...]:
    if not (pair := next((p for p in opd.find_scale_pairs(ir) if p.scale_op == op.id), None)):
        return ()
    if not (cop := next((c for c in collect_ops(ir.body) if c.id == pair.contract_op), None)):
        return ()
    return tuple(
        replace(c, work=tuple(replace(i, origin=op.tag) for i in c.work) if c.work else None)
        for c in bind_operands(cop, opd.SpaceCtx(ir, visa, shape, mach))[1]
    )
