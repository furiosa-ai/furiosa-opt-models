"""Algebraic `ValueType` transfer derivation and HBM endpoint choices over `route_match`."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping as PyMapping

from ...cost.events import Shape
from ...cost.transfer_synth import synth_component_copy, synth_op_items, synth_transfer_items
from ...ir import mapping as mp
from ...ir import work
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...machine import Machine
from ...space import Space
from ..program.records import TransferKind, TransferPlan
from . import coordinates as co
from . import operand as opd
from . import route_match as rm
from .frontier import dominates_plan
from .proof import Proof, of_space, pure_space, reduce_space

__all__ = [
    "TransferKind",
    "TransferPlan",
    "dominates_plan",
    "hbm_endpoint_choices",
    "transfer_alternatives",
]


def transfer_alternatives(
    src: sc.ValueType, dst: sc.ValueType, shape: Shape, mach: Machine
) -> Space[TransferPlan, Proof]:
    Dm, Hbm, Trf, Vrf, Scaled, Cu = sc.Dm, sc.Hbm, sc.Trf, sc.Vrf, sc.Scaled, work.ComputeUnit
    if src == dst or isinstance(src, sc.Opaque) or isinstance(dst, sc.Opaque):
        return pure_space(TransferPlan(TransferKind.DIRECT, None, ()))
    if isinstance(src, Scaled) and isinstance(dst, Scaled):
        if (
            src.format != dst.format
            or src.group_axis != dst.group_axis
            or src.group_size != dst.group_size
        ):
            return Space.of((), Proof(reasons=("scaled_format_mismatch",)))
        d_eq, s_eq = src.data == dst.data, src.scale == dst.scale
        sz_sc: PyMapping[str, int] = {**src.axis_sizes(), **dst.axis_sizes(), **dict(shape.axes)}
        if not d_eq and not s_eq:
            d_sp = transfer_alternatives(src.data, dst.data, shape, mach)
            s_sp = transfer_alternatives(src.scale, dst.scale, shape, mach)
            merged = [
                TransferPlan(dp.kind, dp.switch, (*dp.items, *sp.items), dp.unit)
                for dp in d_sp.items
                for sp in s_sp.items
                if dp.kind is sp.kind and dp.unit is sp.unit
            ]
        elif s_eq:
            d_sp = transfer_alternatives(src.data, dst.data, shape, mach)
            merged = [
                TransferPlan(
                    dp.kind,
                    dp.switch,
                    (
                        *dp.items,
                        *synth_component_copy(
                            src.scale,
                            mt.SwitchMethod(tu=dp.unit, switch=mt.Forwarding())
                            if dp.kind is TransferKind.SWITCH
                            else dp.to_method(),
                            "edge",
                            (sz_sc, mach),
                        ),
                    ),
                    dp.unit,
                )
                for dp in d_sp.items
            ]
        else:
            s_sp = transfer_alternatives(src.scale, dst.scale, shape, mach)
            merged = [
                TransferPlan(
                    sp.kind,
                    sp.switch,
                    (
                        *synth_component_copy(
                            src.data,
                            mt.SwitchMethod(tu=sp.unit, switch=mt.Forwarding())
                            if sp.kind is TransferKind.SWITCH
                            else sp.to_method(),
                            "edge",
                            (sz_sc, mach),
                        ),
                        *sp.items,
                    ),
                    sp.unit,
                )
                for sp in s_sp.items
            ]
        return (
            reduce_space(of_space(merged), dominates_plan)
            if merged
            else Space.of((), Proof(reasons=("no_common_scaled_method",)))
        )
    if isinstance(src, Scaled) or isinstance(dst, Scaled):
        return Space.of((), Proof(reasons=("scaled_unscaled_mismatch",)))
    if isinstance(src, Trf | Vrf) and isinstance(dst, Dm | Hbm):
        return Space.of((), Proof(reasons=("register_to_memory_unsupported",)))
    if (isinstance(src, Hbm) and isinstance(dst, Trf | Vrf)) or (
        isinstance(dst, Hbm) and isinstance(src, Trf | Vrf)
    ):
        return Space.of((), Proof(reasons=("hbm_rf_transfer_unsupported",)))
    sz: PyMapping[str, int] = {**src.axis_sizes(), **dst.axis_sizes(), **dict(shape.axes)}

    def mk_plan(
        kind: TransferKind, sw: mt.SwitchConfig | None = None, u: work.ComputeUnit = Cu.SUB
    ) -> TransferPlan:
        return TransferPlan(
            kind,
            sw,
            synth_transfer_items(
                src, dst, TransferPlan(kind, sw, (), u).to_method(), "edge", (sz, mach)
            ),
            u,
        )

    if src.chip != dst.chip:
        if isinstance(src, Dm) and isinstance(dst, Dm):
            return reduce_space(
                of_space((mk_plan(TransferKind.DMA_COPY), mk_plan(TransferKind.INTER_CHIP))),
                dominates_plan,
            )
        return pure_space(mk_plan(TransferKind.INTER_CHIP))
    if isinstance(src, Trf | Vrf) and type(src) is type(dst):
        return Space.of((), Proof(reasons=(f"{src.kind.lower()}_to_self_unsupported",)))
    if isinstance(src, Hbm) or isinstance(dst, Hbm):
        return pure_space(mk_plan(TransferKind.DMA_COPY))
    s_cl, d_cl = src.cluster, dst.cluster
    s_sl = src.pe if isinstance(src, sc.Spm) else src.slice
    d_sl = dst.pe if isinstance(dst, sc.Spm) else dst.slice
    s_el = (
        co.pair(src.lane, src.element)
        if isinstance(src, Trf)
        else co.pair(src.time, co.pair(src.lane, src.packet))
        if isinstance(src, sc.Dpe)
        else src.element
    )
    d_el = (
        co.pair(dst.lane, dst.element)
        if isinstance(dst, Trf)
        else co.pair(dst.time, co.pair(dst.lane, dst.packet))
        if isinstance(dst, sc.Dpe)
        else dst.element
    )
    if s_cl != d_cl and not (isinstance(s_cl, mp.Broadcast) and s_cl.size >= d_cl.allocated(sz)):
        if not isinstance(dst, Dm | sc.Dpe) or src.scalar not in (mp.Scalar.BF16, mp.Scalar.F32):
            return pure_space(mk_plan(TransferKind.HBM_MULTICAST))
        cs = mk_plan(
            TransferKind.CLUSTER_SWAP,
            mt.CustomBroadcast(ring_size=max(2, s_cl.allocated(sz), d_cl.allocated(sz))),
        )
        return reduce_space(of_space((cs, mk_plan(TransferKind.HBM_MULTICAST))), dominates_plan)
    if s_sl == d_sl or (
        isinstance(dst, Trf | Vrf)
        and s_el.allocated(sz) == d_el.allocated(sz)
        and s_el.axes() == d_el.axes()
        and rm.local_slice_cover(s_sl, d_sl, sz)
    ):
        return pure_space(mk_plan(TransferKind.DIRECT))
    pe_sl, pes = mach.chip.cluster.pe.slices, mach.chip.cluster.pes
    pkt_el = rm.packet_elems(src.scalar, mach)
    sa, da = co.mapping_atoms(s_el, sz), co.mapping_atoms(d_el, sz)
    sps = co.split_atoms(sa, pkt_el) if sa else None
    spd = co.split_atoms(da, pkt_el) if da else None
    fr = (
        rm.switch_route(
            (s_sl, d_sl),
            (co.stride(s_el, pkt_el), co.stride(d_el, pkt_el)),
            sz,
            (pes, pes * pe_sl),
            pkt_elems=1,
        )
        if sps and spd and (s_el == d_el or sps[1] == spd[1])
        else None
    )
    cands: list[TransferPlan] = []
    if fr:
        pref = (
            Cu.SUB
            if isinstance(fr[0], mt.InterTranspose | mt.Transpose | mt.CustomBroadcast)
            else Cu.MAIN
        )
        if isinstance(dst, Dm):
            alt = Cu.MAIN if pref is Cu.SUB else Cu.SUB
            cands.extend(mk_plan(TransferKind.SWITCH, fr[0], u) for u in (pref, alt))
        else:
            cands.append(mk_plan(TransferKind.SWITCH, fr[0], pref))
    last_ok = bool(
        sa
        and da
        and sa[-1][:2] == da[-1][:2]
        and src.scalar.byte_size(min(sa[-1][2], da[-1][2])) % 8 == 0
    )
    if isinstance(dst, Dm | sc.Dpe | sc.Spm) and (s_el == d_el or src.scalar.bits >= 64 or last_ok):
        cands.append(mk_plan(TransferKind.DMA_COPY))
    return reduce_space(of_space(cands), dominates_plan)


def hbm_endpoint_choices(
    op: sc.Op,
    ctx: opd.SpaceCtx,
    uses_of: PyMapping[sc.ValId, list[sc.Op]],
    prod_by_v: PyMapping[sc.ValId, sc.Op],
    lookup: Callable[[sc.Op], tuple[opd.LayoutChoice, ...]],
) -> tuple[opd.LayoutChoice, ...]:
    Pair, St, Mod, Sym, Bc = mp.Pair, mp.Stride, mp.Modulo, mp.Symbol, mp.Broadcast
    Dm, Hbm, Scaled = sc.Dm, sc.Hbm, sc.Scaled
    if not op.is_transfer or not op.outs:
        return ()
    ir, mach = ctx.schedule, ctx.machine
    pes, cl_sl = mach.chip.cluster.pes, mach.chip.cluster.pes * mach.chip.cluster.pe.slices
    sec, base_in = mach.chip.hbm.write_sector, {v: ir.values[v] for v in opd.op_vals(op)}
    out_v, out_t, ext = op.outs[0], ir.values[op.outs[0]], dict(ctx.shape.axes)
    ext_v, res = frozenset(ir.inputs) | frozenset(ir.outputs), list[opd.LayoutChoice]()

    def coal_dm(dm: sc.Dm, hbm: sc.Hbm, rev: bool) -> sc.Dm | None:
        eff, eb = {**dm.axis_sizes(), **ext}, max(1, dm.scalar.byte_size(1))
        if (
            not (0 < dm.scalar.byte_size(mp.contiguous_run(dm.element, hbm.element)) < sec)
            or sec % eb != 0
            or not (
                isinstance(el := dm.element, Pair)
                and isinstance(rs := el.left, Sym)
                and isinstance(el.right, Mod)
                and isinstance(cs := el.right.inner, Sym)
            )
        ):
            return None
        te, mod = sec // eb, el.right.modulo
        fac = te // mod if mod > 0 and te % mod == 0 else 0
        csz, rsz = eff.get(cs.symbol, cs.size) or cs.size, eff.get(rs.symbol, rs.size) or rs.size
        if fac <= 1 or (fac & (fac - 1)) != 0 or csz % te != 0 or rsz < fac or rsz % fac != 0:
            return None
        isl = co.pair(co.stride(cs, te), co.modulo(rs, fac))
        nsl: mp.Mapping | None = (
            isl
            if isinstance(dm.slice, St) and dm.slice.inner == cs and dm.slice.stride == mod
            else co.pair(dm.slice.left, isl)
            if (
                isinstance(dm.slice, Pair)
                and isinstance(dm.slice.right, St)
                and dm.slice.right.inner == cs
                and dm.slice.right.stride == mod
            )
            else None
        )
        if nsl is None:
            return None
        cd = opd.upd_dm(dm, nsl, co.pair(co.stride(rs, fac), co.modulo(cs, te)))
        if (
            cd.slice.allocated(eff) != dm.slice.allocated(eff)
            or cd.slice.allocated(eff) > cl_sl
            or cd.element.allocated(eff) != dm.element.allocated(eff)
        ):
            return None
        sp, ep = (
            ((cd.slice, dm.slice), (cd.element, dm.element))
            if rev
            else ((dm.slice, cd.slice), (dm.element, cd.element))
        )
        hit = rm.switch_route(sp, ep, eff, (pes, cl_sl), rm.packet_elems(dm.scalar, mach))
        return cd if hit is not None and isinstance(hit[0], mt.InterTranspose) else None

    if (
        isinstance(out_t, Dm)
        and (hi := next((t for t in base_in.values() if isinstance(t, Hbm)), None))
        and (cd := coal_dm(out_t, hi, True))
    ):
        res.append(
            opd.mk_choice(
                base_in,
                {out_v: cd},
                cd,
                synth_transfer_items(hi, cd, mt.TdmaMethod(), op.tag, (ext, mach)),
            )
        )
    if isinstance(out_t, Hbm) and (
        dp := next(((v, t) for v, t in base_in.items() if isinstance(t, Dm)), None)
    ):
        if (cd := coal_dm(dp[1], out_t, False)) is not None:
            res.append(
                opd.mk_choice(
                    {**base_in, dp[0]: cd},
                    {out_v: out_t},
                    out_t,
                    synth_transfer_items(cd, out_t, mt.TdmaMethod(), op.tag, (ext, mach)),
                )
            )
        al_ext = any(
            isinstance(a := op.args[ai], sc.Val) and a.val in ext_v for ai, _ in op.aliases
        )
        if (
            out_v not in ext_v
            and not al_ext
            and isinstance(out_t.element, Pair)
            and dp[1].scalar.byte_size(mp.contiguous_run(dp[1].element, out_t.element)) % sec != 0
        ):
            cand = out_t.model_copy(
                update={"element": co.pair(out_t.element.right, out_t.element.left)}
            )
            if dp[1].scalar.byte_size(mp.contiguous_run(dp[1].element, cand.element)) % sec == 0:
                res.append(
                    opd.mk_choice(
                        base_in,
                        {out_v: cand},
                        cand,
                        synth_transfer_items(dp[1], cand, mt.TdmaMethod(), op.tag, (ext, mach)),
                    )
                )
    if (
        isinstance(op.method, mt.TdmaMethod)
        and not op.aliases
        and len(op.outs) == 1
        and op.args
        and isinstance(op.args[0], sc.Val)
        and opd.is_hbm_vt(ir.values[op.args[0].val])
        and opd.dm_parts(out_t)
    ):
        dsts: list[sc.ValueType] = []
        if (
            isinstance(out_t, Scaled)
            and isinstance(out_t.data, Dm)
            and isinstance(sl := out_t.data.slice, Pair)
            and (p := co.is_unit_pad(sl.left))
            and isinstance(sl.right, Pair)
            and (
                m := opd.with_dm(out_t, co.pair(sl.right.left, co.pair(Bc(size=p), sl.right.right)))
            )
        ):
            dsts.append(m)
        for c in uses_of.get(out_v, ()):
            if (
                c.outs
                and c.is_transfer
                and isinstance(c.method, mt.TdmaMethod)
                and len(c.args) == 1
            ):
                dsts.append(ir.values[c.outs[0]])
            dsts.extend(req for cc in lookup(c) if (req := cc.in_layouts.get(out_v)) is not None)
        res.extend(
            opd.mk_choice(
                base_in, {out_v: d}, d, synth_op_items(op, base_in, d, op.method, (ext, mach))
            )
            for d in dsts
            if d != out_t and type(d) is type(out_t) and opd.dm_parts(d) is not None
        )
    if isinstance(op.method, mt.TdmaMethod) and op.aliases and opd.is_hbm_vt(out_t):
        al_i = frozenset(ai for ai, _ in op.aliases)
        sa = next(
            (a for i, a in enumerate(op.args) if isinstance(a, sc.Val) and i not in al_i), None
        )
        if sa is not None and (prod := prod_by_v.get(sa.val)) is not None:
            orig = ir.values[sa.val]
            res.extend(
                opd.mk_choice(
                    nin := {**base_in, sa.val: pc.out_layout},
                    {out_v: out_t},
                    out_t,
                    synth_op_items(op, nin, out_t, op.method, (ext, mach)),
                )
                for pc in lookup(prod)
                if pc.out_layout != orig
                and type(pc.out_layout) is type(orig)
                and opd.dm_parts(pc.out_layout)
            )
    return tuple(res)
