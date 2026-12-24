"""Algebraic broadcast-to-shard, broadcast-fusion chains, and slice-factor digit placement."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import replace

from ...cost.events import Shape
from ...cost.transfer_synth import synth_transfer_items
from ...ir import mapping as mp
from ...ir import work
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from . import coordinates as co
from . import operand as opd
from . import route_match as rm
from .tiles import value_tile_error

__all__ = ["bcast_fusion_map", "bcast_shard_layouts", "slice_factor_choices"]


def bcast_fusion_map(
    all_ops: tuple[sc.Op, ...], uses_of: PyMapping[sc.ValId, list[sc.Op]], ctx: opd.SpaceCtx
) -> dict[sc.OpId, list[opd.LayoutChoice]]:
    ir, visa, mach = ctx.schedule, ctx.visa, ctx.machine
    op_by, ext = {o.id: o for o in all_ops}, dict(ctx.shape.axes)
    prod_by = {v: o for o in all_ops for v in o.outs}
    pes, cl_sl = mach.chip.cluster.pes, mach.chip.cluster.pes * mach.chip.cluster.pe.slices
    bf_map: dict[sc.OpId, list[opd.LayoutChoice]] = {}

    def quant_src_elem(el: mp.Mapping) -> mp.Mapping:
        if (
            isinstance(el, mp.Pair)
            and isinstance(ln := el.left, mp.Modulo)
            and isinstance(el.right, mp.Pair)
            and isinstance(st := el.right.left, mp.Stride)
            and ln.inner == st.inner
            and ln.modulo == 8
        ):
            return co.pair(co.pair(st, ln), el.right.right)
        return el

    def fuse_norm_hbm(
        sw_op: sc.Op, av0: sc.ValId, on: sc.Dm, new_sl: mp.Mapping, eff: dict[str, int]
    ) -> bool:
        n_op = prod_by.get(av0)
        if (
            n_op is None
            or n_op.op != sc.OpName.NORMALIZE
            or n_op.aliases
            or len(n_op.outs) != 1
            or len(uses_of.get(av0, ())) != 1
        ):
            return False
        nv = [a.val for a in n_op.args if isinstance(a, sc.Val)]
        if len(nv) != 2 or len(uses_of.get(nv[0], ())) != 1 or len(uses_of.get(nv[1], ())) != 1:
            return False
        x_v, g_v = nv[0], nv[1]
        x_op, g_op = prod_by.get(x_v), prod_by.get(g_v)
        if x_op is None or g_op is None:
            return False
        x_va = [a.val for a in x_op.args if isinstance(a, sc.Val)]
        g_va = [a.val for a in g_op.args if isinstance(a, sc.Val)]
        if not (
            x_op.is_transfer
            and isinstance(x_op.method, mt.TdmaMethod)
            and len(x_va) == 1
            and g_op.is_transfer
            and isinstance(g_op.method, mt.TdmaMethod)
            and len(g_va) == 1
        ):
            return False
        x_sv, g_sv = ir.values[x_va[0]], ir.values[g_va[0]]
        x_old, g_old = ir.values[x_v], ir.values[g_v]
        if not (
            isinstance(x_sv, sc.Hbm)
            and isinstance(g_sv, sc.Hbm)
            and isinstance(x_old, sc.Dm)
            and isinstance(g_old, sc.Dm)
            and isinstance(on.element, mp.Pair)
        ):
            return False
        x_new = opd.with_dm(x_old, new_sl, on.element)
        g_new = opd.with_dm(g_old, new_sl, on.element.right)
        if not (isinstance(x_new, sc.Dm) and isinstance(g_new, sc.Dm)):
            return False
        if (
            opd.normalize_layout_mode(n_op, x_new, g_new) is None
            or value_tile_error(x_new, "", mach.chip, {**x_new.axis_sizes(), **eff}) is not None
            or value_tile_error(g_new, "", mach.chip, {**g_new.axis_sizes(), **eff}) is not None
        ):
            return False
        x_its = synth_transfer_items(x_sv, x_new, mt.TdmaMethod(), x_op.tag, (eff, mach))
        g_its = synth_transfer_items(g_sv, g_new, mt.TdmaMethod(), g_op.tag, (eff, mach))
        k_up = max(1, x_new.slice_size(eff) // max(1, x_old.slice_size(eff)))
        n_ow = visa.ops.get(n_op.id)
        n_its = tuple(it.scale(k_up) for it in n_ow.items) if n_ow is not None else None
        bf_map.setdefault(x_op.id, []).append(
            opd.mk_choice({x_va[0]: x_sv}, {x_v: x_new}, x_new, x_its)
        )
        bf_map.setdefault(g_op.id, []).append(
            opd.mk_choice({g_va[0]: g_sv}, {g_v: g_new}, g_new, g_its)
        )
        bf_map.setdefault(n_op.id, []).append(
            opd.mk_choice({x_v: x_new, g_v: g_new}, {av0: on}, on, n_its)
        )
        bf_map.setdefault(sw_op.id, []).append(
            opd.mk_choice({av0: on}, {sw_op.outs[0]: on}, on, (), elided=True)
        )
        return True

    for sw_op in all_ops:
        v_args = [a.val for a in sw_op.args if isinstance(a, sc.Val)]
        if (
            not sw_op.is_transfer
            or sw_op.aliases
            or len(sw_op.outs) != 1
            or len(v_args) != 1
            or not isinstance(dst := ir.values[sw_op.outs[0]], sc.Dm)
        ):
            continue
        av0, sv = v_args[0], ir.values[v_args[0]]
        is_sw = (
            len(sw_op.args) == 1
            and isinstance(sw_op.method, mt.SwitchMethod)
            and isinstance(sv, sc.Dm)
            and sv.chip == dst.chip
            and sv.cluster == dst.cluster
        )
        is_hbm = (
            isinstance(sw_op.method, mt.TdmaMethod)
            and isinstance(sv, sc.Hbm)
            and sv.chip == dst.chip
        )
        if not (is_sw or is_hbm):
            continue
        cur_sl, pad_tot = dst.slice, 1
        while (st := co.strip_trailing_pad(cur_sl)) is not None:
            cur_sl, pad_tot = st[0], pad_tot * st[1]
            if is_sw:
                break
        if pad_tot < 2:
            continue
        new_sl = co.pair(mp.Broadcast(size=pad_tot), cur_sl)
        eff = {**sv.axis_sizes(), **dst.axis_sizes(), **ext}
        hit = (
            rm.switch_route(
                (sv.slice, new_sl),
                (sv.element, dst.element),
                eff,
                (pes, cl_sl),
                rm.packet_elems(sv.scalar, mach),
            )
            if is_sw and isinstance(sv, sc.Dm)
            else None
        )
        if new_sl.allocated(eff) > cl_sl:
            continue
        mid, tdma, seen, q = set[sc.OpId](), set[sc.OpId](), set[sc.ValId](), [sw_op.outs[0]]
        parent: dict[sc.OpId, sc.OpId | None] = {}
        by_out: dict[sc.ValId, sc.OpId] = {}
        while q:
            if (v := q.pop()) in seen:
                continue
            seen.add(v)
            for c in uses_of.get(v, ()):
                if (
                    opd.single_xfer(c) is None
                    or (p := opd.dm_parts(ir.values[c.outs[0]])) is None
                    or p[0].cluster != dst.cluster
                    or (p[1] and (p[0].cluster != p[1].cluster or p[0].slice != p[1].slice))
                ):
                    continue
                if isinstance(c.method, mt.DirectMethod) and p[0].slice == dst.slice:
                    parent[c.id], by_out[c.outs[0]] = by_out.get(v), c.id
                    q.append(c.outs[0])
                elif (
                    isinstance(c.method, mt.TdmaMethod)
                    and (bo := co.outer_broadcast(p[0].slice)) >= pad_tot
                    and bo % pad_tot == 0
                ):
                    tdma.add(c.id)
                    cur = by_out.get(v)
                    while cur is not None and cur not in mid:
                        mid.add(cur)
                        cur = parent.get(cur)
        if not tdma:
            continue
        norm_fused = False
        if is_sw and isinstance(on := opd.with_dm(dst, new_sl), sc.Dm):
            norm_fused = fuse_norm_hbm(sw_op, av0, on, new_sl, eff)
        if is_sw and hit is None and not norm_fused:
            continue
        if isinstance(on := opd.with_dm(dst, new_sl), sc.Dm) and (not is_sw or hit is not None):
            if is_sw and hit is not None and isinstance(sw_op.method, mt.SwitchMethod):
                sw_i = synth_transfer_items(
                    sv,
                    on,
                    mt.SwitchMethod(tu=sw_op.method.tu, switch=hit[0]),
                    sw_op.tag,
                    (eff, mach),
                )[0]
                ow_s = visa.ops.get(sw_op.id)
                its = (
                    tuple(sw_i if isinstance(i, work.Switch) else i for i in ow_s.items)
                    if ow_s and any(isinstance(i, work.Switch) for i in ow_s.items)
                    else (sw_i,)
                )
            else:
                its = synth_transfer_items(sv, on, mt.TdmaMethod(), sw_op.tag, (eff, mach))
            bf_map.setdefault(sw_op.id, []).append(
                opd.mk_choice({av0: sv}, {sw_op.outs[0]: on}, on, its)
            )
        for oid in mid | tdma:
            if (av := opd.single_xfer(o := op_by[oid])) is None or (
                in_n := opd.with_dm(ir.values[av], new_sl)
            ) is None:
                continue
            ovt = ir.values[o.outs[0]]
            if oid in tdma and in_n == ovt:
                bf_map.setdefault(oid, []).append(
                    opd.mk_choice({av: in_n}, {o.outs[0]: ovt}, ovt, (), elided=True)
                )
            elif oid not in tdma and (out_n := opd.with_dm(ovt, new_sl)) is not None:
                bf_map.setdefault(oid, []).append(
                    opd.mk_choice(
                        {av: in_n},
                        {o.outs[0]: out_n},
                        out_n,
                        visa.ops[oid].items if oid in visa.ops else None,
                    )
                )
        if is_hbm and isinstance(sv, sc.Hbm):
            for t_oid in tdma:
                t_op = op_by[t_oid]
                if not isinstance(t_ovt := ir.values[t_op.outs[0]], sc.Scaled):
                    continue
                for sh_vt in bcast_shard_layouts(t_ovt, ir, ctx.shape, mach):
                    if not isinstance(sh_d := sh_vt.data, sc.Dm):
                        continue
                    sh_sl, sh_el = sh_d.slice, sh_d.element
                    if not any(
                        isinstance(lf, mp.Broadcast) and lf.size >= 2 for lf in co.leaves(sh_sl)
                    ):
                        continue
                    src_el = quant_src_elem(sh_el)
                    h_out = opd.with_dm(dst, sh_sl, src_el)
                    if not isinstance(h_out, sc.Dm):
                        continue
                    if value_tile_error(h_out, "", mach.chip, {**h_out.axis_sizes(), **ext}):
                        continue
                    k_sh = max(1, dst.slice_size(eff) // max(1, h_out.slice_size(eff)))
                    h_its = synth_transfer_items(sv, h_out, mt.TdmaMethod(), sw_op.tag, (eff, mach))
                    mid_ok = True
                    m_entries: list[tuple[sc.OpId, opd.LayoutChoice]] = []
                    for m_oid in mid:
                        m_op = op_by[m_oid]
                        if (m_av := opd.single_xfer(m_op)) is None:
                            mid_ok = False
                            break
                        m_in = opd.with_dm(ir.values[m_av], sh_sl, src_el)
                        m_ovt = ir.values[m_op.outs[0]]
                        m_out = (
                            sh_vt
                            if isinstance(m_ovt, sc.Scaled)
                            else opd.with_dm(m_ovt, sh_sl, src_el)
                        )
                        if m_in is None or m_out is None:
                            mid_ok = False
                            break
                        m_dm = m_out.data if isinstance(m_out, sc.Scaled) else m_out
                        m_ow = visa.ops.get(m_oid)
                        if m_ow is not None and isinstance(m_dm, sc.Dm) and k_sh > 1:
                            n_sl, ape = opd.slice_pe(
                                m_dm, eff, mach.chip.cluster.pe.slices, logical=True
                            )
                            m_its: tuple[work.Item, ...] | None = tuple(
                                opd.scale_work(it, k_sh, n_sl, ape) for it in m_ow.items
                            )
                        else:
                            m_its = m_ow.items if m_ow is not None else None
                        m_entries.append(
                            (
                                m_oid,
                                opd.mk_choice({m_av: m_in}, {m_op.outs[0]: m_out}, m_out, m_its),
                            )
                        )
                    if mid_ok and (t_av := opd.single_xfer(t_op)) is not None:
                        bf_map.setdefault(sw_op.id, []).append(
                            opd.mk_choice({av0: sv}, {sw_op.outs[0]: h_out}, h_out, h_its)
                        )
                        for m_oid, m_ch in m_entries:
                            bf_map.setdefault(m_oid, []).append(m_ch)
                        bf_map.setdefault(t_oid, []).append(
                            opd.mk_choice(
                                {t_av: sh_vt}, {t_op.outs[0]: sh_vt}, sh_vt, (), elided=True
                            )
                        )
    return bf_map


def bcast_shard_layouts(
    vt: sc.Scaled, ir: sc.ScheduleIr, shape: Shape, mach: Machine
) -> tuple[sc.Scaled, ...]:
    Pair, St, Mod, Sym, Bc = mp.Pair, mp.Stride, mp.Modulo, mp.Symbol, mp.Broadcast
    if (
        (sd := opd.scaled_dm(vt)) is None
        or not (isinstance(sl := sd[0].slice, Pair) and isinstance(sl.left, Bc))
        or (b_sz := sl.left.size) < 2
        or (b_sz & (b_sz - 1)) != 0
        or not (cands := sorted((el := sd[0].element).axes() - sl.axes()))
    ):
        return ()
    eff = {**vt.axis_sizes(), **dict(shape.axes)}
    raw_factors = co.normalize_factors(el, eff) or ()
    joined_factors: list[co.Factor] = []
    for f in raw_factors:
        jf = (
            co.join_factors(joined_factors[-1], f) or co.join_factors(f, joined_factors[-1])
            if joined_factors
            else None
        )
        if jf is not None:
            joined_factors[-1] = jf
        else:
            joined_factors.append(f)
    el_factors = tuple(joined_factors)
    out: list[sc.Scaled] = []
    seen_k: set[opd.StructKey] = set()
    for ax in cands:
        eff_hi = co.fold_hi_extent(ir, ax, eff)
        ax_ext = eff.get(ax, 0)
        modes: list[tuple[str, int, int]] = [(ax, ax_ext, 1)]
        for f in raw_factors:
            if (
                f.axis == ax
                and f.kind is co.FactorKind.AXIS
                and f.stride > 1
                and (ax, ax_ext, f.stride) not in modes
            ):
                modes.append((ax, ax_ext, f.stride))
        if (
            isinstance(el, Pair)
            and isinstance(ln := el.left, Mod)
            and isinstance(el.right, Pair)
            and isinstance(ln.inner, Sym)
            and ln.inner.symbol == ax
            and isinstance(sr := el.right.left, St)
            and isinstance(sr.inner, Sym)
            and sr.inner.symbol == ax
            and sr.stride == ln.modulo >= 2
        ):
            mode = (ln.inner.symbol, eff.get(ln.inner.symbol, ln.inner.size), ln.modulo)
            if mode not in modes:
                modes.append(mode)
        for sn, ex, lm in modes:
            sym = Sym(symbol=sn, size=ex)
            for k in (1 << j for j in range(1, b_sz.bit_length())):
                if ex >= lm * k and ex % (lm * k) == 0 and eff_hi.get(sn, ex) % k == 0:
                    if (
                        not any(
                            co.split_factor(f, k) is not None
                            for f in el_factors
                            if f.axis == sn and f.kind is co.FactorKind.AXIS
                        )
                        and lm == 1
                    ):
                        continue
                    me = co.modulo(co.stride(sym, lm) if lm > 1 else sym, k)
                    ld: mp.Mapping = me if k == b_sz else co.pair(Bc(size=b_sz // k), me)
                    if isinstance(
                        cand := opd.with_dm(
                            vt,
                            co.pair(ld, sl.right),
                            co.cut_axis(el, sn, k, lm),
                            co.cut_axis(sd[1].element, sn, k, lm),
                        ),
                        sc.Scaled,
                    ) and any(
                        value_tile_error(cand, sn, mach.chip, e) is None for e in (eff, eff_hi)
                    ):
                        ck = opd.value_key(cand)
                        if ck not in seen_k:
                            seen_k.add(ck)
                            out.append(cand)
    return tuple(out)


def slice_factor_choices(
    op: sc.Op, ir: sc.ScheduleIr, visa: VisaIr, shape: Shape, mach: Machine
) -> tuple[opd.LayoutChoice, ...]:
    Pair, St, Mod, Pad, Sym, Bc = mp.Pair, mp.Stride, mp.Modulo, mp.Padding, mp.Symbol, mp.Broadcast
    Dm, Scaled = sc.Dm, sc.Scaled
    if (
        not op.outs
        or op.aliases
        or (ow := visa.ops.get(op.id)) is None
        or not ow.items
        or (parts := opd.dm_parts(out_raw := ir.values[op.outs[0]])) is None
    ):
        return ()
    is_sw = op.is_transfer and isinstance(op.method, mt.SwitchMethod) and len(op.args) == 1
    out_dm, out_sc = parts
    pe, pes = mach.chip.cluster.pe, mach.chip.cluster.pes
    cl_sl, flit, sram = pes * pe.slices, pe.instruction_size, pe.sram
    eff = {**out_raw.axis_sizes(), **dict(shape.axes)}
    base_in = {v: ir.values[v] for v in opd.op_vals(op)}
    out_map, out_list = {v: ir.values[v] for v in op.outs}, list[opd.LayoutChoice]()
    ve_te = any(isinstance(i, work.Ve | work.Te) for i in ow.items) and not any(
        isinstance(i, work.Dpe | work.Switch | work.Link) for i in ow.items
    )
    if (
        not is_sw
        and ve_te
        and isinstance(out_raw, Dm)
        and (
            ex_c := sorted(
                (out_dm.element.axes() & out_dm.slice.axes())
                - {p.axis.symbol for p in op.params if isinstance(p, sc.AxisParam)}
            )
        )
        and co.partial_pad_factor(out_dm.slice, eff) >= 2
        and isinstance(out_dm.element, Pair)
        and isinstance(el_m := out_dm.element.left, Mod)
        and isinstance(sym_e := el_m.inner, Sym)
        and sym_e.symbol in ex_c
    ):
        ax_e, ls = sym_e.symbol, co.leaves(out_dm.slice)
        u_p = next((p for x in ls if (p := co.is_unit_pad(x))), 0)
        sp_n = next(
            (
                x
                for x in ls
                if isinstance(x, Pad)
                and isinstance(x.inner, St)
                and isinstance(x.inner.inner, Sym)
                and x.inner.inner.symbol == ax_e
            ),
            None,
        )
        sl_st, sl_p = (
            (sp_n.inner.stride, sp_n.padding)
            if isinstance(sp_n, Pad) and isinstance(sp_n.inner, St)
            else (0, 0)
        )
        fh = co.fold_hi_extent(ir, ax_e, eff).get(ax_e, sym_e.size)
        sc_n = max(sym_e.size, min(sl_p * sl_st // 2, fh)) // sl_st if sl_st else 0
        s_fac = sl_p // sc_n if sc_n > 0 and sl_p % sc_n == 0 else 1
        k = u_p * max(1, s_fac)
        if u_p >= 2 and sl_st == el_m.modulo and sl_p > 0 and k >= 2 and el_m.modulo % k == 0:
            rm_e, rem_r = co.modulo(sym_e, u_p), el_m.modulo // k
            st_e, nst_v = co.stride(sym_e, u_p), sl_st // max(1, s_fac)
            nel = co.pair(co.modulo(st_e, rem_r) if rem_r > 1 else st_e, out_dm.element.right)
            nst: mp.Mapping = co.stride(sym_e, nst_v)
            nst_n = co.pad(nst, sl_p) if sym_e.size // nst_v < sl_p else nst

            def rw(n: mp.Mapping, sw_f: bool) -> mp.Mapping:
                if (
                    sw_f
                    and isinstance(n, Pair)
                    and co.is_unit_pad(n.left)
                    and isinstance(n.right, Pair)
                ):
                    return co.pair(n.right.left, co.pair(rm_e, rw(n.right.right, False)))
                return (
                    rm_e
                    if co.is_unit_pad(n) == u_p
                    else nst_n
                    if n == sp_n
                    else co.pair(rw(n.left, False), rw(n.right, False))
                    if isinstance(n, Pair)
                    else n
                )

            for sw_f in (False, True):
                ndm = opd.upd_dm(out_dm, nsl := rw(out_dm.slice, sw_f), nel)
                if (
                    value_tile_error(ndm, ax_e, mach.chip, eff, trf_half=True) is None
                    and 0 < ndm.slice_size(eff) <= sram.trf // 2
                    and ndm.slice_size(eff) % flit == 0
                ):
                    nin = {
                        v: opd.upd_dm(t, nsl, nel if ax_e in t.element.axes() else None)
                        if isinstance(t, Dm) and t.slice == out_dm.slice
                        else t
                        for v, t in base_in.items()
                    }
                    n_sl, ape = opd.slice_pe(ndm, eff, pe.slices, logical=True)
                    out_list.append(
                        opd.mk_choice(
                            nin,
                            {**out_map, op.outs[0]: ndm},
                            ndm,
                            tuple(opd.scale_work(it, k, n_sl, ape) for it in ow.items),
                        )
                    )
    pad_p, cur_sl = co.partial_pad_factor(out_dm.slice, eff), max(1, out_dm.slice.allocated(eff))
    max_f = pad_p if pad_p >= 2 else (cl_sl // cur_sl if cur_sl < cl_sl else 1)
    norm_ax: frozenset[str] = (
        frozenset(p.axis.symbol for p in op.params if isinstance(p, sc.AxisParam))
        if op.op == sc.OpName.NORMALIZE
        else frozenset()
    )
    if (
        (not is_sw and not ve_te)
        or any(isinstance(i, work.Hbm) for i in ow.items)
        or max_f < 2
        or not (cands := sorted((out_dm.element.axes() - out_dm.slice.axes()) - norm_ax))
    ):
        return tuple(out_list)
    src_sw = next((v for v in base_in.values() if isinstance(v, Dm)), None) if is_sw else None
    src_pad = co.partial_pad_factor(src_sw.slice, eff) if src_sw is not None else 1
    for ax in cands:
        ext_ax = eff.get(ax, 0)
        eff_hi, sym = co.fold_hi_extent(ir, ax, eff), Sym(symbol=ax, size=ext_ax)

        def lmod(n: mp.Mapping, cur_ax: str = ax) -> int:
            return next(
                (
                    x.stride
                    for x in co.leaves(n)
                    if isinstance(x, St) and isinstance(x.inner, Sym) and x.inner.symbol == cur_ax
                ),
                0,
            )

        lm0 = lmod(out_dm.element)
        l_mods = (
            (0, lm0)
            if isinstance(out_raw, Scaled)
            and lm0 > 1
            and any(isinstance(v, Dm) and lmod(v.element) == 0 for v in base_in.values())
            else (lm0,)
            if lm0 > 1
            else (0, pe.tu.dpe.mac_rows)
            if (is_sw or pad_p >= 2)
            else (0,)
        )
        for lm in l_mods:
            hi_ax = eff_hi.get(ax, ext_ax)
            avail = hi_ax // lm if lm > 1 and hi_ax % lm == 0 else hi_ax
            for k in (
                f
                for b in range(1, max_f.bit_length())
                if (f := 1 << b) <= min(max_f, avail) and avail % f == 0
            ):
                sl_e = co.modulo(co.stride(sym, lm) if lm > 1 else sym, k)
                upd_el = co.cut_axis(out_dm.element, ax, k, lm)
                for pf in (False, True) if (is_sw and pad_p >= 2 and k < pad_p) else (False,):
                    if pad_p >= 2:
                        if (rp := co.replace_pad_slots(out_dm.slice, sym, k, lm, pf))[1] != 1:
                            continue
                        new_sl = rp[0]
                    else:
                        new_sl = (
                            sl_e
                            if isinstance(out_dm.slice, Bc) and out_dm.slice.size == 1
                            else co.pair(sl_e, out_dm.slice)
                        )
                    new_dm = opd.upd_dm(out_dm, new_sl, upd_el)
                    if is_sw:
                        if src_sw is None:
                            continue
                        opts = [src_sw] + (
                            [
                                opd.upd_dm(
                                    src_sw, sr[0], co.cut_axis(src_sw.element, ax, src_pad, lm)
                                )
                            ]
                            if src_pad >= 2
                            and k >= src_pad
                            and (sr := co.replace_pad_slots(src_sw.slice, sym, src_pad, lm, pf))[1]
                            == 1
                            else []
                        )
                        v0 = next(iter(base_in))
                        sw_ps: list[
                            tuple[dict[sc.ValId, sc.ValueType], tuple[mt.SwitchConfig, int] | None]
                        ] = [
                            ({v0: o}, fr)
                            for o in opts
                            if (
                                fr := rm.switch_route(
                                    (o.slice, new_sl),
                                    (o.element, upd_el),
                                    eff_hi,
                                    (pes, cl_sl),
                                    rm.packet_elems(o.scalar, mach),
                                )
                            )
                        ]
                    else:
                        sw_ps = [
                            (
                                {
                                    vid: opd.upd_dm(vt, new_sl, co.cut_axis(vt.element, ax, k, lm))
                                    if isinstance(vt, Dm)
                                    and vt.slice == out_dm.slice
                                    and ax in vt.axes()
                                    else vt
                                    for vid, vt in base_in.items()
                                },
                                None,
                            )
                        ]
                    sc_el = co.cut_axis(out_sc.element, ax, k, lm) if out_sc is not None else None
                    if (
                        not sw_ps
                        or (cand_out := opd.with_dm(out_raw, new_sl, upd_el, sc_el)) is None
                    ):
                        continue
                    for new_in, fr_hit in sw_ps:
                        if (
                            not all(
                                any(
                                    value_tile_error(v, ax, mach.chip, e, trf_half=True) is None
                                    for e in (eff, eff_hi)
                                )
                                and (
                                    not isinstance(v, Dm)
                                    or any(
                                        v.slice_size(e) > 0 and v.slice_size(e) % flit == 0
                                        for e in (eff, eff_hi)
                                    )
                                )
                                for v in (cand_out, *new_in.values())
                            )
                            or min(new_dm.slice_size(eff), new_dm.slice_size(eff_hi))
                            > sram.trf // 2
                            or (
                                isinstance(cand_out, Scaled)
                                and min(
                                    cand_out.scale.slice_size(eff),
                                    cand_out.scale.slice_size(eff_hi),
                                )
                                > sram.vrf_usable
                            )
                        ):
                            continue
                        n_sl, ape = opd.slice_pe(new_dm, eff_hi, pe.slices, logical=True)
                        it_s = tuple(
                            replace(
                                opd.make_sw(
                                    it.origin,
                                    fr_hit,
                                    it.bytes_count,
                                    max(1, math.ceil(it.slice_bytes / k))
                                    if it.slice_bytes is not None
                                    else max(1, new_dm.slice_size(eff)),
                                    it.unit,
                                ),
                                axes=it.axes,
                            )
                            if fr_hit is not None and isinstance(it, work.Switch)
                            else opd.scale_work(it, k, n_sl, ape)
                            for it in ow.items
                        )
                        out_list.append(
                            opd.mk_choice(new_in, {**out_map, op.outs[0]: cand_out}, cand_out, it_s)
                        )
    return tuple(out_list)
