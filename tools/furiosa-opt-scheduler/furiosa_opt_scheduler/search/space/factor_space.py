"""Factor-algebra `(Row_slice, Out_slice)` layout combinations for `Switch -> Contract`."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping as PyMapping

from ...cost.transfer_synth import synth_op_items, synth_transfer_items
from ...ir import mapping as mp
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from . import coordinates as co
from . import legality as leg
from . import operand as opd
from .tiles import value_tile_error

__all__ = [
    "repartition_slice",
    "row_slice_combinations",
    "split_weight_dm",
]


def split_weight_dm(
    wt: sc.ValueType, k: int, k_axes: frozenset[str], eff: PyMapping[str, int]
) -> tuple[sc.ValueType, tuple[mp.Factor, ...]] | None:
    """Replicates weight `Dm` (`Scaled<Dm, Dm>`) across `k` row groups via `mp.move_factors`."""
    sizes = {**wt.axis_sizes(), **eff}

    def split_dm(dm: sc.Dm) -> tuple[sc.Dm, tuple[mp.Factor, ...]] | None:
        sf, ef = mp.to_factors(dm.slice, sizes), mp.to_factors(dm.element, sizes)
        if sf is None or ef is None:
            return None
        mv = mp.move_factors(
            sf,
            ef,
            k,
            mp.MoveRule(exclude=k_axes, allow_bcast=False, prefix_bcast=True),
        )
        if mv is None:
            return None
        return (
            dm.model_copy(
                update={
                    "slice": mp.factors_to_mapping(mv[0], sizes),
                    "element": mp.factors_to_mapping(mv[1], sizes),
                }
            ),
            mv[2],
        )

    if isinstance(wt, sc.Scaled) and (sd := opd.scaled_dm(wt)) is not None:
        wd, ws = sd
        res = split_dm(wd)
        sf = mp.to_factors(ws.slice, sizes)
        if res is None or sf is None:
            return None
        nwd, moved = res
        sc_mv = mp.move_factors(
            sf,
            (),
            k,
            mp.MoveRule(
                exclude=frozenset(sizes), allow_pad=False, allow_bcast=True, prefix_bcast=True
            ),
        )
        if sc_mv is None:
            return None
        sc_sl = mp.factors_to_mapping(sc_mv[0], sizes)
        return (
            wt.model_copy(update={"data": nwd, "scale": ws.model_copy(update={"slice": sc_sl})}),
            moved,
        )
    if isinstance(wt, sc.Dm):
        return split_dm(wt)
    return None


def repartition_slice(
    vt: sc.ValueType,
    row_f: co.Factor,
    r: int,
    ext: PyMapping[str, int],
    mach: opd.Machine,
) -> sc.ValueType | None:
    """Splits `row_f` in `vt.slice` by `r`, placing outer `r` at outermost `Slice`."""
    if not isinstance(vt, sc.Dm | sc.Vrf):
        return None
    sizes = {**vt.axis_sizes(), **ext}
    if (sp_r := co.split_factor(row_f, row_f.extent // r)) is None:
        return None
    r_outer, r_inner = sp_r

    def walk(node: mp.Mapping) -> tuple[mp.Mapping, bool]:
        if co.normalize_factors(node, sizes) == (row_f,):
            return co.factor_to_mapping(r_inner, sizes), True
        if isinstance(node, mp.Padding):
            if co.normalize_factors(node.inner, sizes) == (row_f,) and node.padding % r == 0:
                in_m = co.factor_to_mapping(r_inner, sizes)
                return co.pad(in_m, node.padding // r, node.padding_kind), True
            return node, False
        if isinstance(node, mp.Pair):
            rt, hr = walk(node.right)
            if hr:
                return co.pair(node.left, rt), True
            lf, hl = walk(node.left)
            if hl:
                return co.pair(lf, node.right), True
        return node, False

    new_sl, hit = walk(vt.slice)
    if not hit:
        return None
    cand = vt.model_copy(update={"slice": co.pair(co.factor_to_mapping(r_outer, sizes), new_sl)})
    c_sz = {**cand.axis_sizes(), **ext}
    if cand.slice.allocated(c_sz) != vt.slice.allocated(sizes):
        return None
    err = value_tile_error(cand, row_f.axis, mach.chip, c_sz)
    return cand if err is None else None


def row_slice_combinations(
    all_ops: tuple[sc.Op, ...],
    uses_of: PyMapping[sc.ValId, list[sc.Op]],
    ctx: opd.SpaceCtx,
) -> dict[sc.OpId, list[opd.LayoutChoice]]:
    """Enumerates legal `(Row_slice=r, Out_slice=S//r)` factor combinations."""
    ir, visa, mach = ctx.schedule, ctx.visa, ctx.machine
    ext, prod_by = dict(ctx.shape.axes), {v: o for o in all_ops for v in o.outs}
    out_map: dict[sc.OpId, list[opd.LayoutChoice]] = {}

    def env_of(vt: sc.ValueType) -> tuple[dict[str, int], opd.Machine]:
        return ({**vt.axis_sizes(), **ext}, mach)

    def v_args(op: sc.Op) -> dict[sc.ValId, sc.ValueType]:
        return {a.val: ir.values[a.val] for a in op.args if isinstance(a, sc.Val)}

    for sw_op in all_ops:
        if (
            not sw_op.is_transfer
            or not isinstance(sw_op.method, mt.SwitchMethod)
            or not isinstance(b1 := sw_op.method.switch, mt.Broadcast1)
            or b1.slice1 < 4
            or sw_op.aliases
            or len(sw_op.outs) != 1
            or (src_v := opd.single_xfer(sw_op)) is None
        ):
            continue
        src_t, dst_t = ir.values[src_v], ir.values[sw_op.outs[0]]
        if not (isinstance(src_t, sc.Dm) and isinstance(dst_t, sc.Trf)):
            continue
        sizes = {**src_t.axis_sizes(), **dst_t.axis_sizes(), **ext}
        s_sl = co.normalize_factors(src_t.slice, sizes)
        d_sl = co.normalize_factors(dst_t.slice, sizes)
        d_el = co.normalize_factors(dst_t.element, sizes)
        if not s_sl or not d_sl or not d_el:
            continue
        rf = next((f for f in s_sl if f.kind is co.FactorKind.AXIS and f.extent == b1.slice1), None)
        of = next((f for f in d_sl if f.kind is co.FactorKind.AXIS and f.extent == b1.slice1), None)
        if rf is None or of is None or rf not in d_el:
            continue
        k_axes = frozenset(f.axis for f in s_sl if f.kind is co.FactorKind.AXIS and f != rf)
        contracts = uses_of.get(sw_op.outs[0], ())
        if not contracts or not all(c.is_contract and len(c.outs) == 1 for c in contracts):
            continue

        s_el = co.normalize_factors(src_t.element, sizes)
        r_top = next(
            (
                f
                for f in (s_el or ())
                if f.kind is co.FactorKind.AXIS
                and f.axis == rf.axis
                and f.stride == rf.stride * rf.extent
                and f in d_el
            ),
            None,
        )
        src_op = prod_by.get(src_v)

        for r in (1 << b for b in range(1, b1.slice1.bit_length()) if (1 << b) < b1.slice1):
            if b1.slice1 % r != 0:
                continue
            sp_r, sp_o = co.split_factor(rf, b1.slice1 // r), co.split_factor(of, r)
            if sp_r is None or sp_o is None:
                continue
            o_sub = sp_o[0]
            staged: dict[sc.OpId, opd.LayoutChoice] = {}
            if (
                r_top is not None
                and r_top.extent % r == 0
                and s_el is not None
                and src_op is not None
                and src_op.is_transfer
                and isinstance(src_op.method, mt.TdmaMethod)
            ):
                rf_hi, rf_lo = sp_r
                if r_top.extent == r:
                    r_out = r_top
                    top_rep: tuple[co.Factor, ...] = (rf_hi,)
                elif (sp_top := co.split_factor(r_top, r_top.extent // r)) is not None:
                    r_out, r_top_in = sp_top
                    top_rep = (r_top_in, rf_hi)
                else:
                    continue
                ns_sl = tuple(
                    x for f in s_sl for x in ((r_out, rf_lo) if f == rf else (f,))
                )
                ns_el = tuple(
                    x for f in s_el for x in (top_rep if f == r_top else (f,))
                )
                nsrc = src_t.model_copy(
                    update={
                        "slice": co.factors_to_mapping(ns_sl, sizes),
                        "element": co.factors_to_mapping(ns_el, sizes),
                    }
                )
                trf_sl = co.factors_to_mapping(
                    (r_out, *(o_sub if f == of else f for f in d_sl)), sizes
                )
                nd_el = tuple(
                    x
                    for f in d_el
                    for x in (top_rep if f == r_top else ((rf_lo,) if f == rf else (f,)))
                )
                ntrf = dst_t.model_copy(
                    update={"slice": trf_sl, "element": co.factors_to_mapping(nd_el, sizes)}
                )
                if not leg.trf_switch_legal(nsrc, ntrf, mach, sizes):
                    continue
                s_in = v_args(src_op)
                s_its = synth_op_items(src_op, s_in, nsrc, src_op.method, env_of(nsrc))
                staged[src_op.id] = opd.mk_choice(s_in, {src_v: nsrc}, nsrc, s_its)
                rf_down = co.Factor(rf.axis, rf.stride, rf.extent * r_top.extent)
            else:
                r_out, r_in = sp_r
                nsrc = src_t
                trf_sl = co.factors_to_mapping(
                    (r_out, *(o_sub if f == of else f for f in d_sl)), sizes
                )
                trf_el = co.factors_to_mapping(
                    tuple(r_in if f == rf else f for f in d_el), sizes
                )
                ntrf = dst_t.model_copy(update={"slice": trf_sl, "element": trf_el})
                rf_down = rf
            if value_tile_error(ntrf, rf.axis, mach.chip, sizes, trf_half=True) is not None:
                continue
            vmap: dict[sc.ValId, sc.ValueType] = {src_v: nsrc, sw_op.outs[0]: ntrf}
            sw_m = mt.SwitchMethod(
                tu=sw_op.method.tu, switch=mt.Broadcast1(slice1=b1.slice1 // r, slice0=b1.slice0)
            )
            sw_its = synth_transfer_items(nsrc, ntrf, sw_m, sw_op.tag, (sizes, mach))
            staged[sw_op.id] = opd.mk_choice({src_v: nsrc}, {sw_op.outs[0]: ntrf}, ntrf, sw_its)
            ok = True

            for c in contracts:
                c_in: dict[sc.ValId, sc.ValueType] = {}
                c_moved: tuple[mp.Factor, ...] = ()
                c_vals = [a.val for a in c.args if isinstance(a, sc.Val)]
                for vid in c_vals:
                    vt = ir.values[vid]
                    if (
                        vid != sw_op.outs[0]
                        and isinstance(vt, sc.Scaled | sc.Dm)
                        and bool(vt.axes() & k_axes)
                        and rf.axis not in vt.axes()
                    ):
                        if (wres := split_weight_dm(vt, r, k_axes, ext)) is not None:
                            c_moved = wres[1]
                        break
                for vid in c_vals:
                    if vid in vmap:
                        c_in[vid] = vmap[vid]
                        continue
                    vt, pop = ir.values[vid], prod_by.get(vid)
                    if pop is None or not pop.is_transfer:
                        ok = False
                        break
                    is_wt = (
                        isinstance(vt, sc.Scaled | sc.Dm)
                        and bool(vt.axes() & k_axes)
                        and rf.axis not in vt.axes()
                    )
                    if is_wt:
                        wres = split_weight_dm(vt, r, k_axes, ext)
                        if wres is None:
                            ok = False
                            break
                        nwt = wres[0]
                        w_dm = nwt.data if isinstance(nwt, sc.Scaled) else nwt
                        if (
                            isinstance(w_dm, sc.Dm)
                            and w_dm.slice_size(ext) > leg.max_replicated_weight_dm(mach)
                        ):
                            ok = False
                            break
                        win = v_args(pop)
                        wits = synth_op_items(pop, win, nwt, pop.method, env_of(nwt))
                        staged[pop.id] = opd.mk_choice(win, {vid: nwt}, nwt, wits)
                        vmap[vid] = c_in[vid] = nwt
                    elif (nvt := repartition_slice(vt, rf_down, r, ext, mach)) is not None and (
                        pv := opd.single_xfer(pop)
                    ) is not None:
                        if isinstance(nvt, sc.Vrf) and c_moved and of.axis in nvt.slice.axes():
                            nsz = {**nvt.axis_sizes(), **ext}
                            nf = co.normalize_factors(nvt.slice, nsz)
                            if nf is not None and any(f == of for f in nf):
                                rem_f: list[co.Factor] = []
                                for f in nf:
                                    if f == of:
                                        rem_f.append(o_sub)
                                    else:
                                        for mv in c_moved:
                                            if f.kind is co.FactorKind.AXIS and f.axis == mv.axis:
                                                rem_f.append(mv)
                                        rem_f.append(f)
                                nvt = nvt.model_copy(
                                    update={"slice": co.factors_to_mapping(rem_f, nsz)}
                                )
                        ps_nv = repartition_slice(ir.values[pv], rf_down, r, ext, mach)
                        pp = prod_by.get(pv)
                        if pv in vmap:
                            src_nv = vmap[pv]
                        elif ps_nv is not None and pp is not None and pp.is_transfer:
                            pp_in = v_args(pp)
                            if (
                                isinstance(pp.method, mt.SwitchMethod)
                                and len(pp_in) == 1
                                and isinstance(p_src := next(iter(pp_in.values())), sc.Dm)
                                and isinstance(ps_nv, sc.Dm | sc.Vrf)
                                and leg.switch_transfer_legal(p_src, ps_nv, mach, ext) is None
                            ):
                                ok = False
                                break
                            pp_its = synth_op_items(pp, pp_in, ps_nv, pp.method, env_of(ps_nv))
                            staged[pp.id] = opd.mk_choice(pp_in, {pv: ps_nv}, ps_nv, pp_its)
                            vmap[pv] = src_nv = ps_nv
                        else:
                            src_nv = ir.values[pv]
                        pits = synth_transfer_items(src_nv, nvt, pop.method, pop.tag, env_of(nvt))
                        staged[pop.id] = opd.mk_choice({pv: src_nv}, {vid: nvt}, nvt, pits)
                        vmap[vid] = c_in[vid] = nvt
                    else:
                        ok = False
                        break
                cout = repartition_slice(ir.values[c.outs[0]], rf_down, r, ext, mach)
                if not ok or cout is None:
                    ok = False
                    break
                cow = visa.ops.get(c.id)
                c_its = cow.items if cow else None
                staged[c.id] = opd.mk_choice(c_in, {c.outs[0]: cout}, cout, c_its)
                vmap[c.outs[0]] = cout
            if ok:
                q: deque[sc.ValId] = deque(c.outs[0] for c in contracts)
                seen_v: set[sc.ValId] = set()
                while q and ok:
                    cv = q.popleft()
                    if cv in seen_v:
                        continue
                    seen_v.add(cv)
                    c_orig = ir.values[cv]
                    for cons in uses_of.get(cv, ()):
                        if cons.id in staged or not cons.outs:
                            continue
                        cvs = [a.val for a in cons.args if isinstance(a, sc.Val)]
                        dvt = ir.values[cons.outs[0]]
                        if cons.is_transfer and (
                            isinstance(dvt, sc.Hbm)
                            or isinstance(cons.method, mt.TdmaMethod | mt.SwitchMethod)
                        ):
                            inl = {v: vmap.get(v, ir.values[v]) for v in cvs}
                            its = synth_op_items(cons, inl, dvt, cons.method, env_of(inl[cv]))
                            staged[cons.id] = opd.mk_choice(inl, {cons.outs[0]: dvt}, dvt, its)
                            continue
                        if (
                            isinstance(c_orig, sc.Dm | sc.Vrf)
                            and isinstance(dvt, sc.Dm | sc.Vrf)
                            and c_orig.slice == dvt.slice
                        ):
                            inl_p: dict[sc.ValId, sc.ValueType] = {}
                            for v in cvs:
                                vtv = ir.values[v]
                                if v in vmap:
                                    inl_p[v] = vmap[v]
                                elif isinstance(vtv, sc.Dm | sc.Vrf) and vtv.slice == c_orig.slice:
                                    nv = repartition_slice(vtv, rf_down, r, ext, mach)
                                    pv_op = prod_by.get(v)
                                    if nv is None or pv_op is None or not pv_op.is_transfer:
                                        ok = False
                                        break
                                    if pv_op.id not in staged:
                                        pi = v_args(pv_op)
                                        pe = env_of(nv)
                                        pits = synth_op_items(pv_op, pi, nv, pv_op.method, pe)
                                        staged[pv_op.id] = opd.mk_choice(pi, {v: nv}, nv, pits)
                                    vmap[v] = inl_p[v] = nv
                                else:
                                    inl_p[v] = vtv
                            on = repartition_slice(dvt, rf_down, r, ext, mach)
                            if not ok or on is None:
                                ok = False
                                break
                            ow_c = visa.ops.get(cons.id)
                            staged[cons.id] = opd.mk_choice(
                                inl_p, {cons.outs[0]: on}, on, ow_c.items if ow_c else None
                            )
                            vmap[cons.outs[0]] = on
                            q.append(cons.outs[0])
                        else:
                            ok = False
                            break
            if ok:
                for oid, ch in staged.items():
                    out_map.setdefault(oid, []).append(ch)
    return out_map
