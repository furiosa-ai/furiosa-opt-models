"""DM compute `SliceFactor` translayout and `Contract` sharding `LayoutChoice` builders."""

from __future__ import annotations

import math
from dataclasses import replace
from types import MappingProxyType

from ....cost.events import Shape
from ....ir import work
from ....ir.mapping import Broadcast, Mapping, Modulo, Padding, Pair, Stride, Symbol
from ....ir.schedule.ir import Dm, Op, Scaled, ScheduleIr, Trf, Val, ValId, ValueType, Vrf
from ....ir.visa.ir import VisaIr
from ....machine import Machine
from .layout_coal import LayoutChoice
from .tiles import value_tile_error

__all__ = ["contraction_choices", "slice_factor_choices"]


def slice_factor_choices(
    op: Op, schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine
) -> tuple[LayoutChoice, ...]:
    """Enumerates power-of-2 `SliceFactor` translayouts sharding idle/padded slices for DM VE/TE."""
    if not op.outs or op.aliases or (ow := visa.ops.get(op.id)) is None or not ow.items:
        return ()
    if not any(isinstance(it, work.Ve | work.Te) for it in ow.items) or any(
        isinstance(it, work.Dpe | work.Hbm | work.Switch | work.Link) for it in ow.items
    ):
        return ()
    out_raw = schedule.values[op.outs[0]]
    out_dm = out_raw.data if isinstance(out_raw, Scaled) else out_raw
    out_sc = out_raw.scale if isinstance(out_raw, Scaled) else None
    if not isinstance(out_dm, Dm):
        return ()
    pe = machine.chip.cluster.pe
    cl_sl, flit, sram = machine.chip.cluster.pes * pe.slices, pe.instruction_size, pe.sram
    eff = {**out_raw.axis_sizes(), **dict(shape.axes)}

    def find_pad(n: Mapping) -> int:
        if isinstance(n, Padding) and isinstance(n.inner, Broadcast) and n.inner.size == 1:
            return n.padding if n.padding >= 2 and (n.padding & (n.padding - 1)) == 0 else 0
        return max(find_pad(n.right), find_pad(n.left)) if isinstance(n, Pair) else 0

    pad_p, cur_sl = find_pad(out_dm.slice), max(1, out_dm.slice.allocated(eff))
    max_f = pad_p if pad_p >= 2 else (cl_sl // cur_sl if cur_sl < cl_sl else 1)
    cands = sorted(out_dm.element.axes() - out_dm.slice.axes())
    if max_f < 2 or not cands:
        return ()
    ax = cands[0]
    ext_ax = eff.get(ax, 0)

    def lane_mod(n: Mapping) -> int:
        if isinstance(n, Stride) and isinstance(n.inner, Symbol) and n.inner.symbol == ax:
            return n.stride
        return (lane_mod(n.left) or lane_mod(n.right)) if isinstance(n, Pair) else 0

    l_mod = lane_mod(out_dm.element)
    avail = ext_ax // l_mod if l_mod > 1 and ext_ax % l_mod == 0 else ext_ax
    facs = [
        1 << b
        for b in range(1, max_f.bit_length())
        if (1 << b) <= min(max_f, avail) and avail % (1 << b) == 0
    ]
    if not facs:
        return ()
    sym = Symbol(symbol=ax, size=ext_ax)
    base_in = {a.val: schedule.values[a.val] for a in op.args if isinstance(a, Val)}

    def rep_pad(n: Mapping, expr: Mapping, k: int) -> tuple[Mapping, bool]:
        if (
            isinstance(n, Padding)
            and isinstance(n.inner, Broadcast)
            and n.inner.size == 1
            and n.padding == pad_p
        ):
            if k == pad_p:
                return expr, True
            rem = Padding(inner=Broadcast(size=1), padding=pad_p // k, padding_kind=n.padding_kind)
            return Pair(left=expr, right=rem), True
        if isinstance(n, Pair):
            rn, hr = rep_pad(n.right, expr, k)
            if hr:
                return Pair(left=n.left, right=rn), True
            ln, hl = rep_pad(n.left, expr, k)
            return Pair(left=ln, right=n.right), hl
        return n, False

    def cut_el(n: Mapping, k: int, lane: bool) -> Mapping:
        if lane and isinstance(n, Stride) and isinstance(n.inner, Symbol) and n.inner.symbol == ax:
            return Stride(inner=n.inner, stride=n.stride * k)
        if not lane and isinstance(n, Symbol) and n.symbol == ax:
            return Stride(inner=n, stride=k)
        if isinstance(n, Pair):
            return Pair(left=cut_el(n.left, k, lane), right=cut_el(n.right, k, lane))
        return n

    def scale_it(it: work.Item, k: int, n_sl: int) -> work.Item:
        if isinstance(it, work.Ve):
            if it.slice_ops is not None:
                return replace(it, slice_ops=max(1, math.ceil(it.slice_ops / k)))
            return replace(it, ops=max(1, math.ceil(it.ops / k)))
        if isinstance(it, work.Te):
            if it.slice_bytes is not None:
                return replace(it, slice_bytes=max(1, math.ceil(it.slice_bytes / k)))
            return replace(it, bytes_count=max(1, math.ceil(it.bytes_count / k)))
        if isinstance(it, work.Sram):
            n_pe = max(1, (n_sl + pe.slices - 1) // pe.slices)
            if it.slice_bytes is not None:
                sb = max(1, math.ceil(it.slice_bytes / k))
                return replace(it, slice_bytes=sb, active_slices=n_sl)
            return replace(it, active_slices=n_sl, active_pes=n_pe)
        return it

    out_list: list[LayoutChoice] = []
    for k in facs:
        inner_e: Mapping = Stride(inner=sym, stride=l_mod) if l_mod > 1 else sym
        sl_e: Mapping = Modulo(inner=inner_e, modulo=k)
        is1 = isinstance(out_dm.slice, Broadcast) and out_dm.slice.size == 1
        new_sl = (
            rep_pad(out_dm.slice, sl_e, k)[0]
            if pad_p >= 2
            else (sl_e if is1 else Pair(left=sl_e, right=out_dm.slice))
        )
        upd_el = cut_el(out_dm.element, k, l_mod > 1)
        new_dm = out_dm.model_copy(update={"slice": new_sl, "element": upd_el})
        if isinstance(out_sc, Dm):
            new_sc = out_sc.model_copy(
                update={"slice": new_sl, "element": cut_el(out_sc.element, k, False)}
            )
            cand_out: ValueType = Scaled(data=new_dm, scale=new_sc)
        else:
            cand_out = new_dm
        new_in: dict[ValId, ValueType] = {}
        for vid, vt in base_in.items():
            if isinstance(vt, Dm) and vt.slice == out_dm.slice and ax in vt.element.axes():
                new_in[vid] = vt.model_copy(
                    update={"slice": new_sl, "element": cut_el(vt.element, k, False)}
                )
            else:
                new_in[vid] = vt
        check_vals = (cand_out, *new_in.values())
        if any(
            value_tile_error(v, ax, machine.chip, eff, trf_half=True) is not None
            or (isinstance(v, Dm) and (v.slice_size(eff) <= 0 or v.slice_size(eff) % flit != 0))
            for v in check_vals
        ):
            continue
        if isinstance(cand_out, Scaled) and cand_out.scale.slice_size(eff) > sram.vrf_usable:
            continue
        if new_dm.slice_size(eff) > sram.trf // 2:
            continue
        n_sl = max(1, new_dm.cluster.allocated(eff)) * max(1, new_dm.slice.logical(eff))
        out_list.append(
            LayoutChoice(
                MappingProxyType(new_in), cand_out, tuple(scale_it(it, k, n_sl) for it in ow.items)
            )
        )
    return tuple(out_list)


def contraction_choices(
    op: Op, schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine
) -> tuple[LayoutChoice, ...]:
    """Proposes `(ClusterSharding, TrfOperand)` layouts for `Contract` (including `Trf` inputs)."""
    ow = visa.ops.get(op.id)
    has_dpe = op.op == "Contract" or (
        ow is not None and any(isinstance(it, work.Dpe) for it in ow.items)
    )
    if not has_dpe or not op.outs:
        return ()
    out_t = schedule.values[op.outs[0]]
    clusters = machine.chip.clusters
    eff = {**out_t.axis_sizes(), **dict(shape.axes)}
    if not isinstance(out_t, Dm) or clusters < 2 or out_t.cluster.allocated(eff) < clusters:
        return ()
    base_in = {a.val: schedule.values[a.val] for a in op.args if isinstance(a, Val)}
    trf_cap = machine.chip.cluster.pe.sram.trf // 2
    out_ax = out_t.axes()
    in_ax_cnt: dict[str, int] = {}
    for vt in base_in.values():
        for ax in vt.axes() - out_ax:
            in_ax_cnt[ax] = in_ax_cnt.get(ax, 0) + 1
    red_axes = sorted(ax for ax, cnt in in_ax_cnt.items() if cnt >= 2)
    if not red_axes:
        return ()
    k_ax = red_axes[0]
    k_cl = Modulo(inner=Symbol(symbol=k_ax, size=eff.get(k_ax, 0)), modulo=clusters)
    if k_cl == out_t.cluster:
        return ()
    new_in: dict[ValId, ValueType] = {}
    for vid, vt in base_in.items():
        if isinstance(vt, Trf) and k_ax in vt.axes():
            upd = vt.model_copy(update={"cluster": k_cl})
            if upd.slice_size(eff) > trf_cap:
                return ()
            new_in[vid] = upd
        elif isinstance(vt, Scaled) and isinstance(vt.data, Trf | Dm) and k_ax in vt.axes():
            upd_d = vt.data.model_copy(update={"cluster": k_cl})
            upd_s = (
                vt.scale.model_copy(update={"cluster": k_cl})
                if isinstance(vt.scale, Dm | Trf | Vrf)
                else vt.scale
            )
            if isinstance(upd_d, Trf) and upd_d.slice_size(eff) > trf_cap:
                return ()
            new_in[vid] = Scaled(data=upd_d, scale=upd_s)
        elif isinstance(vt, Dm) and k_ax in vt.axes():
            new_in[vid] = vt.model_copy(update={"cluster": k_cl})
        else:
            new_in[vid] = vt
    return (LayoutChoice(MappingProxyType(new_in), out_t.model_copy(update={"cluster": k_cl})),)
