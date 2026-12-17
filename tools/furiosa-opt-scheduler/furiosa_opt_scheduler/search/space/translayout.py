"""DM compute `SliceFactor` translayout and `256 B`-sector `HbmLayout` search spaces."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import replace

from ...ir import work
from ...ir.mapping import Broadcast, Mapping, Modulo, Padding, Pair, Stride, Symbol, contiguous_run
from ...ir.schedule import IteratorKind, OpKind, Run
from ...ir.schedule import layout as ly
from ...ir.schedule.tile import tile_tensor_error
from ...machine import Machine
from ..program.spacetime.tensor_space import ClusterSharding, TensorRealization, TrfOperand
from .transfer import Transfer, TransferKind, TransferPlan

__all__ = ["compute_slice_plans", "hbm_layout_plans"]


def compute_slice_plans(
    run: Run,
    layouts: PyMapping[str, ly.Tensor],
    ext_list: Sequence[PyMapping[str, int]],
    machine: Machine,
    items: tuple[work.Item, ...],
) -> tuple[tuple[TensorRealization, ...], ...]:
    """Enumerates `SliceFactor` translayouts expanding padded/idle slices for DM compute ops."""
    out_t = layouts.get(run.output) if ext_list and items else None
    if (
        not isinstance(out_t, ly.DmTensor)
        or not any(isinstance(it, work.Ve | work.Te) for it in items)
        or any(isinstance(it, work.Dpe | work.Hbm | work.Switch | work.Link) for it in items)
    ):
        return ()
    pe = machine.chip.cluster.pe
    cl_sl, flit, sram = machine.chip.cluster.pes * pe.slices, pe.instruction_size, pe.sram
    eff0 = {**out_t.axis_sizes(), **ext_list[0]}

    def find_pad(n: Mapping) -> int:
        if isinstance(n, Padding) and isinstance(n.inner, Broadcast) and n.inner.size == 1:
            return n.padding if n.padding >= 2 and (n.padding & (n.padding - 1)) == 0 else 0
        return max(find_pad(n.right), find_pad(n.left)) if isinstance(n, Pair) else 0

    pad_p, cur_sl = find_pad(out_t.slice), max(1, out_t.slice.allocated(eff0))
    max_f = pad_p if pad_p >= 2 else (cl_sl // cur_sl if cur_sl < cl_sl else 1)
    red_ax = {ax for ax, k in run.axes if k == IteratorKind.REDUCTION}
    cands = sorted(out_t.element.axes() - out_t.slice.axes() - red_ax)
    if max_f < 2 or not cands:
        return ()
    ax, ext_ax = cands[0], eff0.get(cands[0], 0)

    def lane_mod(n: Mapping) -> int:
        if isinstance(n, Stride) and isinstance(n.inner, Symbol) and n.inner.symbol == ax:
            return n.stride
        return (lane_mod(n.left) or lane_mod(n.right)) if isinstance(n, Pair) else 0

    l_mod = lane_mod(out_t.element)
    avail = ext_ax // l_mod if l_mod > 1 and ext_ax % l_mod == 0 else ext_ax
    facs = [
        1 << k
        for k in range(1, max_f.bit_length())
        if (1 << k) <= min(max_f, avail) and avail % (1 << k) == 0
    ]
    if not facs:
        return ()
    sc_t = layouts.get(f"{out_t.name}_scales") or layouts.get(f"{out_t.name}_scale")
    sym = Symbol(symbol=ax, size=ext_ax)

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

    def scale_item(it: work.Item, k: int, n_sl: int) -> work.Item:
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
                return replace(
                    it, slice_bytes=max(1, math.ceil(it.slice_bytes / k)), active_slices=n_sl
                )
            return replace(it, active_slices=n_sl, active_pes=n_pe)
        return it

    rows: list[tuple[TensorRealization, ...]] = []
    c_o, t_a = ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION
    for k in facs:
        sl_e: Mapping = Modulo(
            inner=Stride(inner=sym, stride=l_mod) if l_mod > 1 else sym, modulo=k
        )
        is1 = isinstance(out_t.slice, Broadcast) and out_t.slice.size == 1
        new_sl = (
            rep_pad(out_t.slice, sl_e, k)[0]
            if pad_p >= 2
            else (sl_e if is1 else Pair(left=sl_e, right=out_t.slice))
        )
        cand = out_t.model_copy(
            update={"slice": new_sl, "element": cut_el(out_t.element, k, l_mod > 1)}
        )
        cand_sc = (
            sc_t.model_copy(update={"slice": new_sl, "element": cut_el(sc_t.element, k, False)})
            if isinstance(sc_t, ly.DmTensor)
            else None
        )
        in_l = tuple(
            (
                t.name,
                t.model_copy(
                    update={
                        "name": f"{t.name}_sf{k}",
                        "slice": new_sl,
                        "element": cut_el(t.element, k, False),
                    }
                ),
            )
            for o in run.operands
            if isinstance(t := layouts.get(o.name), ly.DmTensor)
            and t.slice == out_t.slice
            and ax in t.element.axes()
        )
        per: list[TensorRealization] = []
        for ext in ext_list:
            eff = {**out_t.axis_sizes(), **ext}
            if any(
                tile_tensor_error(t, ax, machine.chip, eff, trf_half=True) is not None
                or t.slice_size(eff) <= 0
                or t.slice_size(eff) % flit != 0
                for t in (cand, *(t for _, t in in_l))
            ):
                break
            if cand_sc is not None and (
                tile_tensor_error(cand_sc, ax, machine.chip, eff) is not None
                or cand_sc.slice_size(eff) > sram.vrf_usable
            ):
                break
            n_sl = max(1, cand.cluster.allocated(eff)) * max(1, cand.slice.logical(eff))
            plan = TransferPlan(
                TransferKind.DIRECT, None, tuple(scale_item(it, k, n_sl) for it in items)
            )
            per.append(TensorRealization(c_o, t_a, cand, 0, (plan,), True, in_l))
        if len(per) == len(ext_list):
            rows.append(tuple(per))
    return tuple(rows)


def hbm_layout_plans(
    run: Run,
    layouts: PyMapping[str, ly.Tensor],
    ext_list: Sequence[PyMapping[str, int]],
    machine: Machine,
) -> tuple[tuple[TensorRealization, ...], ...]:
    """Enumerates `256 B`-sector-aligned `HbmLayout` choices for sub-sector HBM writes."""
    if run.op_kind not in (OpKind.TILE_STORE, OpKind.TRANSFER) or not ext_list:
        return ()
    dst_t = layouts.get(run.output)
    dm_ops = [t for o in run.operands if isinstance(t := layouts.get(o.name), ly.DmTensor)]
    src_t = dm_ops[0] if dm_ops else None
    if not isinstance(dst_t, ly.HbmTensor) or src_t is None or not isinstance(dst_t.element, Pair):
        return ()
    sec = machine.chip.hbm.write_sector
    eff0 = {**src_t.axis_sizes(), **dst_t.axis_sizes(), **ext_list[0]}
    if not (0 < src_t.scalar.byte_size(contiguous_run(src_t.element, dst_t.element)) < sec):
        return ()
    hbm_ops = [t for o in run.operands if isinstance(t := layouts.get(o.name), ly.HbmTensor)]
    hbm_in = hbm_ops[0] if hbm_ops else None
    els: list[Mapping] = []
    if (
        isinstance(src_t.element, Pair)
        and isinstance(src_t.element.right, Modulo)
        and isinstance(src_t.element.right.inner, Symbol)
    ):
        cs, mm = src_t.element.right.inner, src_t.element.right.modulo
        c_sz = eff0.get(cs.symbol, cs.size) or cs.size
        if (
            dst_t.element.right == cs
            and mm > 0
            and c_sz % mm == 0
            and src_t.slice_size(eff0) >= sec
        ):
            els.append(
                Pair(
                    left=Stride(inner=cs, stride=mm),
                    right=Pair(left=dst_t.element.left, right=Modulo(inner=cs, modulo=mm)),
                )
            )
    in_b = dst_t.scalar.byte_size(dst_t.element.right.allocated(eff0))
    out_sz = dst_t.element.left.allocated(eff0)
    if 0 < in_b < sec and sec % in_b == 0 and out_sz % (fac := sec // in_b) == 0:
        inner_blk = Pair(
            left=Modulo(inner=dst_t.element.left, modulo=fac), right=dst_t.element.right
        )
        els.append(Pair(left=Stride(inner=dst_t.element.left, stride=fac), right=inner_blk))
    out: list[tuple[TensorRealization, ...]] = []
    c_o, t_a = ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION
    for el in dict.fromkeys(els):
        alt = dst_t.model_copy(update={"element": el})
        if alt.element == dst_t.element or alt.per_chip_size(eff0) != dst_t.per_chip_size(eff0):
            continue
        per: list[TensorRealization] = []
        for ext in ext_list:
            e = {**eff0, **ext}
            p_st = Transfer(src_t, alt, run.named).alternatives(e, machine).items[0]
            tps = (
                (p_st, Transfer(hbm_in, alt, f"{run.named}_re").primary(e, machine))
                if hbm_in
                else (p_st,)
            )
            per.append(TensorRealization(c_o, t_a, alt, 0, tps, True))
        out.append(tuple(per))
    return tuple(out)
