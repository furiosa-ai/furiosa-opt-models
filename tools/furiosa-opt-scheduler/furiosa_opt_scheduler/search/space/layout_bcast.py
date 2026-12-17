"""Broadcast-fusion `LayoutChoice` law folding trailing slice padding into upstream `Switch`."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from ...cost.events import Shape
from ...ir import work
from ...ir.mapping import Broadcast, Mapping, Padding, Pair
from ...ir.schedule.ir import Dm, Op, OpId, Scaled, ScheduleIr, Val, ValId, ValueType
from ...ir.schedule.method import (
    Broadcast01,
    Broadcast1,
    DirectMethod,
    InterTranspose,
    SwitchConfig,
    SwitchMethod,
    TdmaMethod,
    TransposedBroadcast1,
)
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from . import switch
from .layout_coal import LayoutChoice

__all__ = ["broadcast_fusion_choices", "outer_broadcast", "strip_trailing_pad"]


def strip_trailing_pad(node: Mapping) -> tuple[Mapping, int] | None:
    """Strips trailing `Padding(Broadcast(1), K)` (`K >= 2`) from the right spine of `Pair`."""
    if not isinstance(node, Pair):
        return None
    right = node.right
    if (
        isinstance(right, Padding)
        and isinstance(right.inner, Broadcast)
        and right.inner.size == 1
        and right.padding >= 2
    ):
        return node.left, right.padding
    sub = strip_trailing_pad(right)
    if sub is None:
        return None
    return Pair(left=node.left, right=sub[0]), sub[1]


def outer_broadcast(node: Mapping) -> int:
    """Returns leading `Broadcast` factor of `node`, or `1` when unbroadcast."""
    if isinstance(node, Broadcast):
        return node.size
    if isinstance(node, Pair) and isinstance(node.left, Broadcast):
        return node.left.size
    return 1


def broadcast_fusion_choices(
    op: Op, schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine
) -> tuple[LayoutChoice, ...]:
    """Proposes broadcast-fused `Switch` -> slice-local `Direct` -> `Tdma` `LayoutChoice`s."""
    if (
        not op.is_transfer
        or op.aliases
        or len(op.args) != 1
        or not isinstance(op.args[0], Val)
        or len(op.outs) != 1
        or not isinstance(op.method, SwitchMethod | DirectMethod | TdmaMethod)
    ):
        return ()

    def dm_coords(vt: ValueType) -> tuple[Mapping, Mapping] | None:
        if isinstance(vt, Dm):
            return vt.cluster, vt.slice
        if (
            isinstance(vt, Scaled)
            and isinstance(vt.data, Dm)
            and isinstance(vt.scale, Dm)
            and vt.data.cluster == vt.scale.cluster
            and vt.data.slice == vt.scale.slice
        ):
            return vt.data.cluster, vt.data.slice
        return None

    def with_slice(vt: ValueType, new_sl: Mapping) -> ValueType | None:
        if isinstance(vt, Dm):
            return vt.model_copy(update={"slice": new_sl})
        if isinstance(vt, Scaled) and isinstance(vt.data, Dm) and isinstance(vt.scale, Dm):
            return Scaled(
                data=vt.data.model_copy(update={"slice": new_sl}),
                scale=vt.scale.model_copy(update={"slice": new_sl}),
            )
        return None

    def switch_items(
        sw_op: Op, dms: tuple[Dm, Dm], cfg: SwitchConfig, ring: int, eff: dict[str, int]
    ) -> tuple[work.Item, ...]:
        src_dm, dst_dm = dms
        s0 = (
            cfg.slice1
            if isinstance(cfg, TransposedBroadcast1)
            else cfg.slice0
            if isinstance(cfg, Broadcast1 | Broadcast01 | InterTranspose)
            else None
        )
        r_sz = max(1, s0) if s0 is not None else ring
        sl_src = dst_dm if isinstance(cfg, TransposedBroadcast1) else src_dm
        sl_b = max(1, sl_src.slice_size(eff))
        ow = visa.ops.get(sw_op.id)
        if ow is not None and any(isinstance(it, work.Switch) for it in ow.items):
            return tuple(
                replace(it, config=cfg.kind, ring_size=r_sz, slice0=s0, slice_bytes=sl_b)
                if isinstance(it, work.Switch)
                else it
                for it in ow.items
            )
        tu = sw_op.method.tu if isinstance(sw_op.method, SwitchMethod) else None
        tot_b = max(1, dst_dm.per_chip_size(eff))
        return (work.Switch(sw_op.tag, tot_b, r_sz, cfg.kind, s0, sl_b, tu),)

    def partial_tdma_items(
        td_op: Op, dst_vt: ValueType, new_sl: Mapping, eff: dict[str, int]
    ) -> tuple[work.Item, ...] | None:
        ow = visa.ops.get(td_op.id)
        if ow is None:
            return None
        pes = machine.chip.cluster.pes
        pe_sl = machine.chip.cluster.pe.slices
        b_new = outer_broadcast(new_sl)
        if b_new < pes or b_new % pes != 0:
            return ow.items
        coords = dm_coords(dst_vt)
        if coords is None:
            return ow.items
        act_cl = max(1, coords[0].allocated(eff))
        act_sl = act_cl * max(1, coords[1].allocated(eff))
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        return tuple(
            replace(
                it, cross_pe=False, cross_cluster=False, active_pes=act_pe, active_slices=act_sl
            )
            if isinstance(it, work.Sram) and it.slice_bytes is None
            else it
            for it in ow.items
        )

    ops = collect_ops(schedule.body)
    uses_of: dict[ValId, list[Op]] = {}
    for cur in ops:
        for arg in cur.args:
            if isinstance(arg, Val):
                uses_of.setdefault(arg.val, []).append(cur)

    def trace_chain(
        vid: ValId, target: tuple[Mapping, Mapping, int], seen: set[ValId],
        found_sets: tuple[set[OpId], set[OpId]],
    ) -> bool:  # fmt: skip
        if vid in seen:
            return False
        seen.add(vid)
        dst_cl, dst_sl, k_fac = target
        mid_s, tdma_s = found_sets
        hit = False
        for cons in uses_of.get(vid, ()):
            if not cons.is_transfer or cons.aliases or len(cons.args) != 1 or len(cons.outs) != 1:
                continue
            c_out = schedule.values[cons.outs[0]]
            c_coords = dm_coords(c_out)
            if c_coords is None or c_coords[0] != dst_cl:
                continue
            if isinstance(cons.method, DirectMethod) and c_coords[1] == dst_sl:
                if trace_chain(cons.outs[0], target, seen, found_sets):
                    mid_s.add(cons.id)
                    hit = True
            elif isinstance(cons.method, TdmaMethod):
                b_out = outer_broadcast(c_coords[1])
                if b_out >= k_fac and b_out % k_fac == 0:
                    tdma_s.add(cons.id)
                    hit = True
        return hit

    cl_sl = machine.chip.cluster.pes * machine.chip.cluster.pe.slices
    ext = dict(shape.axes)
    found: list[LayoutChoice] = []

    for sw_op in ops:
        if (
            not sw_op.is_transfer
            or sw_op.aliases
            or not isinstance(sw_op.method, SwitchMethod)
            or len(sw_op.args) != 1
            or not isinstance(sw_op.args[0], Val)
            or len(sw_op.outs) != 1
        ):
            continue
        src_vt = schedule.values[sw_op.args[0].val]
        dst_vt = schedule.values[sw_op.outs[0]]
        if not isinstance(src_vt, Dm) or not isinstance(dst_vt, Dm):
            continue
        if src_vt.chip != dst_vt.chip or src_vt.cluster != dst_vt.cluster:
            continue
        stripped = strip_trailing_pad(dst_vt.slice)
        if stripped is None:
            continue
        rem, k = stripped
        new_sl = Pair(left=Broadcast(size=k), right=rem)
        eff = {**src_vt.axis_sizes(), **dst_vt.axis_sizes(), **ext}
        if new_sl.allocated(eff) > cl_sl:
            continue
        cfgs = switch.configs(
            switch.SliceDelta(src_vt.slice, src_vt.element, new_sl, dst_vt.element), eff, machine
        )
        if not cfgs:
            continue

        mid_ops: set[OpId] = set()
        tdma_ops: set[OpId] = set()
        if not trace_chain(
            sw_op.outs[0], (dst_vt.cluster, dst_vt.slice, k), set(), (mid_ops, tdma_ops)
        ):
            continue

        arg_vid = op.args[0].val
        arg_vt, out_vt = schedule.values[arg_vid], schedule.values[op.outs[0]]
        if op.id == sw_op.id:
            out_new = with_slice(dst_vt, new_sl)
            if isinstance(out_new, Dm):
                cfg, ring = cfgs[0]
                items = switch_items(sw_op, (src_vt, out_new), cfg, ring, eff)
                found.append(LayoutChoice(MappingProxyType({arg_vid: src_vt}), out_new, items))
        elif op.id in mid_ops:
            in_new, out_new = with_slice(arg_vt, new_sl), with_slice(out_vt, new_sl)
            if in_new is not None and out_new is not None:
                ow = visa.ops.get(op.id)
                items_m = ow.items if ow is not None else None
                found.append(LayoutChoice(MappingProxyType({arg_vid: in_new}), out_new, items_m))
        elif op.id in tdma_ops:
            in_new = with_slice(arg_vt, new_sl)
            if in_new is not None and in_new != out_vt:
                items_t = partial_tdma_items(op, out_vt, new_sl, eff)
                found.append(LayoutChoice(MappingProxyType({arg_vid: in_new}), out_vt, items_t))

    return tuple(found)
