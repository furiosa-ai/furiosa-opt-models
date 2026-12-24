"""Layout-aware `Transfer` HBM burst adjustment and synthetic `InsertTransfer` work derivation."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import replace

from ..ir import work
from ..ir.mapping import Broadcast, Pair, contiguous_run
from ..ir.schedule import ir as sc
from ..ir.schedule import method as mt
from ..ir.visa.ir import VisaIr
from ..ir.work import HbmDirection
from ..machine import Machine
from .transfer_synth import (
    switch_work_tuple,
    synth_op_items,
    synth_transfer_items,
)

__all__ = ["resolve_op_items", "synth_transfer_items"]


def resolve_op_items(
    st: sc.Op,
    visa: VisaIr,
    schedule: sc.ScheduleIr,
    extents: PyMapping[str, int],
    machine: Machine,
) -> tuple[work.Item, ...]:
    """Returns layout-adjusted `work.Item`s for `st`, deriving synthetic `Transfer` work if new."""
    pe_sl, pes = machine.chip.cluster.pe.slices, machine.chip.cluster.pes
    ow = visa.work_for(st.id, st.origin)

    def adjust_hbm(
        leaf: work.Hbm, args: tuple[sc.ValueType, ...], outs: tuple[sc.ValueType, ...]
    ) -> work.Hbm:
        if leaf.direction is HbmDirection.READ:
            hbm = next((v for v in args if isinstance(v, sc.Hbm)), None)
            dm = next((v for v in outs if isinstance(v, sc.Dm)), None)
        elif leaf.direction is HbmDirection.WRITE:
            dm = next((v for v in args if isinstance(v, sc.Dm)), None)
            hbm = next((v for v in outs if isinstance(v, sc.Hbm)), None)
        else:
            return leaf
        if dm is None or hbm is None or not (dm.element.axes() & hbm.element.axes()):
            return leaf
        burst = max(1, dm.scalar.byte_size(contiguous_run(dm.element, hbm.element)))
        eff = {**dm.axis_sizes(), **extents}
        act_cl = max(1, dm.cluster.allocated(eff))
        act_sl = act_cl * max(1, dm.slice.allocated(eff))
        act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
        if burst > leaf.burst:
            reps = (
                (act_cl if isinstance(dm.cluster, Broadcast) else 1)
                if leaf.direction is HbmDirection.READ
                else 1
            )
            return replace(
                leaf, burst=burst, replicas=reps,
                active_clusters=act_cl, active_pes=act_pe, active_slices=act_sl,
            )  # fmt: skip
        sharded = (
            leaf.replicas > 1
            and not isinstance(dm.cluster, Broadcast)
            and dm.cluster.axes() <= hbm.axes()
            and dm.slice.axes() <= (hbm.axes() | dm.element.axes())
        )
        if sharded:
            return replace(
                leaf, replicas=1, active_clusters=act_cl, active_pes=act_pe, active_slices=act_sl
            )
        return leaf

    def adjust_item(
        leaf: work.Item, args: tuple[sc.ValueType, ...], outs: tuple[sc.ValueType, ...]
    ) -> work.Item:
        if isinstance(leaf, work.Hbm):
            return adjust_hbm(leaf, args, outs)
        if (
            isinstance(leaf, work.Sram)
            and leaf.slice_bytes is None
            and isinstance(st.method, mt.TdmaMethod)
            and args
            and outs
        ):
            s_dm = args[0].data if isinstance(args[0], sc.Scaled) else args[0]
            d_dm = outs[0].data if isinstance(outs[0], sc.Scaled) else outs[0]
            if isinstance(s_dm, sc.Dm) and isinstance(d_dm, sc.Dm) and s_dm.cluster == d_dm.cluster:
                sl = s_dm.slice
                b = (
                    sl.size if isinstance(sl, Broadcast)
                    else sl.left.size if isinstance(sl, Pair) and isinstance(sl.left, Broadcast)
                    else 1
                )  # fmt: skip
                if b >= pes and b % pes == 0:
                    eff = {**s_dm.axis_sizes(), **d_dm.axis_sizes(), **extents}
                    act_sl = max(1, d_dm.cluster.allocated(eff)) * max(1, d_dm.slice.allocated(eff))
                    act_pe = max(1, (act_sl + pe_sl - 1) // pe_sl)
                    return replace(
                        leaf, cross_pe=False, cross_cluster=False,
                        active_pes=act_pe, active_slices=act_sl,
                    )  # fmt: skip
        return leaf

    if ow is not None:
        if not st.is_transfer:
            return ow.items
        if isinstance(st.method, mt.SwitchMethod) and st.outs:
            in_l = {a.val: schedule.values[a.val] for a in st.args if isinstance(a, sc.Val)}
            ref_ext = {**extents, **(ow.axes if ow.axes else {})}
            expected = synth_op_items(
                st, in_l, schedule.values[st.outs[0]], st.method, (ref_ext, machine)
            )
            exp_sw = switch_work_tuple(expected)
            if exp_sw and switch_work_tuple(ow.items) != exp_sw:
                return expected
        routed_sw = isinstance(st.method, mt.SwitchMethod) and not any(
            isinstance(it, work.Switch) for it in ow.items
        )
        if not routed_sw:
            arg_vals = tuple(schedule.values[a.val] for a in st.args if isinstance(a, sc.Val))
            out_vals = tuple(schedule.values[v] for v in st.outs)
            return tuple(adjust_item(it, arg_vals, out_vals) for it in ow.items)

    if not visa.ops or not st.outs:
        return ()
    in_l = {a.val: schedule.values[a.val] for a in st.args if isinstance(a, sc.Val)}
    return synth_op_items(st, in_l, schedule.values[st.outs[0]], st.method, (extents, machine))
