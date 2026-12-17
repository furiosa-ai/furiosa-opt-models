"""Axis 2 (`Tensor`) monadic space: unified `LayoutChoice`, `tensor_choices`, and transfers."""

from __future__ import annotations

from types import MappingProxyType

from ...cost.events import Shape
from ...ir.schedule.ir import (
    Dm,
    Hbm,
    Op,
    Opaque,
    Scaled,
    ScheduleIr,
    Spm,
    Trf,
    Val,
    ValId,
    ValueType,
    Vrf,
)
from ...ir.schedule.method import DirectMethod, SwitchMethod, TdmaMethod
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ...space import Space
from .layout_bcast import broadcast_fusion_choices
from .layout_coal import (
    LayoutChoice,
    coalesce_choices,
    hbm_layout_choices,
    layout_key,
    relayout_choices,
)
from .layout_sharding import contraction_choices, slice_factor_choices
from .proof import Proof, dedup_space, filter_space, of_space
from .transfer import TransferKind, TransferPlan, dominates_plan, transfer_alternatives

__all__ = [
    "LayoutChoice",
    "TransferKind",
    "TransferPlan",
    "dominates_plan",
    "layout_key",
    "tensor_choices",
    "transfer_alternatives",
]


def tensor_choices(
    op: Op, schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine
) -> Space[LayoutChoice, Proof]:
    """Enumerates all 7 `LayoutChoice` families via strict `Space` monad."""
    base_in: dict[ValId, ValueType] = {
        a.val: schedule.values[a.val] for a in op.args if isinstance(a, Val)
    }
    out_t: ValueType = schedule.values[op.outs[0]] if op.outs else Opaque(rust_type="()")
    base = LayoutChoice(MappingProxyType(base_in), out_t, None, False)

    def same_kind(a: ValueType, b: ValueType) -> bool:
        if isinstance(a, Dm) and isinstance(b, Dm):
            return a.scalar == b.scalar
        if isinstance(a, Trf) and isinstance(b, Trf):
            return a.scalar == b.scalar
        if isinstance(a, Vrf) and isinstance(b, Vrf):
            return a.scalar == b.scalar
        if isinstance(a, Spm) and isinstance(b, Spm):
            return a.scalar == b.scalar
        if isinstance(a, Scaled) and isinstance(b, Scaled):
            return same_kind(a.data, b.data) and same_kind(a.scale, b.scale)
        return False

    def identity_choices() -> tuple[LayoutChoice, ...]:
        if (
            not op.is_transfer
            or not isinstance(op.method, TdmaMethod | DirectMethod | SwitchMethod)
            or len(op.args) != 1
            or not isinstance(op.args[0], Val)
            or len(op.outs) != 1
            or op.aliases
            or isinstance(out_t, Hbm | Opaque)
        ):
            return ()
        arg_v = op.args[0].val
        arg_t = schedule.values[arg_v]
        if arg_t == out_t:
            return (LayoutChoice(MappingProxyType({arg_v: out_t}), out_t, (), True),)
        if not same_kind(arg_t, out_t):
            return ()
        has_prod = any(arg_v in cur.outs for cur in collect_ops(schedule.body))
        if not has_prod:
            return ()
        return (LayoutChoice(MappingProxyType({arg_v: out_t}), out_t, (), True),)

    families: tuple[tuple[LayoutChoice, ...], ...] = (
        (base,),
        coalesce_choices(op, schedule, shape, machine),
        slice_factor_choices(op, schedule, visa, shape, machine),
        hbm_layout_choices(op, schedule, shape, machine),
        contraction_choices(op, schedule, visa, shape, machine),
        relayout_choices(op, schedule, visa, shape, machine),
        broadcast_fusion_choices(op, schedule, visa, shape, machine),
        identity_choices(),
    )
    raw = of_space(families).bind(of_space)

    eff = {**out_t.axis_sizes(), **dict(shape.axes)}
    chip = machine.chip

    def fits_mem(choice: LayoutChoice) -> bool:
        if choice.elided or isinstance(choice.out_layout, Opaque):
            return True
        return not (
            isinstance(choice.out_layout, Dm) and choice.out_layout.per_chip_size(eff) > chip.dm
        )

    valid = filter_space(raw, fits_mem, lambda _c: f"{op.tag}:dm_overflow")
    return dedup_space(valid, layout_key)
