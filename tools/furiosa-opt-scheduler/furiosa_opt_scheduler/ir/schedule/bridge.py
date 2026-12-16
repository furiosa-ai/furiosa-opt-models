"""Lossless bridge projecting canonical v1 `SsaSchedule` onto legacy `ScheduleIr`."""

from __future__ import annotations

from . import terms as tm
from .layout import HbmTensor, Tensor
from .method import is_dma_method
from .ssa import (
    BranchStep,
    End,
    FoldStep,
    IndexRef,
    Loop,
    LoopIndex,
    OpStep,
    ScaledTensor,
    SsaSchedule,
    SsaStep,
    Start,
    TensorRef,
    ValId,
)
from .tree import UNIT_CARRY, Branch, Each, Run, ScheduleIr, Step

__all__ = ["to_schedule_ir"]


def to_schedule_ir(ssa: SsaSchedule) -> ScheduleIr:
    """Converts a canonical v1 `SsaSchedule` into a valid legacy `ScheduleIr`."""
    used_names: set[str] = set()
    val_name: dict[ValId, str] = {}
    tensors: list[Tensor] = []
    axis_bounds: dict[str, int] = {}

    def claim(base: str, fallback_suffix: str) -> str:
        name = base if base not in used_names else f"{base}_{fallback_suffix}"
        used_names.add(name)
        return name

    for vid, tensor in sorted(ssa.tensors.items()):
        for sym, sz in tensor.axis_sizes().items():
            axis_bounds[sym] = max(axis_bounds.get(sym, 0), sz)
        name = claim(tensor.name, str(vid))
        val_name[vid] = name
        if isinstance(tensor, ScaledTensor):
            tensors.append(tensor.data.model_copy(update={"name": name}))
            scale_base = tensor.scale.name if tensor.scale.name != name else f"{name}_scale"
            scale_name = claim(scale_base, f"scale_{vid}")
            tensors.append(tensor.scale.model_copy(update={"name": scale_name}))
        else:
            tensors.append(
                tensor if tensor.name == name else tensor.model_copy(update={"name": name})
            )

    axis_order: list[str] = []

    def note_axis(axis: str) -> None:
        if axis not in axis_order:
            axis_order.append(axis)

    def note_index(idx: LoopIndex) -> None:
        match idx:
            case Start(axis=ax) | End(axis=ax):
                note_axis(ax)
            case Loop():
                pass

    def collect_axes(steps: tuple[SsaStep, ...]) -> None:
        for step in steps:
            match step:
                case OpStep():
                    for arg in step.args:
                        if isinstance(arg, IndexRef):
                            note_index(arg.index)
                case FoldStep():
                    note_axis(step.axis)
                    note_index(step.start)
                    note_index(step.end)
                    collect_axes(step.body)
                case BranchStep():
                    note_axis(step.axis)
                    collect_axes(step.then_body)
                    collect_axes(step.else_body)

    collect_axes(ssa.body)
    counts = tuple(
        tm.CountDecl(ax, ax.lower(), b if (b := axis_bounds.get(ax)) and b > 0 else None)
        for ax in axis_order
    )
    axis_count = {c.axis: c.name for c in counts}

    def to_position(idx: LoopIndex) -> tm.Position:
        match idx:
            case Start(off=off):
                return tm.At(step=off)
            case Loop(var=var, off=off):
                return tm.Index(var=var, shift=off)
            case End(off=off):
                return tm.At(step=-1 + off)

    def is_hbm_val(vid: ValId) -> bool:
        t = ssa.tensors[vid]
        return isinstance(t, HbmTensor) or (
            isinstance(t, ScaledTensor) and isinstance(t.data, HbmTensor)
        )

    def pack_names(vals: tuple[ValId, ...]) -> str:
        names = tuple(val_name[v] for v in vals)
        return names[0] if len(names) == 1 else f"({', '.join(names)})"

    def convert_step(step: SsaStep) -> Step:
        match step:
            case OpStep():
                positions = tuple(
                    to_position(a.index) for a in step.args if isinstance(a, IndexRef)
                )
                operands = tuple(
                    tm.Operand(name=val_name[a.val]) for a in step.args if isinstance(a, TensorRef)
                )
                out_names = tuple(val_name[v] for v in step.outs)
                primary = out_names[0] if out_names else f"op_{step.id}"
                if is_dma_method(step.method):
                    role = (
                        tm.OpRole.STORE if any(is_hbm_val(v) for v in step.outs) else tm.OpRole.LOAD
                    )
                else:
                    role = tm.OpRole.COMPUTE
                return Run(
                    bind=primary,
                    op=step.op,
                    named=f"op:{step.id}",
                    position=positions,
                    operands=operands,
                    output=primary,
                    outputs=out_names if len(out_names) > 1 else (),
                    role=role,
                    type_args=tuple(v for _, v in step.const_args),
                    exec_method=step.method,
                )
            case FoldStep():
                if step.carries:
                    carry = pack_names(tuple(c.param for c in step.carries))
                    init: str | None = pack_names(tuple(c.init for c in step.carries))
                    result: str | None = pack_names(tuple(c.result for c in step.carries))
                    bind: str | None = pack_names(tuple(c.out for c in step.carries))
                else:
                    carry, init, result, bind = UNIT_CARRY, None, None, None
                delta = (
                    step.end.off - step.start.off
                    if isinstance(step.start, Start) and isinstance(step.end, End)
                    else 0
                )
                return Each(
                    axis=step.axis,
                    tile=step.tile,
                    count=axis_count[step.axis],
                    var=step.var,
                    carry=carry,
                    body=tuple(convert_step(s) for s in step.body),
                    bind=bind,
                    init=init,
                    result=result,
                    trip_offset=delta if delta <= 0 else 0,
                )
            case BranchStep():
                return Branch(
                    axis=step.axis,
                    threshold=step.threshold,
                    reason=tm.CrossoverReason(low_label="then", high_label="else"),
                    then_body=tuple(convert_step(s) for s in step.then_body),
                    else_body=tuple(convert_step(s) for s in step.else_body),
                    guard=tm.CountLe(
                        axis=step.axis,
                        threshold=step.threshold,
                        count=axis_count[step.axis],
                    ),
                )

    return ScheduleIr(
        family=ssa.family,
        chips=ssa.chips,
        counts=counts,
        tensors=tuple(tensors),
        body=tuple(convert_step(s) for s in ssa.body),
    )
