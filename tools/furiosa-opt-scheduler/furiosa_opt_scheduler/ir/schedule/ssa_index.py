"""Shared SSA-to-legacy tensor/op indexing and liveness helpers for `bridge` and `ssa_emit`."""

from __future__ import annotations

from dataclasses import dataclass

from . import ssa
from .layout import Tensor
from .ssa import SsaSchedule, SsaStep, SsaTensor, ValId
from .tree import ScheduleIr

__all__ = ["SourceIndex", "merge_source_tensors", "used_vids"]


@dataclass(frozen=True, slots=True)
class SourceIndex:
    """Deterministic legacy names, unpacked tensors, op templates, and empty values of a source."""

    val_name: dict[ValId, str]
    scale_name: dict[ValId, str]
    tensors: tuple[Tensor, ...]
    axis_bounds: dict[str, int]
    ops: dict[str, ssa.OpStep]
    op_axes: dict[str, tuple[str, ...]]
    empty_vids: frozenset[ValId]

    @classmethod
    def of(cls, source: SsaSchedule) -> SourceIndex:
        """Indexes tensor names, unpacked `ScaledTensor` layouts, op templates, and empty ids."""
        used: set[str] = set()
        val_name: dict[ValId, str] = {}
        scale_name: dict[ValId, str] = {}
        tensors: list[Tensor] = []
        axis_bounds: dict[str, int] = {}

        def claim(base: str, suffix: str) -> str:
            nm = base if base not in used else f"{base}_{suffix}"
            used.add(nm)
            return nm

        for vid, tensor in sorted(source.tensors.items()):
            for sym, sz in tensor.axis_sizes().items():
                axis_bounds[sym] = max(axis_bounds.get(sym, 0), sz)
            nm = claim(tensor.name, str(vid))
            val_name[vid] = nm
            if isinstance(tensor, ssa.ScaledTensor):
                tensors.append(tensor.data.model_copy(update={"name": nm}))
                s_base = tensor.scale.name if tensor.scale.name != nm else f"{nm}_scale"
                s_nm = claim(s_base, f"scale_{vid}")
                scale_name[vid] = s_nm
                tensors.append(tensor.scale.model_copy(update={"name": s_nm}))
            else:
                tensors.append(
                    tensor if tensor.name == nm else tensor.model_copy(update={"name": nm})
                )

        ops: dict[str, ssa.OpStep] = {}
        op_axes: dict[str, tuple[str, ...]] = {}
        produced: set[ValId] = set(source.inputs)

        def scan(steps: tuple[SsaStep, ...], v_ax: dict[str, str]) -> None:
            for st in steps:
                match st:
                    case ssa.OpStep():
                        key = f"op:{st.id}"
                        ops[key] = st
                        op_axes[key] = tuple(
                            a.index.axis
                            if isinstance(a.index, ssa.Start | ssa.End)
                            else v_ax.get(a.index.var, a.index.var)
                            for a in st.args
                            if isinstance(a, ssa.IndexRef)
                        )
                        produced.update(st.outs)
                    case ssa.FoldStep():
                        produced.update(v for c in st.carries for v in (c.param, c.out))
                        scan(st.body, {**v_ax, st.var: st.axis})
                    case ssa.BranchStep():
                        produced.update(m.out for m in st.merges)
                        scan((*st.then_body, *st.else_body), v_ax)

        scan(source.body, {})
        empty_vids = frozenset(v for v in source.tensors if v not in produced)
        return cls(val_name, scale_name, tuple(tensors), axis_bounds, ops, op_axes, empty_vids)


def merge_source_tensors(
    source: SsaSchedule, schedule: ScheduleIr, index: SourceIndex
) -> tuple[dict[str, Tensor], dict[ValId, SsaTensor]]:
    """Projects `schedule.tensors` layout/residency updates onto `source.tensors`."""
    smap = {t.name: t for t in schedule.tensors}
    tensors: dict[ValId, SsaTensor] = {}
    for vid, src_t in sorted(source.tensors.items()):
        nm = index.val_name[vid]
        if isinstance(src_t, ssa.ScaledTensor):
            du = smap.get(nm)
            su = smap.get(index.scale_name[vid])
            d_new = du.model_copy(update={"name": src_t.data.name}) if du else src_t.data
            s_new = su.model_copy(update={"name": src_t.scale.name}) if su else src_t.scale
            tensors[vid] = ssa.ScaledTensor(name=src_t.name, data=d_new, scale=s_new)
        else:
            upd = smap.get(nm)
            tensors[vid] = upd.model_copy(update={"name": src_t.name}) if upd else src_t
    return smap, tensors


def used_vids(steps: tuple[SsaStep, ...]) -> set[ValId]:
    """Collects every `ValId` referenced or produced inside `steps`."""
    used: set[ValId] = set()
    for st in steps:
        match st:
            case ssa.OpStep():
                used.update(a.val for a in st.args if isinstance(a, ssa.TensorRef))
                used.update(st.outs)
            case ssa.FoldStep():
                used.update(v for c in st.carries for v in (c.init, c.param, c.result, c.out))
                used.update(used_vids(st.body))
            case ssa.BranchStep():
                used.update(st.inputs)
                used.update(v for m in st.merges for v in (m.then_val, m.else_val, m.out))
                used.update(used_vids((*st.then_body, *st.else_body)))
    return used
