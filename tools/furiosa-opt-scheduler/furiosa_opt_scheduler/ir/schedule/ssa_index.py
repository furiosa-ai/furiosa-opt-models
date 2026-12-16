"""Shared SSA-to-legacy tensor/op indexing and liveness helpers for `bridge` and `ssa_emit`."""

from __future__ import annotations

from dataclasses import dataclass

from . import ssa
from .layout import Tensor
from .ssa import SsaSchedule, SsaStep, SsaTensor, ValId
from .tree import ScheduleIr

__all__ = ["SourceIndex", "branch_merges", "merge_source_tensors", "moved_inits", "used_vids"]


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
    tile_axes: dict[str, tuple[str, int]]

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
        tile_axes: dict[str, tuple[str, int]] = {}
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
                        if st.tile is not None and st.axis not in tile_axes:
                            dep_sz: dict[str, int] = {}
                            for vid in used_vids(st.body):
                                for sym, sz in source.tensors[vid].axis_sizes().items():
                                    dep_sz[sym] = max(dep_sz.get(sym, 0), sz)
                            cands = sorted(sym for sym, sz in dep_sz.items() if sz == st.tile)
                            if cands:
                                low = st.axis.lower()
                                sym = next((c for c in cands if low in c.lower()), cands[0])
                                tile_axes[st.axis] = (sym, st.tile)
                        scan(st.body, {**v_ax, st.var: st.axis})
                    case ssa.BranchStep():
                        produced.update(m.out for m in st.merges)
                        scan((*st.then_body, *st.else_body), v_ax)

        scan(source.body, {})
        empty_vids = frozenset(v for v in source.tensors if v not in produced)
        return cls(
            val_name, scale_name, tuple(tensors), axis_bounds, ops, op_axes, empty_vids, tile_axes
        )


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


def moved_inits(steps: tuple[SsaStep, ...]) -> dict[ValId, ValId]:
    """Maps outer `ValId` moved into `FoldStep`/`BranchStep` carries to its final output `ValId`."""
    out: dict[ValId, ValId] = {}
    for st in steps:
        match st:
            case ssa.FoldStep():
                for c in st.carries:
                    root = next((k for k, v in out.items() if v == c.init), c.init)
                    out[root] = c.out
            case ssa.BranchStep():
                for inp, mg in zip(st.inputs, st.merges, strict=False):
                    root = next((k for k, v in out.items() if v == inp), inp)
                    out[root] = mg.out
            case ssa.OpStep():
                pass
    return out


def branch_merges(
    env: dict[str, ValId],
    arm_envs: tuple[dict[str, ValId], dict[str, ValId]],
    arm_steps: tuple[tuple[SsaStep, ...], tuple[SsaStep, ...]],
    needed: frozenset[str],
    empty_vids: frozenset[ValId],
) -> tuple[tuple[ValId, ...], tuple[tuple[str, ValId, ValId], ...]]:
    """Computes `(inputs, [(name, then_val, else_val), ...])` for a `BranchStep`."""
    t_env, e_env = arm_envs
    t_mv, e_mv = moved_inits(arm_steps[0]), moved_inits(arm_steps[1])
    env_vals, inps = frozenset(env.values()), list[ValId]()
    pairs, seen = list[tuple[str, ValId, ValId]](), set[tuple[ValId, ValId]]()
    for iv in dict.fromkeys((*t_mv, *e_mv)):
        if iv not in env_vals or iv in empty_vids:
            continue
        tv, ev = t_mv.get(iv, iv), e_mv.get(iv, iv)
        nm = next((k for k, v in t_env.items() if v == tv and k in needed), f"br_{iv}")
        inps.append(iv)
        pairs.append((nm, tv, ev))
        seen.add((tv, ev))
    for nm in sorted(needed):
        if (
            nm in t_env
            and nm in e_env
            and (t_env[nm] != env.get(nm) or e_env[nm] != env.get(nm))
            and (tv := t_env[nm]) != (ev := e_env[nm])
            and (tv, ev) not in seen
        ):
            pairs.append((nm, tv, ev))
            seen.add((tv, ev))
    return tuple(inps), tuple(pairs)
