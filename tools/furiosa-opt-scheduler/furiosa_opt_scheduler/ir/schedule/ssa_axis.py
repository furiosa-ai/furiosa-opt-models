"""SSA axis-rescaling helpers for multi-regime `Tile` width projection."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ..mapping import Mapping, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol
from . import ssa
from . import terms as tm
from .layout import DmTensor, DpeTensor, HbmTensor, SpmTensor, Tensor, TrfTensor, VrfTensor
from .ssa import SsaTensor
from .ssa_index import SourceIndex
from .tile import resolve_tile_axis
from .tree import Each, ScheduleIr, Step

__all__ = [
    "convert_pos",
    "nearest_tile_override",
    "normalize_rescaled_tensor",
    "rename_axis_tensor",
    "rewrite_axis_text",
    "rewrite_rescaled_cargs",
    "sched_tensor",
    "tile_override",
]


def convert_pos(
    pos: tm.Position,
    idx: int,
    op_axes: tuple[str, ...],
    axes: tuple[str, ...],
    schedule: ScheduleIr,
) -> ssa.LoopIndex:
    """Projects one legacy `Position` coordinate into canonical v1 `LoopIndex`."""
    if isinstance(pos, tm.Index):
        return ssa.Loop(var=pos.var, off=pos.shift)
    axis = (
        op_axes[idx] if idx < len(op_axes)
        else axes[-1] if axes
        else schedule.counts[-1].axis if schedule.counts else "Axis"
    )  # fmt: skip
    return (ssa.Start if pos.step >= 0 else ssa.End)(axis=axis, off=pos.step)


def sched_tensor(
    name: str, key: str, sched_tensors: PyMapping[str, Tensor], index: SourceIndex
) -> SsaTensor | None:
    """Builds an `SsaTensor` from `sched_tensors[key]`, pairing any matching `_scales` layout."""
    if (st := sched_tensors.get(key)) is None:
        return None
    head, sep, suf = key.rpartition("_r")
    sc_keys = (
        (f"{head}_scales_r{suf}", f"{head}_scale_r{suf}")
        if sep and suf.isdigit()
        else (f"{key}_scales", f"{key}_scale")
    )
    sc = next(
        (
            sched_tensors[k]
            for k in (*sc_keys, f"{name}_scales", f"{name}_scale")
            if k in sched_tensors
        ),
        None,
    )
    if sc is None:
        for vid, vnm in index.val_name.items():
            if vnm == name and (snm := index.scale_name.get(vid)) is not None:
                sc = sched_tensors.get(snm)
                break
    return (
        ssa.ScaledTensor(name=name, data=st, scale=sc)
        if sc
        else st.model_copy(update={"name": name})
    )


def normalize_rescaled_tensor(
    tensor: SsaTensor, active_tile: tuple[str, str, int] | None, index: SourceIndex
) -> SsaTensor:
    """Applies active or tensor-local rescaled axis renames (`RowTile -> RowTile_<N>`)."""
    if active_tile is not None:
        return rename_axis_tensor(tensor, *active_tile)
    out = tensor
    for ax, base in index.tile_axes.values():
        if (sz := out.axis_sizes().get(ax)) is not None and sz != base:
            out = rename_axis_tensor(out, ax, f"{ax}_{sz}", sz)
    return out


def rewrite_rescaled_cargs(
    cargs: tuple[tuple[str, str], ...],
    ref_tensors: tuple[SsaTensor, ...],
    index: SourceIndex,
) -> tuple[tuple[str, str], ...]:
    """Rewrites `const_args` axis identifiers to match any rescaled axis on `ref_tensors`."""
    if not cargs:
        return cargs
    for ax, base in index.tile_axes.values():
        pref = f"{ax}_"
        for t in ref_tensors:
            for sym, sz in t.axis_sizes().items():
                if sym == ax and sz != base:
                    return tuple((k, rewrite_axis_text(v, ax, f"{ax}_{sz}")) for k, v in cargs)
                if sym.startswith(pref) and sym == f"{pref}{sz}":
                    return tuple((k, rewrite_axis_text(v, ax, sym)) for k, v in cargs)
    return cargs


def tile_override(
    each: Each, index: SourceIndex, sched_tensors: PyMapping[str, Tensor]
) -> tuple[str, str, int] | None:
    """Returns `(axis, renamed_sym, tile)` iff `each.tile` differs from `source`'s base width."""
    if each.tile is None or each.tile <= 0:
        return None
    if (hit := index.tile_axes.get(each.axis)) is not None:
        ax, base = hit
    else:
        ax = resolve_tile_axis(each, sched_tensors)
        base = index.axis_bounds.get(ax, 0)
    return (ax, f"{ax}_{each.tile}", each.tile) if base > 0 and each.tile != base else None


def nearest_tile_override(
    steps: tuple[Step, ...], idx: int, index: SourceIndex, sched_tensors: PyMapping[str, Tensor]
) -> tuple[str, str, int] | None:
    """Resolves tile override from the nearest sibling tiled `Each` (prologue/epilogue scope)."""
    near = next((s for s in steps[idx + 1 :] if isinstance(s, Each) and s.tile), None) or next(
        (s for s in reversed(steps[:idx]) if isinstance(s, Each) and s.tile), None
    )
    return tile_override(near, index, sched_tensors) if near is not None else None


def rewrite_axis_text(text: str, old: str, new: str) -> str:
    """Replaces whole-identifier occurrences of `old` with `new` inside a Rust type expression."""
    if not old or old == new or old not in text:
        return text
    parts, pos, n = list[str](), 0, len(old)
    while (hit := text.find(old, pos)) >= 0:
        end = hit + n
        ok_l = hit == 0 or not (text[hit - 1].isalnum() or text[hit - 1] == "_")
        ok_r = end == len(text) or not (text[end].isalnum() or text[end] == "_")
        parts.append(text[pos:hit] + new if ok_l and ok_r else text[pos:end])
        pos = end
    return "".join((*parts, text[pos:]))


def rename_axis_tensor(tensor: SsaTensor, axis: str, new_sym: str, new_size: int) -> SsaTensor:
    """Rescales `axis` to `new_size` and renames `Symbol(axis)` to `new_sym` across `tensor`."""
    if axis not in tensor.axes():
        return tensor

    def map_node(node: Mapping) -> Mapping:
        match node:
            case Symbol(symbol=sym):
                return Symbol(symbol=new_sym, size=new_size) if sym == axis else node
            case Stride(inner=inn, stride=k):
                r = map_node(inn)
                return node if r is inn else Stride(inner=r, stride=k)
            case Modulo(inner=inn, modulo=k):
                r = map_node(inn)
                return node if r is inn else Modulo(inner=r, modulo=k)
            case Resize(inner=inn, resize=k):
                r = map_node(inn)
                return node if r is inn else Resize(inner=r, resize=k)
            case Padding(inner=inn, padding=k, padding_kind=pk):
                r = map_node(inn)
                if r is inn:
                    return node
                return Padding(inner=r, padding=max(k, r.allocated()), padding_kind=pk)
            case Pair(left=left, right=right):
                rl, rr = map_node(left), map_node(right)
                return node if rl is left and rr is right else Pair(left=rl, right=rr)
            case Shift(axis=ax, offset=off):
                r = map_node(ax)
                return node if r is ax else Shift(axis=r, offset=off)
            case _:
                return node

    def one(t: Tensor) -> Tensor:
        match t:
            case HbmTensor():
                return t
            case DmTensor() | VrfTensor():
                return t.model_copy(
                    update={
                        "cluster": map_node(t.cluster),
                        "slice": map_node(t.slice),
                        "element": map_node(t.element),
                    }
                )
            case TrfTensor():
                return t.model_copy(
                    update={
                        "cluster": map_node(t.cluster),
                        "slice": map_node(t.slice),
                        "lane": map_node(t.lane),
                        "element": map_node(t.element),
                    }
                )
            case SpmTensor():
                return t.model_copy(
                    update={
                        "cluster": map_node(t.cluster),
                        "pe": map_node(t.pe),
                        "element": map_node(t.element),
                    }
                )
            case DpeTensor():
                return t.model_copy(
                    update={
                        "cluster": map_node(t.cluster),
                        "slice": map_node(t.slice),
                        "time": map_node(t.time),
                        "lane": map_node(t.lane),
                        "packet": map_node(t.packet),
                    }
                )

    if isinstance(tensor, ssa.ScaledTensor):
        return ssa.ScaledTensor(name=tensor.name, data=one(tensor.data), scale=one(tensor.scale))
    return one(tensor)
