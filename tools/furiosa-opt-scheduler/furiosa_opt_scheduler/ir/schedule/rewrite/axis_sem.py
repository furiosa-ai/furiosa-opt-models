"""Generic per-op algebraic axis semantics and tilable flat-span discovery."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ...mapping import Mapping, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol
from ..algebra import iter_stmts
from ..ir import (
    AxisParam,
    Branch,
    Dm,
    Fold,
    Op,
    Opaque,
    OpId,
    OpName,
    Scaled,
    ScheduleIr,
    Stmt,
    Trf,
    Val,
    ValId,
    ValueType,
    Vrf,
)  # fmt: skip
from .common import collect_defs, collect_uses

__all__ = [
    "AxisRole", "ChunkMode", "TilableSpan", "axis_extent", "candidate_fold_axes",
    "chunk_map", "chunk_vt", "find_tilable_spans", "op_axis_role",
]  # fmt: skip


class AxisRole(StrEnum):
    """Generic per-op algebraic role of a tensor axis."""

    NONE, PARALLEL, SUM_REDUCE, REDUCE = "none", "parallel", "sum_reduce", "reduce"


class ChunkMode(StrEnum):
    """Controls `Stride` scaling vs preservation during `chunk_map`."""

    ELEMENT, SPATIAL, DROP_UNIT = "element", "spatial", "drop_unit"


@dataclass(frozen=True, slots=True)
class TilableSpan:
    """Contiguous statement span eligible for automatic `Fold(axis, factor)` introduction."""

    axis: str
    full_size: int
    op_ids: tuple[OpId, ...]
    reduce_outs: tuple[ValId, ...]
    sliced_inputs: tuple[ValId, ...]


def op_axis_role(op: Op, ir: ScheduleIr, axis: str) -> AxisRole:
    """Infers `AxisRole` of `axis` on `op` purely from `op.op` and tensor axis sets."""
    in_sets = [
        ir.values[a.val].axes() for a in op.args if isinstance(a, Val) and a.val in ir.values
    ]
    out_set: set[str] = {ax for v in op.outs if v in ir.values for ax in ir.values[v].axes()}
    in_all: set[str] = {ax for s in in_sets for ax in s}
    if axis not in in_all and axis not in out_set:
        return AxisRole.NONE
    if op.op == OpName.CONTRACT:
        if axis in out_set:
            return AxisRole.PARALLEL
        shared = sum(1 for s in in_sets if axis in s) >= 2
        return AxisRole.SUM_REDUCE if shared else AxisRole.PARALLEL
    if op.op == OpName.NORMALIZE:
        norm_axes = {p.axis.symbol for p in op.params if isinstance(p, AxisParam)}
        return AxisRole.REDUCE if axis in norm_axes else AxisRole.PARALLEL
    if op.op in (OpName.TRANSFER, OpName.ADD, OpName.SWIGLU, OpName.ROTARY, OpName.ZERO):
        return AxisRole.PARALLEL if (axis in out_set or axis not in in_all) else AxisRole.REDUCE
    return AxisRole.REDUCE


EXTENT_CACHE: dict[int, tuple[ScheduleIr, dict[str, int]]] = {}


def axis_extent(ir: ScheduleIr, axis: str) -> int:
    """Returns the largest known static extent of `axis` across `ir.values`."""
    key = id(ir)
    if (hit := EXTENT_CACHE.get(key)) is not None and hit[0] is ir:
        return hit[1].get(axis, 0)
    ext: dict[str, int] = {}
    for vt in ir.values.values():
        if not isinstance(vt, Opaque):
            for ax, sz in vt.axis_sizes().items():
                if sz > ext.get(ax, 0):
                    ext[ax] = sz
    if len(EXTENT_CACHE) >= 64:
        EXTENT_CACHE.clear()
    EXTENT_CACHE[key] = (ir, ext)
    return ext.get(axis, 0)


def find_tilable_spans(ir: ScheduleIr, axis: str) -> tuple[TilableSpan, ...]:
    """Finds maximal contiguous `Op` spans in flat blocks that can wrap in `Fold(axis)`."""
    full_size = axis_extent(ir, axis)
    if full_size <= 1:
        return ()
    spans: list[TilableSpan] = []

    def scan_block(stmts: tuple[Stmt, ...]) -> None:
        for st in stmts:
            if isinstance(st, Fold) and st.axis != axis:
                scan_block(st.body)
            elif isinstance(st, Branch):
                scan_block(st.then_body)
                scan_block(st.else_body)
        n, i = len(stmts), 0
        while i < n:
            st = stmts[i]
            if not isinstance(st, Op) or op_axis_role(st, ir, axis) in (
                AxisRole.NONE,
                AxisRole.REDUCE,
            ):
                i += 1
                continue
            j = i
            while j < n and isinstance(cur := stmts[j], Op):
                if op_axis_role(cur, ir, axis) in (AxisRole.NONE, AxisRole.REDUCE):
                    break
                j += 1
            seg = tuple(s for s in stmts[i:j] if isinstance(s, Op))
            if seg and not any(op.aliases for op in seg):
                seg_defs = collect_defs(seg)
                after_uses = collect_uses(stmts[j:]) | frozenset(ir.outputs)
                escaped = tuple(v for op in seg for v in op.outs if v in after_uses)
                prod_by = {v: op for op in seg for v in op.outs}
                bad_escape = any(
                    axis in ir.values[v].axes()
                    or op_axis_role(prod_by[v], ir, axis) != AxisRole.SUM_REDUCE
                    for v in escaped
                )
                if not bad_escape and escaped:
                    sliced = tuple(
                        dict.fromkeys(
                            a.val for op in seg for a in op.args
                            if isinstance(a, Val) and a.val not in seg_defs
                            and axis in ir.values[a.val].axes()
                        )
                    )  # fmt: skip
                    spans.append(
                        TilableSpan(axis, full_size, tuple(op.id for op in seg), escaped, sliced)
                    )
            i = max(i + 1, j)

    scan_block(ir.body)
    return tuple(spans)


def candidate_fold_axes(ir: ScheduleIr) -> tuple[str, ...]:
    """Returns static tensor axes in `ir` that have at least one valid `TilableSpan`."""
    folded = {st.axis for st in iter_stmts(ir.body) if isinstance(st, Fold)}
    axes: set[str] = set()
    for vt in ir.values.values():
        if not isinstance(vt, Opaque):
            axes.update(vt.axis_sizes().keys())
    return tuple(sorted(ax for ax in axes if ax not in folded and find_tilable_spans(ir, ax)))


def chunk_map(
    node: Mapping, axis: str, full_size: int, factor: int, mode: ChunkMode = ChunkMode.ELEMENT
) -> Mapping:
    """Rescales `axis` (`full_size -> factor`), preserving element group `Stride`s."""
    if axis not in node.axes():
        return node
    chunks = full_size // factor if factor > 0 and full_size % factor == 0 else 1
    match node:
        case Symbol(symbol=sym) if sym == axis:
            return Symbol(symbol=sym, size=factor)
        case Stride(inner=inner, stride=n):
            nn = n // chunks if mode is ChunkMode.SPATIAL and chunks > 1 and n % chunks == 0 else n
            return Stride(inner=chunk_map(inner, axis, full_size, factor, mode), stride=nn)
        case Modulo(inner=inner, modulo=n):
            div = n // chunks if chunks > 1 and n % chunks == 0 else n
            nn = factor if n == full_size else div
            return Modulo(inner=chunk_map(inner, axis, full_size, factor, mode), modulo=nn)
        case Resize(inner=inner, resize=n):
            nn = factor if n == full_size else n
            return Resize(inner=chunk_map(inner, axis, full_size, factor, mode), resize=nn)
        case Padding(inner=inner, padding=n, padding_kind=pk):
            ri = chunk_map(inner, axis, full_size, factor, mode)
            return Padding(inner=ri, padding=max(n, ri.allocated()), padding_kind=pk)
        case Pair(left=left, right=right):
            rl = chunk_map(left, axis, full_size, factor, mode)
            rr = chunk_map(right, axis, full_size, factor, mode)
            if mode is ChunkMode.DROP_UNIT:
                if axis in rl.axes() and rl.allocated() == 1:
                    return rr
                if axis in rr.axes() and rr.allocated() == 1:
                    return rl
            return Pair(left=rl, right=rr)
        case Shift(axis=ax, offset=off):
            return Shift(axis=chunk_map(ax, axis, full_size, factor, mode), offset=off)
        case _:
            return node


def chunk_vt(
    vt: ValueType, axis: str, full_size: int, factor: int, split_block: int = 0
) -> ValueType:
    """Applies `chunk_map` to `vt`, optionally splitting leading `axis` by `split_block`."""
    el_mode = ChunkMode.DROP_UNIT if split_block < 0 else ChunkMode.ELEMENT

    def cm_sp(m: Mapping) -> Mapping:
        return chunk_map(m, axis, full_size, factor, ChunkMode.SPATIAL)

    def cm_el(m: Mapping) -> Mapping:
        return chunk_map(m, axis, full_size, factor, el_mode)

    def split_el(el: Mapping) -> Mapping:
        if (
            split_block > 0
            and isinstance(el, Pair)
            and isinstance(el.left, Modulo)
            and isinstance(el.left.inner, Symbol)
            and el.left.inner.symbol == axis
            and el.left.modulo > split_block
            and el.left.modulo % split_block == 0
        ):
            hi = Stride(inner=el.left, stride=split_block)
            lo = Modulo(inner=el.left.inner, modulo=split_block)
            return Pair(left=hi, right=Pair(left=lo, right=el.right))
        return el

    match vt:
        case Dm():
            return vt.model_copy(
                update={
                    "cluster": cm_sp(vt.cluster), "slice": cm_sp(vt.slice),
                    "element": split_el(cm_el(vt.element)),
                }
            )  # fmt: skip
        case Trf():
            return vt.model_copy(
                update={
                    "cluster": cm_sp(vt.cluster), "slice": cm_sp(vt.slice),
                    "lane": cm_el(vt.lane), "element": cm_el(vt.element),
                }
            )  # fmt: skip
        case Vrf():
            return vt.model_copy(
                update={
                    "cluster": cm_sp(vt.cluster), "slice": cm_sp(vt.slice),
                    "element": cm_el(vt.element),
                }
            )  # fmt: skip
        case Scaled():
            d = chunk_vt(vt.data, axis, full_size, factor, split_block)
            s = chunk_vt(vt.scale, axis, full_size, factor, split_block)
            if isinstance(d, Scaled | Opaque) or isinstance(s, Scaled | Opaque):
                return vt
            return vt.model_copy(update={"data": d, "scale": s})
        case _:
            return vt
