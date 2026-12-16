"""Tensor DM and register-file footprint rescaling under `TileStep` width changes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir import mapping as mp
from ...ir import work
from ...ir.schedule import OpKind, Run
from ...ir.schedule import layout as ly
from ...ir.visa import VisaIr

__all__ = [
    "TileStep",
    "can_rescale",
    "hbm_tile_caps",
    "invariant_axes",
    "is_dma_item",
    "known_origins",
    "max_tile_divisor",
    "reg_bytes",
    "scaled_dm",
    "scaled_slice_dm",
    "scaled_vrf",
]


@dataclass(frozen=True, slots=True)
class TileStep:
    """Axis and `(base, tile)` widths for `TensorMapping`-driven footprint rescaling."""

    axis: str
    base: int
    tile: int

    def keeps_weight(self, layout: ly.Tensor | None) -> bool:
        """Returns `True` iff a symbolic `layout` does not depend on this tiled axis."""
        return (
            layout is not None
            and bool(layout.axes())
            and self.axis not in layout.axes()
            and layout.rescale(self.axis, self.base, self.tile) is layout
        )

    def slice_bytes(self, layout: ly.Tensor | None, ext: Mapping[str, int]) -> int:
        """Evaluates rescaled per-slice byte footprint for `layout` at `ext`."""
        if layout is None:
            return 0
        cur = layout.rescale(self.axis, self.base, self.tile) if self.tile != self.base else layout
        return cur.slice_size(ext)


def reg_bytes(layout: ly.Tensor | None, ext: Mapping[str, int], step: TileStep | None) -> int:
    """Evaluates per-slice register-file byte footprint under optional `TileStep` rescaling."""
    if step is not None:
        return step.slice_bytes(layout, ext)
    return layout.slice_size(ext) if layout is not None else 0


def scaled_dm(
    layout: ly.Tensor | None,
    ext: Mapping[str, int],
    scale: float,
    fallback: int,
    step: TileStep | None = None,
) -> int:
    """Computes per-chip DM footprint directly from rescaled `TensorMapping`."""
    if layout is not None and step is not None and step.tile != step.base and layout.axes():
        t_ext = {**ext, step.axis: step.tile} if step.axis in layout.axes() else ext
        return layout.rescale(step.axis, step.base, step.tile).per_chip_size(t_ext)
    base = layout.per_chip_size(ext) if layout is not None else fallback
    return base if scale == 1.0 else (max(1, math.ceil(base * scale)) if base > 0 else 0)


def scaled_slice_dm(
    layout: ly.Tensor | None,
    ext: Mapping[str, int],
    scale: float,
    fallback: int,
    step: TileStep | None = None,
) -> int:
    """Computes per-slice DM footprint directly from rescaled `TensorMapping`."""
    if layout is not None and step is not None and layout.axes():
        t_ext = {**ext, step.axis: step.tile} if step.axis in layout.axes() else ext
        cur = layout.rescale(step.axis, step.base, step.tile) if step.tile != step.base else layout
        return cur.slice_size(t_ext)
    base = layout.slice_size(ext) if layout is not None else fallback
    return base if scale == 1.0 else (max(1, math.ceil(base * scale)) if base > 0 else 0)


def invariant_axes(
    layouts: Mapping[str, ly.Tensor] | None, ax_keys: frozenset[str]
) -> frozenset[str]:
    """Collects axis symbols belonging to tile-invariant tensor layouts."""
    if not layouts:
        return frozenset()
    return frozenset(
        ax
        for t in layouts.values()
        if not any(a.lower() in ax_keys for a in t.axes())
        for ax in t.axes()
    )


def scaled_vrf(
    allocs: Sequence[work.Allocation],
    peak: int,
    scale: float,
    ax_keys: frozenset[str],
    inv_axes: frozenset[str],
) -> int:
    """Scales only tile-dependent VRF allocations while keeping weight-scale VRF `1x`."""
    if peak <= 0 or scale == 1.0:
        return peak

    def is_inv(a: work.Allocation) -> bool:
        return (
            bool(a.axes)
            and not any(ax.lower() in ax_keys for ax in a.axes)
            and frozenset(a.axes) <= inv_axes
        )

    inv_b = max((a.slice_allocated or a.live for a in allocs if is_inv(a)), default=0)
    var_b = max((a.slice_allocated or a.live for a in allocs if not is_inv(a)), default=0)
    if inv_b == 0:
        return math.ceil(peak * scale)
    if var_b == 0:
        return peak
    return inv_b + math.ceil(max(var_b, max(0, peak - inv_b)) * scale)


def can_rescale(
    run: Run, base: int, tile_ax: str, each_axis: str, layouts: Mapping[str, ly.Tensor] | None
) -> bool:
    """Returns `True` iff `run` rescales cleanly when `each_axis` changes width from `base`."""
    if "{tile}" in run.op or any("{tile}" in a for a in run.type_args):
        return True
    if ly.rewrite_tile(run.op, base + 1, base, tile_ax) != run.op or any(
        ly.rewrite_tile(a, base + 1, base, tile_ax) != a for a in run.type_args
    ):
        return True
    t = layouts.get(run.output) if layouts else None
    if not isinstance(t, ly.HbmTensor | ly.DmTensor | ly.TrfTensor | ly.VrfTensor | ly.SpmTensor):
        return False
    sizes = t.axis_sizes()
    if sizes.get(tile_ax) == base or sizes.get(each_axis) == base:
        return True
    tags = frozenset({tile_ax, each_axis})
    if run.op_kind is OpKind.CONTRACT:
        return bool(t.axes() & tags)
    if run.op_kind not in (OpKind.TRANSFER, OpKind.TILE_LOAD, OpKind.TILE_STORE):
        return False
    if t.axes() & tags:
        return True
    op_ts = [layouts[o.name] for o in run.operands if layouts and o.name in layouts]
    if isinstance(t, ly.HbmTensor):
        return any(
            (sz := ot.axis_sizes()).get(tile_ax) == base or sz.get(each_axis) == base
            for ot in op_ts
        )
    return bool(op_ts) and all(not (ot.axes() & tags) for ot in op_ts)


def is_dma_item(item: work.Item) -> bool:
    """Returns `True` iff `item` consumes the DMA engine / FIFO rather than a compute unit."""
    return (
        isinstance(item, work.Hbm | work.Link)
        or (isinstance(item, work.Switch) and item.unit is None)
        or (isinstance(item, work.Sram) and item.slice_bytes is None)
    )


def max_tile_divisor(
    runs: Sequence[Run], tile_ax: str, layouts: Mapping[str, ly.Tensor] | None
) -> int:
    """Returns the largest `Stride`/`Modulo` divisor applied to `tile_ax` across `runs`."""
    if not layouts:
        return 1

    def walk(node: ly.Mapping) -> int:
        match node:
            case mp.Pair(left=l, right=r):
                return max(walk(l), walk(r))
            case mp.Stride(inner=inn, stride=k) if tile_ax in inn.axes():
                return max(k, walk(inn))
            case mp.Modulo(inner=inn, modulo=k) if tile_ax in inn.axes():
                return max(k, walk(inn))
            case mp.UnaryMapping(inner=inn):
                return walk(inn)
            case _:
                return 1

    div = 1
    for run in runs:
        for nm in (run.output, *(o.name for o in run.operands)):
            if (t := layouts.get(nm)) is None or tile_ax not in t.axes():
                continue
            nodes: tuple[ly.Mapping, ...] = (
                (t.cluster, t.slice, t.element) if isinstance(t, ly.DmTensor | ly.VrfTensor)
                else (t.cluster, t.slice, t.lane, t.element) if isinstance(t, ly.TrfTensor)
                else (t.element,) if isinstance(t, ly.HbmTensor) else ()
            )  # fmt: skip
            for m_node in nodes:
                div = max(div, walk(m_node))
    return div


def hbm_tile_caps(runs: Sequence[Run], layouts: Mapping[str, ly.Tensor] | None) -> tuple[int, ...]:
    """Collects static `HbmTile<Cap, ...>` capacities that tile widths must divide evenly."""
    if not layouts:
        return ()
    return tuple(
        sz
        for r in runs
        if r.op_kind in (OpKind.TILE_LOAD, OpKind.TILE_STORE)
        for nm in (r.output, *(o.name for o in r.operands))
        if isinstance(ht := layouts.get(nm), ly.HbmTensor)
        for ax_s in (
            next(
                (a[8:].split(",", 1)[0].strip() for a in r.type_args if a.startswith("HbmTile<")),
                "",
            ),
        )
        if (sz := ht.axis_sizes().get(ax_s, 0)) > 0
    )


def known_origins(visa: VisaIr) -> frozenset[str]:
    """Collects all VISA origin keys carrying DM/register peak, output, or liveness metadata."""
    return frozenset(
        (
            *(v.origin for v in visa.dm_lives),
            *visa.origin_peak_dm,
            *visa.origin_output_dm,
            *visa.origin_peak_ppns,
            *visa.origin_peak_trf,
            *visa.origin_peak_vrf,
        )
    )
