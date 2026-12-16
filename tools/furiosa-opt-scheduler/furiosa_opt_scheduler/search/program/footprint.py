"""Tensor DM and register-file footprint rescaling under `TileStep` width changes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir import work
from ...ir.schedule import layout as ly

__all__ = [
    "TileStep",
    "invariant_axes",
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
    if layout is not None and step is not None and step.tile != step.base and layout.axes():
        t_ext = {**ext, step.axis: step.tile} if step.axis in layout.axes() else ext
        return layout.rescale(step.axis, step.base, step.tile).slice_size(t_ext)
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
        if not any(
            a.lower() in ax_keys or (a.startswith("Tile") and a[4:].isdigit()) for a in t.axes()
        )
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
            and not any(
                ax.lower() in ax_keys or (ax.startswith("Tile") and ax[4:].isdigit())
                for ax in a.axes
            )
            and frozenset(a.axes) <= inv_axes
        )

    inv_b = max((a.slice_allocated or a.live for a in allocs if is_inv(a)), default=0)
    var_b = max((a.slice_allocated or a.live for a in allocs if not is_inv(a)), default=0)
    if inv_b == 0:
        return math.ceil(peak * scale)
    if var_b == 0:
        return peak
    return inv_b + math.ceil(max(var_b, max(0, peak - inv_b)) * scale)
