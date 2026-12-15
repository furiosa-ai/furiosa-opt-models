"""Tiled loop extent resolution, bidirectional power-of-two tile domains, and scaling."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...cost import Shape
from ...ir.schedule import Branch, Each, Index, Run, ScheduleIr, Step
from ...ir.schedule import layout as ly
from .model import Envelope

__all__ = [
    "TileStep",
    "max_extent",
    "outer_trips",
    "period_shape",
    "prune_branches",
    "reg_bytes",
    "resolve_extent",
    "scaled_dm",
    "tile_candidates",
    "tile_scale",
    "trips_for",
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


def resolve_extent(
    each: Each,
    ext: Mapping[str, int],
    tiled_count: int,
    bounds: Mapping[str, int] | None = None,
) -> int:
    """Resolves runtime extent for `each` from shape extents, bounds, or single-axis fallback."""
    if each.count in ext or each.axis in ext:
        return ext.get(each.count, ext.get(each.axis, 1))
    if bounds and (each.count in bounds or each.axis in bounds):
        return bounds.get(each.count, bounds.get(each.axis, 1))
    if each.tile is not None and tiled_count > 0 and len(ext) == 1:
        return next(iter(ext.values()))
    return each.tile if each.tile and each.tile > 0 else 1


def max_extent(
    each: Each,
    envelope: Envelope,
    tiled_count: int,
    bounds: Mapping[str, int] | None = None,
) -> int:
    """Returns the largest runtime extent for `each` across `envelope` or declared counts."""
    if envelope.axes:
        hi = {entry.axis: max(1, entry.span.stop - 1) for entry in envelope.axes}
        if (
            each.count in hi
            or each.axis in hi
            or (each.tile is not None and tiled_count > 0 and len(hi) == 1)
        ):
            return max(1, resolve_extent(each, hi, tiled_count, bounds))
    if bounds and (each.count in bounds or each.axis in bounds):
        return max(1, bounds.get(each.count, bounds.get(each.axis, 1)))
    return each.tile if each.tile and each.tile > 0 else 1


def tile_candidates(
    each: Each,
    envelope: Envelope,
    tiled_count: int,
    min_tile: int = 8,
    layouts: Mapping[str, ly.Tensor] | None = None,
) -> tuple[int, ...]:
    """Derives downward and upward power-of-two tiles when all body ops rescale cleanly."""
    if each.tile is None or each.tile <= 0:
        return (1,)
    base = each.tile

    def runs_in(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r
            for s in steps
            for r in (
                (s,) if isinstance(s, Run)
                else runs_in(s.body) if isinstance(s, Each)
                else (*runs_in(s.then_body), *runs_in(s.else_body))
            )
        ]  # fmt: skip

    def can_rescale(run: Run) -> bool:
        if "{tile}" in run.op or any("{tile}" in a for a in run.type_args):
            return True
        if ly.rewrite_tile(run.op, base + 1, base) != run.op or any(
            ly.rewrite_tile(a, base + 1, base) != a for a in run.type_args
        ):
            return True
        if layouts and isinstance(
            t := layouts.get(run.output), ly.DmTensor | ly.TrfTensor | ly.VrfTensor | ly.SpmTensor
        ):
            txt = ly.render(t.element)
            return ly.rewrite_tile(txt, base + 1, base) != txt
        return False

    def depends_on(run: Run) -> bool:
        if each.axis in {ax for ax, _ in run.axes}:
            return True
        return bool(run.operands) and any(
            isinstance(p, Index) and p.var == each.var for p in run.position
        )

    dep = [r for r in runs_in(each.body) if depends_on(r)]
    if not dep or not all(can_rescale(r) for r in dep):
        return (base,)
    floor_t, down, cur = max(1, min_tile), list[int](), base // 2
    while cur >= floor_t and base % cur == 0:
        down.append(cur)
        cur //= 2
    hi = max_extent(each, envelope, tiled_count)
    up = [base * k for k in (2, 4, 8) if base * (k // 2) < hi and base * k <= 512]
    return (*reversed(down), base, *up)


def trips_for(
    each: Each, ext: Mapping[str, int], tile: int, tiled_count: int,
    bounds: Mapping[str, int] | None = None,
) -> int:  # fmt: skip
    """Computes ceil-divided trip count for `each` at `ext` with tile width `tile`."""
    width = max(1, tile)
    return max(1, (resolve_extent(each, ext, tiled_count, bounds) + width - 1) // width)


def tile_scale(base_tile: int, tile: int, hoistable: bool, min_rows: int = 1) -> float:
    """Returns DM/work scaling ratio `eff_tile / base_tile` clamped by `min_rows`."""
    if hoistable or base_tile <= 0 or tile <= 0 or tile == base_tile:
        return 1.0
    return max(tile, min(base_tile, max(1, min_rows))) / base_tile


def scaled_dm(
    layout: ly.Tensor | None,
    ext: Mapping[str, int],
    scale: float,
    fallback: int,
    step: TileStep | None = None,
) -> int:
    """Computes DM footprint directly from rescaled `TensorMapping`, keeping weights `1x`."""
    if layout is not None and step is not None and step.tile != step.base and layout.axes():
        rescaled = layout.rescale(step.axis, step.base, step.tile)
        if step.axis in layout.axes():
            return rescaled.total_size({**ext, step.axis: step.tile})
        if rescaled is not layout:
            return rescaled.total_size(ext)
        return layout.total_size(ext)
    base = layout.total_size(ext) if layout is not None else fallback
    return base if scale == 1.0 else (max(1, math.ceil(base * scale)) if base > 0 else 0)


def outer_trips(
    enclosing: tuple[Each, ...],
    each: Each | None,
    ext_list: Sequence[Mapping[str, int]],
    n_tiled: int,
    bounds: Mapping[str, int],
) -> tuple[int, ...]:
    """Computes product of enclosing non-`each` loop trips per corner shape."""

    def one(idx: int, e: Each, ext: Mapping[str, int]) -> int:
        if e is each:
            return 1
        if e.tile is not None and e.tile > 0:
            return trips_for(e, ext, e.tile, n_tiled, bounds)
        b = bounds.get(e.count, bounds.get(e.axis, 1))
        return max(1, ext.get(e.count, ext.get(e.axis, b))) if idx > 0 else 1

    return tuple(math.prod(one(i, e, ext) for i, e in enumerate(enclosing)) for ext in ext_list)


def period_shape(schedule: ScheduleIr, shape: Shape) -> Shape:
    """Clamps outermost sequential non-tiled `Each` axes to 1 period to match modulo `period`."""
    outer: set[str] = set()

    def walk(steps: tuple[Step, ...]) -> None:
        for step in steps:
            if isinstance(step, Each):
                if step.tile is None:
                    outer.update((step.axis, step.count))
            elif isinstance(step, Branch):
                walk(step.then_body)
                walk(step.else_body)

    walk(schedule.body)
    if not outer or not any(ax in outer and val != 1 for ax, val in shape.axes):
        return shape
    return Shape(tuple((ax, 1 if ax in outer else val) for ax, val in shape.axes))


def prune_branches(schedule: ScheduleIr, envelope: Envelope) -> ScheduleIr:
    """Folds dead `Branch` nodes whose threshold lies outside `envelope` bounds."""
    spans = {entry.axis: entry.span for entry in envelope.axes}

    def walk(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                out.append(s)
            elif isinstance(s, Each):
                out.append(s.model_copy(update={"body": walk(s.body)}))
            elif (sp := spans.get(s.axis)) is not None and sp.stop - 1 <= s.threshold:
                out.extend(walk(s.then_body))
            elif sp is not None and sp.start > s.threshold:
                out.extend(walk(s.else_body))
            else:
                upd = {"then_body": walk(s.then_body), "else_body": walk(s.else_body)}
                out.append(s.model_copy(update=upd))
        return tuple(out)

    new_body = walk(schedule.body)
    return schedule if new_body == schedule.body else schedule.model_copy(update={"body": new_body})
