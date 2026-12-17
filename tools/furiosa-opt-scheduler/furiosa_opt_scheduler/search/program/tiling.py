"""Tiled loop extent resolution, bidirectional power-of-two tile domains, and scaling."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir import work
from ...ir.schedule import Each, Index, OpKind, Run, Step, resolve_tile_axis, tile_axis_keys
from ...ir.schedule import layout as ly
from ...ir.schedule.tile import tile_tensor_error
from ...ir.visa import VisaIr
from ...machine.chip import Chip
from .branch import branch_count_error, max_extent, period_shape, prune_branches, resolve_extent
from .footprint import (
    TileStep,
    can_rescale,
    hbm_tile_caps,
    invariant_axes,
    max_tile_divisor,
    reg_bytes,
    scaled_dm,
    scaled_slice_dm,
    scaled_vrf,
)
from .model import Envelope

__all__ = [
    "TileLimits", "TileStep", "branch_count_error", "dependent_runs", "invariant_axes",
    "is_axis_invariant", "max_extent", "outer_trips", "period_shape", "prune_branches",
    "prune_vrf_tiles", "reg_bytes", "resolve_extent", "resolve_tile_axis", "scaled_dm",
    "scaled_slice_dm", "scaled_vrf", "tile_axis_keys", "tile_candidates", "tile_scale",
    "trips_for", "work_base_tile",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class TileLimits:
    """Per-slice VRF byte, DM byte, and VE/TE reduction-row bounds for upward tile pruning."""

    vrf_usable: int = 7 * 1024
    slice_dm: int = 0
    reduce_rows: int = 64


def is_axis_invariant(run: Run, each: Each | None, layout: ly.Tensor | None) -> bool:
    """Returns `True` iff `run` is a zero-operand load invariant to `each.axis`."""
    if each is None or run.operands or each.axis in {ax for ax, _ in run.axes}:
        return False
    if each.tile_axis and layout is not None and each.tile_axis in layout.axes():
        return False
    return layout is None or each.axis not in layout.axes()


def work_base_tile(
    base_tile: int, dump_tile: int | None, layout: ly.Tensor | None,
    sub_trips: int = 1, tile_axis: str | None = None,
) -> int:  # fmt: skip
    """Returns effective VISA dump tile width, guarding nested sub-tiled inner loops."""
    if dump_tile is None or dump_tile <= 0 or dump_tile == base_tile:
        return base_tile
    lay_t = layout.axis_sizes().get(tile_axis) if (layout is not None and tile_axis) else None
    if dump_tile == lay_t or (sub_trips > 1 and base_tile == dump_tile * sub_trips):
        return base_tile
    return dump_tile


def all_body_runs(steps: tuple[Step, ...]) -> list[Run]:
    """Collects every `Run` nested inside `steps`."""
    return [
        r for s in steps for r in (
            (s,) if isinstance(s, Run) else all_body_runs(s.body) if isinstance(s, Each)
            else (*all_body_runs(s.then_body), *all_body_runs(s.else_body))
        )
    ]  # fmt: skip


def dependent_runs(each: Each) -> list[Run]:
    """Collects body `Run`s of `each` whose work or indexing depends on `each.axis`/`each.var`."""
    return [
        r for r in all_body_runs(each.body)
        if each.axis in {ax for ax, _ in r.axes}
        or (r.operands and any(isinstance(p, Index) and p.var == each.var for p in r.position))
    ]  # fmt: skip


def tile_candidates(
    each: Each, envelope: Envelope, tiled_count: int, min_tile: int = 8,
    layouts: Mapping[str, ly.Tensor] | None = None,
) -> tuple[int, ...]:  # fmt: skip
    """Derives downward and upward power-of-two tiles when all body ops rescale cleanly."""
    if each.tile is None or each.tile <= 0:
        return (1,)
    if any(isinstance(c, Each) and c.tile is not None for c in each.body):
        return (each.tile,)
    base = each.tile
    tile_ax = resolve_tile_axis(each, layouts)

    body, dep = all_body_runs(each.body), dependent_runs(each)
    if not dep or not all(can_rescale(r, base, tile_ax, each.axis, layouts) for r in dep):
        return (base,)
    div = max_tile_divisor(body, tile_ax, layouts)
    hi, chip = max_extent(each, envelope, tiled_count), Chip()
    trf_in = frozenset(o.name for r in body if r.op_kind is OpKind.CONTRACT for o in r.operands)
    touched = (
        tuple(
            t
            for nm in {
                k
                for r in body
                for b in (*r.all_outputs(), *(o.name for o in r.operands))
                for k in (b, f"{b}_scale", f"{b}_scales")
            }
            if (t := layouts.get(nm)) is not None and tile_ax in t.axes()
        )
        if layouts
        else ()
    )

    hbm_caps = hbm_tile_caps(body, layouts)

    def fits_hw(cand: int) -> bool:
        ext = {each.axis: cand, tile_ax: cand}
        return all(cap % cand == 0 for cap in hbm_caps) and all(
            tile_tensor_error(
                t.rescale(tile_ax, base, cand), tile_ax, chip, ext, trf_half=t.name in trf_in
            )
            is None
            for t in touched
        )

    floor_t, down, cur = max(1, min_tile, div), list[int](), base // 2
    while cur >= floor_t and base % cur == 0 and cur % div == 0:
        if fits_hw(cur):
            down.append(cur)
        cur //= 2
    up, nxt = list[int](), base * 2
    while nxt // 2 < hi and nxt <= 4096 and fits_hw(nxt):
        up.append(nxt)
        nxt *= 2
    return (*reversed(down), base, *up)


def prune_vrf_tiles(
    each: Each, cands: tuple[int, ...], visa: VisaIr | None,
    limits: TileLimits | int = 7 * 1024, layouts: Mapping[str, ly.Tensor] | None = None,
) -> tuple[int, ...]:  # fmt: skip
    """Prunes upward tiles whose scaled VRF, per-slice DM, or row-reduction cap exceeds limits."""
    if visa is None or each.tile is None or each.tile <= 0 or len(cands) <= 1:
        return cands
    lim = limits if isinstance(limits, TileLimits) else TileLimits(vrf_usable=limits)
    base, dep, vrf_al = each.tile, dependent_runs(each), visa.group_allocs(work.MemorySpace.VRF)
    tile_ax = resolve_tile_axis(each, layouts)
    ax_k, tags = tile_axis_keys(each, layouts), frozenset({each.axis, tile_ax})
    stem = tile_ax.lower().rstrip("0123456789")
    has_stem = bool(stem) and stem != tile_ax.lower()

    def matches_tile(ax: str) -> bool:
        low = ax.lower()
        return low in ax_k or (has_stem and low.startswith(stem) and low[len(stem) :].isdigit())

    def axis_slices(node: ly.Mapping) -> int:
        if isinstance(node, ly.Pair):
            return axis_slices(node.left) * axis_slices(node.right)
        if isinstance(node, ly.Padding):
            return axis_slices(node.inner)
        return node.active_size() if (node.axes() & tags) else 1

    reqs, red_sl = list[tuple[tuple[work.Allocation, ...], int, int]](), list[int]()
    inv_ax = invariant_axes(layouts, ax_k)
    for r in dep:
        if not (al := vrf_al.get(r.named) or vrf_al.get(r.bind)):
            continue
        vb = max(
            visa.origin_peak_vrf.get(r.named, 0),
            visa.origin_peak_vrf.get(r.bind, 0),
            max((a.slice_allocated or a.live for a in al), default=0),
        )
        if vb > 0:
            reqs.append(
                (al, vb, visa.tile_of(r.named, tile_ax) or visa.tile_of(r.bind, tile_ax) or base)
            )
        out = layouts.get(r.output) if layouts else None
        scales_tile = any(matches_tile(ax) for a in al for ax in a.axes)
        if (
            lim.reduce_rows > 0 and scales_tile
            and isinstance(out, ly.DmTensor) and (out.element.axes() & tags)
            and any(
                isinstance(it, work.Ve) and (it.reduce_stages > 0 or it.inter_slice)
                for it in (visa.by_origin(r.named) or visa.by_origin(r.bind))
            )
        ):  # fmt: skip
            red_sl.append(max(1, axis_slices(out.slice)))
    dm_scr = [
        (lv.as_slice(), visa.tile_of(r.named, tile_ax) or visa.tile_of(r.bind, tile_ax) or base)
        for r in dep if lim.slice_dm > 0 for lv in visa.dm_lives
        if lv.slice_allocated > 0 and lv.origin in (r.named, r.bind)
        and all(u in (r.named, r.bind, visa.function) for u in lv.use_origins)
    ]  # fmt: skip
    if not reqs and not dm_scr and not red_sl:
        return cands
    kept = tuple(
        c for c in cands if c <= base or (
            all(
                scaled_vrf(al, vb, c / dt, ax_k, inv_ax) <= lim.vrf_usable
                for al, vb, dt in reqs if dt > 0
            )
            and all(lv.scaled_size(c / dt, ax_k, c) <= lim.slice_dm for lv, dt in dm_scr if dt)
            and all((c + rs - 1) // rs <= lim.reduce_rows for rs in red_sl)
        )
    )  # fmt: skip
    return kept or (base,)


def trips_for(
    each: Each, ext: Mapping[str, int], tile: int, tiled_count: int,
    bounds: Mapping[str, int] | None = None,
) -> int:  # fmt: skip
    """Computes offset-adjusted ceil-divided trip count for `each` at `ext` with width `tile`."""
    w = max(1, tile)
    return max(0, (resolve_extent(each, ext, tiled_count, bounds) + w - 1) // w + each.trip_offset)


def tile_scale(base_tile: int, tile: int, hoistable: bool, min_rows: int = 1) -> float:
    """Returns DM/work scaling ratio `eff_tile / base_tile` clamped by `min_rows`."""
    if hoistable or base_tile <= 0 or tile <= 0 or tile == base_tile:
        return 1.0
    return max(tile, min(base_tile, max(1, min_rows))) / base_tile


def outer_trips(
    enclosing: tuple[Each, ...], each: Each | None, ext_list: Sequence[Mapping[str, int]],
    n_tiled: int, bounds: Mapping[str, int],
) -> tuple[int, ...]:  # fmt: skip
    """Computes product of enclosing non-`each` loop trips per corner shape."""

    def one(idx: int, e: Each, ext: Mapping[str, int]) -> int:
        if e is each:
            return 1
        if e.tile is not None and e.tile > 0:
            return trips_for(e, ext, e.tile, n_tiled, bounds)
        b = bounds.get(e.count, bounds.get(e.axis, 1))
        raw = max(0, ext.get(e.count, ext.get(e.axis, b)) + e.trip_offset)
        return raw if idx > 0 else (1 if raw > 0 else 0)

    return tuple(math.prod(one(i, e, ext) for i, e in enumerate(enclosing)) for ext in ext_list)
