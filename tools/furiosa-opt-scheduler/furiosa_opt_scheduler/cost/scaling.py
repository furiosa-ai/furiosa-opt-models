"""Tile-ratio and non-tiled HBM `Row`-cap work scaling for `events`, `floor`, and `price`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..ir import work
from ..ir.schedule import ir as sc

__all__ = [
    "ROW_CAPS",
    "ROW_ITEM_KEYS",
    "TileScale",
    "cache_kv_scale",
    "non_tiled_item_scale",
    "non_tiled_row_scale",
]

ROW_CAPS = frozenset({"Reach", "RowCap"})
ROW_ITEM_KEYS = frozenset({"row", "span", "keys", "cache"})
NON_CACHE_ROW_KEYS = frozenset({"row", "span", "keys"})


def cache_kv_scale(
    values: Iterable[sc.ValueType],
    extents: PyMapping[str, int],
    ref_axes: PyMapping[str, int] | None = None,
) -> float | None:
    """Computes `Context`-driven KV-cache work scale for non-tiled paged-cache ops."""
    ctx_ext, row_ext = extents.get("Context", 0), extents.get("Row", 0)
    if ctx_ext <= 0 or row_ext <= 0:
        return None
    caps = [
        sz
        for vt in values
        if isinstance(vt, sc.Hbm)
        for sym, sz in vt.axis_sizes().items()
        if sym in ROW_CAPS and sz > 0
    ]
    if not caps:
        return None
    ref_ctx = max((v for k, v in (ref_axes or {}).items() if "keys" in k.lower()), default=0)
    if ref_ctx <= 0:
        ref_ctx = max(caps)
    active_kv = row_ext * ctx_ext if ctx_ext > row_ext else ctx_ext
    return active_kv / ref_ctx


def is_cache_kv_item(item: work.Item) -> bool:
    """True when `item` is keyed on paged KV-cache (`Cache`) rather than query `Rows`."""
    lows = tuple(a.lower() for a in item.axes)
    return any("cache" in a for a in lows) and not any("row" in a for a in lows)


def non_tiled_item_scale(
    values: Iterable[sc.ValueType],
    item: work.Item,
    extents: PyMapping[str, int],
    ref_axes: PyMapping[str, int] | None = None,
) -> float:
    """Per-item scale for non-tiled ops: `Context` for KV `Cache` items, `Row / cap` otherwise."""
    val_t = tuple(values)
    if is_cache_kv_item(item) and (kv_s := cache_kv_scale(val_t, extents, ref_axes)) is not None:
        return kv_s
    row_ext = extents.get("Row", 0)
    if row_ext <= 0 or not item.axes:
        return 1.0
    caps = [
        sz
        for vt in val_t
        if isinstance(vt, sc.Hbm)
        for sym, sz in vt.axis_sizes().items()
        if sym in ROW_CAPS and sz > row_ext
    ]
    if not caps or not any(k in a.lower() for a in item.axes for k in ROW_ITEM_KEYS):
        return 1.0
    return min(1.0, row_ext / max(caps))


def non_tiled_row_scale(
    values: Iterable[sc.ValueType], items: Sequence[work.Item], extents: PyMapping[str, int]
) -> float:
    """Scales non-tiled ops carrying static HBM row caps (`Reach`/`RowCap`) by `Row / cap`."""
    row_ext = extents.get("Row", 0)
    if row_ext <= 0 or not items:
        return 1.0
    caps = [
        sz
        for vt in values
        if isinstance(vt, sc.Hbm)
        for sym, sz in vt.axis_sizes().items()
        if sym in ROW_CAPS and sz > row_ext
    ]
    if not caps or not any(
        k in a.lower() for it in items for a in it.axes for k in ROW_ITEM_KEYS
    ):
        return 1.0
    max_cap = max(caps)
    ctx_ext = extents.get("Context", 0)
    has_ctx = ctx_ext > 0 and any(
        k in a.lower() for it in items for a in it.axes for k in ("cache", "keys")
    )
    eff = max(row_ext, min(max_cap, ctx_ext) // 8) if has_ctx else row_ext
    return min(1.0, eff / max_cap)


@dataclass(frozen=True, slots=True)
class TileScale:
    """Per-op tile scaling context (`ref_tile -> target_tile`) or non-tiled HBM `Row` scale."""

    ratio: float
    ref_tile: int
    target_tile: int
    ax_keys: frozenset[str] = frozenset()
    extra: tuple[TileScale, ...] = ()

    @classmethod
    def for_op(
        cls,
        op: sc.Op,
        schedule: sc.ScheduleIr,
        active: tuple[str, int] | None,
        extents: PyMapping[str, int] | None = None,
        ref_axes: PyMapping[str, int] | None = None,
    ) -> TileScale | None:
        """Derives per-op `TileScale` from `VisaIr` compiled axes vs `schedule`."""
        if ref_axes:
            cur_ax: dict[str, int] = {}
            for vid in (*(a.val for a in op.args if isinstance(a, sc.Val)), *op.outs):
                if not isinstance(vt := schedule.values.get(vid), sc.Hbm | sc.Opaque | None):
                    for sym, sz in vt.axis_sizes().items():
                        cur_ax[sym] = max(cur_ax.get(sym, 0), sz)
            scales: list[TileScale] = []
            for sym, tgt in cur_ax.items():
                ref = ref_axes.get(sym, 0)
                if ref > 0 and tgt > 0 and tgt != ref:
                    keys = frozenset(
                        {sym.lower(), *(s.lower() for s, v in cur_ax.items() if v == tgt)}
                    )
                    scales.append(cls(tgt / ref, ref, tgt, keys))
            if scales:
                f = scales[0]
                return (
                    f
                    if len(scales) == 1
                    else cls(f.ratio, f.ref_tile, f.target_tile, f.ax_keys, tuple(scales[1:]))
                )
        if active is None:
            if extents is None or (row_ext := extents.get("Row", 0)) <= 0:
                return None
            op_vts = tuple(
                schedule.values[vid]
                for vid in (*(a.val for a in op.args if isinstance(a, sc.Val)), *op.outs)
                if vid in schedule.values
            )
            kv_s = cache_kv_scale(op_vts, extents, ref_axes)
            caps = [
                sz
                for vt in op_vts
                if isinstance(vt, sc.Hbm)
                for sym, sz in vt.axis_sizes().items()
                if sym in ROW_CAPS and sz > row_ext
            ]
            if kv_s is not None:
                cache_ts = cls(kv_s, 0, 0, frozenset({"cache"}))
                if not caps:
                    return cache_ts
                return cls(min(1.0, row_ext / max(caps)), 0, 0, NON_CACHE_ROW_KEYS, (cache_ts,))
            if not caps:
                return None
            return cls(min(1.0, row_ext / max(caps)), 0, 0, ROW_ITEM_KEYS)
        ax, target = active
        low, matched = ax.lower(), dict[str, int]()
        for vid in (*(a.val for a in op.args if isinstance(a, sc.Val)), *op.outs):
            if not isinstance(vt := schedule.values[vid], sc.Hbm | sc.Opaque):
                for sym, sz in vt.axis_sizes().items():
                    if sym == ax or low in sym.lower():
                        matched[sym] = max(matched.get(sym, 0), sz)
        if not matched:
            return None
        ref = matched.get(ax, max(matched.values()))
        keys = frozenset({low, *(s.lower() for s in matched)})
        return cls(target / ref, ref, target, keys) if ref > 0 and ref != target else None

    def factor(self, item: work.Item, dpe_sat_rows: int = 0) -> float:
        """Computes effective hardware tile scaling factor for `item` across all rescaled axes."""

        def one(ts: TileScale) -> float:
            if ts.ratio == 1.0:
                return 1.0
            if ts.ref_tile == 0:
                if ts.ax_keys == frozenset({"cache"}):
                    return ts.ratio if is_cache_kv_item(item) else 1.0
                hit = bool(item.axes) and any(k in a.lower() for a in item.axes for k in ts.ax_keys)
                return ts.ratio if hit else 1.0
            ax_hit = (
                not item.axes
                or not ts.ax_keys
                or any(
                    a.lower() in ts.ax_keys
                    or any(k in a.lower() for k in ts.ax_keys if len(k) >= 3)
                    for a in item.axes
                )
            )
            if not ax_hit:
                return 1.0
            match item:
                case work.Dpe():
                    if item.rows is None and min(ts.ref_tile, ts.target_tile, dpe_sat_rows) > 0:
                        dp = (ts.ref_tile + dpe_sat_rows - 1) // dpe_sat_rows
                        tp = (ts.target_tile + dpe_sat_rows - 1) // dpe_sat_rows
                        return (tp / dp) * (ts.ratio * ts.ref_tile / ts.target_tile)
                    return ts.ratio
                case work.Ve() | work.Te() | work.Hbm() | work.Sram() | work.Switch() | work.Link():
                    return ts.ratio

        fac = one(self)
        for sub in self.extra:
            fac *= one(sub)
        return fac
