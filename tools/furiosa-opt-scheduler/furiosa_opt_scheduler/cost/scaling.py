"""Tile-ratio and non-tiled HBM `Row`-cap work scaling for `events`, `floor`, and `price`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..ir import work
from ..ir.schedule import ir as sc

__all__ = ["ROW_CAPS", "ROW_ITEM_KEYS", "TileScale", "non_tiled_row_scale"]

ROW_CAPS = frozenset({"Reach", "RowCap"})
ROW_ITEM_KEYS = frozenset({"row", "span", "keys", "cache"})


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
    return max(0.05, min(1.0, row_ext / max(caps)))


@dataclass(frozen=True, slots=True)
class TileScale:
    """Per-op tile scaling context (`ref_tile -> target_tile`) or non-tiled HBM `Row` scale."""

    ratio: float
    ref_tile: int
    target_tile: int
    ax_keys: frozenset[str] = frozenset()

    @classmethod
    def for_op(
        cls,
        op: sc.Op,
        schedule: sc.ScheduleIr,
        active: tuple[str, int] | None,
        extents: PyMapping[str, int] | None = None,
    ) -> TileScale | None:
        """Derives per-op `TileScale` from `Fold.tile`, or non-tiled HBM `Row` cap scaling."""
        if active is None:
            if extents is None or (row_ext := extents.get("Row", 0)) <= 0:
                return None
            caps = [
                sz
                for vid in (*(a.val for a in op.args if isinstance(a, sc.Val)), *op.outs)
                if isinstance(vt := schedule.values.get(vid), sc.Hbm)
                for sym, sz in vt.axis_sizes().items()
                if sym in ROW_CAPS and sz > row_ext
            ]
            if not caps:
                return None
            return cls(max(0.05, min(1.0, row_ext / max(caps))), 0, 0, ROW_ITEM_KEYS)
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
        """Computes effective hardware tile scaling factor for `item`."""
        if self.ratio == 1.0:
            return 1.0
        if self.ref_tile == 0:
            hit = bool(item.axes) and any(k in a.lower() for a in item.axes for k in self.ax_keys)
            return self.ratio if hit else 1.0
        match item:
            case work.Dpe():
                if item.rows is None and min(self.ref_tile, self.target_tile, dpe_sat_rows) > 0:
                    dp = (self.ref_tile + dpe_sat_rows - 1) // dpe_sat_rows
                    tp = (self.target_tile + dpe_sat_rows - 1) // dpe_sat_rows
                    return (tp / dp) * (self.ratio * self.ref_tile / self.target_tile)
                return self.ratio
            case work.Ve() | work.Te():
                return self.ratio
            case work.Hbm() | work.Sram() | work.Switch() | work.Link():
                hit = (
                    not item.axes
                    or not self.ax_keys
                    or any(
                        a.lower() in self.ax_keys
                        or any(k in a.lower() for k in self.ax_keys if len(k) >= 3)
                        for a in item.axes
                    )
                )
                return self.ratio if hit else 1.0
