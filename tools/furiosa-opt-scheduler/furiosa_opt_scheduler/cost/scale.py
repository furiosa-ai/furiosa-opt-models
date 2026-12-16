"""Schedule loop-geometry scaling (`tile_scales`, `scale_item`) and active `Branch` counting."""

from __future__ import annotations

from dataclasses import dataclass

from ..ir import work
from ..ir.schedule import (
    Branch,
    CountLe,
    Each,
    IndexEq,
    Run,
    ScheduleIr,
    Step,
    resolve_tile_axis,
    tile_axis_keys,
)
from ..ir.visa import VisaIr

__all__ = [
    "Shape",
    "TileScale",
    "branch_levels",
    "depends_on_tile",
    "item_tile_factor",
    "scale_item",
    "tile_ratios",
    "tile_scales",
]


@dataclass(frozen=True, slots=True)
class Shape:
    """One concrete axis-extent point inside an `Envelope`."""

    axes: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class TileScale:
    """Per-run tile scaling context (`dump_tile -> target_tile`) and active tiled axis keys."""

    ratio: float
    dump_tile: int
    target_tile: int
    ax_keys: frozenset[str] = frozenset()


def depends_on_tile(axes: tuple[str, ...], ax_keys: frozenset[str]) -> bool:
    """Returns `True` iff tensor `axes` depend on the tiled loop axis (or `axes` is unspecified)."""
    if not axes or not ax_keys:
        return True
    for ax in axes:
        low = ax.lower()
        if low in ax_keys or any(k in low for k in ax_keys if len(k) >= 3):
            return True
    return False


def item_tile_factor(item: work.Item, ts: TileScale, dpe_sat_rows: int = 0) -> float:
    """Computes effective hardware tile scaling factor for `item` under `ts`."""
    if ts.ratio == 1.0:
        return 1.0
    match item:
        case work.Dpe():
            if item.rows is None and ts.dump_tile > 0 and ts.target_tile > 0 and dpe_sat_rows > 0:
                base_ratio = ts.target_tile / ts.dump_tile
                extra = ts.ratio / base_ratio if base_ratio > 0.0 else 1.0
                dump_p = (ts.dump_tile + dpe_sat_rows - 1) // dpe_sat_rows
                targ_p = (ts.target_tile + dpe_sat_rows - 1) // dpe_sat_rows
                return (targ_p / dump_p) * extra
            return ts.ratio
        case work.Ve() | work.Te():
            return ts.ratio
        case work.Hbm() | work.Sram() | work.Switch() | work.Link():
            return ts.ratio if depends_on_tile(item.axes, ts.ax_keys) else 1.0


def scale_item(item: work.Item, ts: TileScale, dpe_sat_rows: int = 0) -> work.Item:
    """Scales `item` by its physics-accurate per-engine tile factor under `ts`."""
    fac = item_tile_factor(item, ts, dpe_sat_rows)
    return item.scale(fac) if fac != 1.0 else item


def tile_scales(
    schedule: ScheduleIr, visa: VisaIr, extents: dict[str, int]
) -> dict[str, TileScale]:
    """Computes per-run `TileScale` (`dump -> target`), guarding nested sub-tiled loops."""
    ax_cnt = {ax: nm for ax, nm, _ in schedule.counts}
    cb = {k: max(1, b) for ax, nm, b in schedule.counts if b is not None for k in (ax, nm)}
    layouts = {t.name: t for t in schedule.tensors}
    out: dict[str, TileScale] = {}

    def resolve_ext(ax: str, cnt: str | None, default: int) -> int:
        return next((extents[k] for k in (cnt, ax, ax_cnt.get(ax)) if k and k in extents), default)

    def walk(
        steps: tuple[Step, ...], active: tuple[str, str, int, int, frozenset[str]] | None
    ) -> None:
        for step in steps:
            match step:
                case Run():
                    if active is not None:
                        t_ax, t_sym, t_w, sub, ax_k = active
                        is_inv = not step.operands and t_ax not in {ax for ax, _ in step.axes}
                        dt = visa.tile_of(step.named, t_sym) or visa.tile_of(step.bind, t_sym)
                        if (
                            not is_inv
                            and dt
                            and dt > 0
                            and t_w != dt
                            and not (sub > 1 and t_w == dt * sub)
                        ):
                            ts = TileScale(float(t_w) / dt, dt, t_w, ax_k)
                            out[step.named] = out[step.bind] = ts
                case Each():
                    fb = cb.get(step.count, cb.get(step.axis, 1))
                    ext, t = resolve_ext(step.axis, step.count, fb), step.tile
                    trips = max(0, ((ext + t - 1) // t if t and t > 0 else ext) + step.trip_offset)
                    nxt = (
                        (
                            step.axis,
                            resolve_tile_axis(step, layouts),
                            t,
                            1,
                            tile_axis_keys(step, layouts),
                        )
                        if t and t > 0
                        else (active[0], active[1], active[2], active[3] * max(1, trips), active[4])
                        if active is not None
                        else None
                    )
                    walk(step.body, nxt)
                case Branch():
                    g = step.effective_guard
                    if isinstance(g, CountLe):
                        arm = (
                            step.then_body
                            if g.holds(resolve_ext(g.axis, g.count, 0))
                            else step.else_body
                        )
                        walk(arm, active)
                    else:
                        walk((*step.then_body, *step.else_body), active)

    walk(schedule.body, None)
    return out


def tile_ratios(schedule: ScheduleIr, visa: VisaIr, extents: dict[str, int]) -> dict[str, float]:
    """Computes `eff_tile / dump_tile` scaling ratios per run, guarding nested sub-tiled loops."""
    return {k: ts.ratio for k, ts in tile_scales(schedule, visa, extents).items()}


def branch_levels(schedule: ScheduleIr, shape: Shape) -> int:
    """Counts active runtime `Branch` dispatch levels executed at `shape`."""
    extents, ax_cnt = dict(shape.axes), {ax: nm for ax, nm, _ in schedule.counts}

    def resolve_ext(ax: str, cnt: str | None, default: int) -> int:
        return next((extents[k] for k in (cnt, ax, ax_cnt.get(ax)) if k and k in extents), default)

    def walk(
        steps: tuple[Step, ...], factor: int, dom: dict[str, tuple[int, int | None, frozenset[int]]]
    ) -> int:
        total = 0
        for step in steps:
            if isinstance(step, Each):
                ext, tile = resolve_ext(step.axis, step.count, 1), step.tile
                raw = (ext + tile - 1) // tile if tile and tile > 0 else ext
                trips = max(0, raw + step.trip_offset)
                if trips > 0:
                    ndom = {**dom, step.var: (trips, None, frozenset[int]())}
                    total += walk(step.body, factor * trips, ndom)
            elif isinstance(step, Branch):
                total += factor
                match guard := step.effective_guard:
                    case IndexEq(var=var, slot=slot):
                        f1, r1, td, ed = 0, factor, dom, dom
                        if (entry := dom.get(var)) is not None:
                            tr, pin, exc = entry
                            if pin is not None:
                                f1, r1 = (factor, 0) if pin == slot else (0, factor)
                            elif 0 <= slot < tr and slot not in exc:
                                f1 = factor // max(1, tr - len(exc))
                                r1 = factor - f1
                                td = {**dom, var: (tr, slot, exc)}
                                ed = {**dom, var: (tr, None, exc | {slot})}
                        if f1:
                            total += walk(step.then_body, f1, td)
                        if r1:
                            total += walk(step.else_body, r1, ed)
                    case CountLe(axis=ax, count=cnt):
                        arm = (
                            step.then_body
                            if guard.holds(resolve_ext(ax, cnt, 0))
                            else step.else_body
                        )
                        total += walk(arm, factor, dom)
        return total

    return walk(schedule.body, 1, {})
