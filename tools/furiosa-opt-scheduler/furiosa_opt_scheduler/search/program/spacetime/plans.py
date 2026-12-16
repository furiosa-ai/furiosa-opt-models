"""Spatial-to-temporal axis-split enumeration, replay, and per-tile scaling."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence

from ....ir.mapping import Mapping, Pair, Shift, Symbol, UnaryMapping
from ....ir.schedule import Each, IteratorKind, Run, ScheduleIr, Step
from ....ir.schedule.layout import (
    DmTensor,
    DpeTensor,
    HbmTensor,
    SpmTensor,
    Tensor,
    TrfTensor,
    VrfTensor,
)
from ....machine import Machine
from ..model import AxisSplit, Envelope
from .split import split_axis

__all__ = ["apply_splits", "split_plans", "split_scales", "symbol_extents"]


def symbol_extents(tensors: Sequence[Tensor]) -> dict[str, int]:
    """Extracts declared `Symbol(axis, size)` extents across all tensor mappings."""
    found: dict[str, int] = {}

    def walk(node: Mapping) -> None:
        if isinstance(node, Symbol):
            if node.size > found.get(node.symbol, 0):
                found[node.symbol] = node.size
        elif isinstance(node, Pair):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, UnaryMapping):
            walk(node.inner)
        elif isinstance(node, Shift):
            walk(node.axis)

    for tensor in tensors:
        walk(tensor.chip)
        match tensor:
            case DmTensor():
                walk(tensor.cluster)
                walk(tensor.slice)
                walk(tensor.element)
            case HbmTensor():
                walk(tensor.element)
            case SpmTensor():
                walk(tensor.cluster)
                walk(tensor.pe)
                walk(tensor.element)
            case TrfTensor():
                walk(tensor.cluster)
                walk(tensor.slice)
                walk(tensor.lane)
                walk(tensor.element)
            case VrfTensor():
                walk(tensor.cluster)
                walk(tensor.slice)
                walk(tensor.element)
            case DpeTensor():
                walk(tensor.cluster)
                walk(tensor.slice)
    return found


def apply_splits(schedule: ScheduleIr, splits: Sequence[AxisSplit]) -> ScheduleIr | None:
    """Applies verified spatial-to-temporal `AxisSplit`s; returns `None` if any is a no-op."""
    sym_ext = symbol_extents(schedule.tensors)
    cur = schedule
    for sp in splits:
        if sp.tile < 1:
            return None
        nxt = split_axis(cur, sp.axis, sp.tile, sp.count, bound=sym_ext.get(sp.axis))
        if nxt == cur:
            return None
        cur = nxt
    return cur


def split_plans(
    schedule: ScheduleIr,
    envelope: Envelope,
    machine: Machine,
    *,
    limit: int = 6,
) -> tuple[tuple[ScheduleIr, tuple[AxisSplit, ...]], ...]:
    """Enumerates legal spatial-to-temporal axis splits reducing DM or enabling pipelining."""
    layouts = {t.name: t for t in schedule.tensors}
    counts_by_ax = {c.axis: c for c in schedule.counts}
    env_ext = {e.axis: max(1, e.span.stop - 1) for e in envelope.axes}
    sym_ext = symbol_extents(schedule.tensors)
    cands: dict[str, tuple[bool, bool, int]] = {}

    def scan(steps: tuple[Step, ...], enc: frozenset[str]) -> None:
        buf: list[Run] = []

        def flush() -> None:
            if not buf:
                return
            axes = dict.fromkeys(ax for r in buf for ax, _ in r.axes if ax not in enc)
            for ax in axes:
                hits = [i for i, r in enumerate(buf) if any(a == ax for a, _ in r.axes)]
                grp = buf[hits[0] : hits[-1] + 1]
                multi = len(grp) >= 2
                has_red = any(
                    a == ax and k == IteratorKind.REDUCTION for r in grp for a, k in r.axes
                )
                peak = max(
                    (
                        layouts[r.output].per_chip_size(env_ext)
                        for r in grp
                        if isinstance(layouts.get(r.output), DmTensor)
                    ),
                    default=0,
                )
                prev = cands.get(ax)
                cur = (multi, has_red, peak)
                if prev is None or cur > prev:
                    cands[ax] = cur
            buf.clear()

        for step in steps:
            if isinstance(step, Run):
                buf.append(step)
                continue
            flush()
            if isinstance(step, Each):
                scan(step.body, enc | {step.axis})
            else:
                scan(step.then_body, enc)
                scan(step.else_body, enc)
        flush()

    scan(schedule.body, frozenset())
    plans: list[tuple[ScheduleIr, tuple[AxisSplit, ...]]] = []
    half_dm = machine.chip.dm // 2
    ranked = sorted(cands.items(), key=lambda kv: kv[1], reverse=True)
    for ax, (multi, has_red, peak) in ranked:
        if not (multi or has_red or peak > half_dm):
            continue
        decl = counts_by_ax.get(ax)
        cname = decl.name if decl is not None else f"{ax.lower()}s"
        extent = (
            env_ext.get(ax)
            or env_ext.get(cname)
            or (decl.bound if decl else None)
            or sym_ext.get(ax)
        )
        if extent is None or extent < 2:
            continue
        tiles = tuple(
            dict.fromkeys(
                t
                for k in (2, 4, 8)
                if 1 <= (t := extent // k if extent % k == 0 else (extent + k - 1) // k) < extent
                and (extent + t - 1) // t >= 2
            )
        )
        for tile in tiles:
            if len(plans) >= limit:
                return tuple(plans)
            nxt = split_axis(schedule, ax, tile, cname, bound=sym_ext.get(ax))
            if nxt != schedule:
                plans.append((nxt, (AxisSplit(ax, tile, cname),)))
    return tuple(plans)


def split_scales(
    run: Run,
    enclosing: tuple[Each, ...],
    split_axes: frozenset[str],
    tile_map: PyMapping[str, int],
    extents: PyMapping[str, int],
) -> tuple[float, float]:
    """Returns `(work_frac, dm_frac)` for `run` inside newly split `Each` loops."""
    if not split_axes:
        return 1.0, 1.0
    r_axes = dict(run.axes)
    wf, df = 1.0, 1.0
    for each in enclosing:
        if each.tile is None or each.axis not in split_axes or each.axis not in r_axes:
            continue
        t_w = tile_map.get(each.axis, each.tile)
        o_ext = extents.get(each.count, extents.get(each.axis, 0))
        if o_ext > t_w > 0:
            frac = t_w / o_ext
            wf *= frac
            red_carry = r_axes[each.axis] == IteratorKind.REDUCTION and any(
                o.name == each.carry for o in run.operands
            )
            if not red_carry:
                df *= frac
    return wf, df
