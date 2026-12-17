"""Adjacent `Each` loop fusion enumeration, replay, and eliminated-origin VISA pruning."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ....ir import work
from ....ir.schedule import Branch, CountDecl, Each, Run, ScheduleIr, Step, resolve_tile_axis
from ....ir.schedule import layout as ly
from ....ir.schedule import rewrite as rw
from ....ir.schedule.rewrite import Fuse, SubTile
from ....ir.visa import VisaIr
from ....machine import Machine
from ....result import Err, Ok, Result
from .. import fission as fiss_mod
from ..model import AxisSplit, AxisSwap, Envelope
from . import plans as pl_mod
from . import split as sp_mod
from .swap import swap_once

__all__ = [
    "ReplaySpec",
    "apply_fusions",
    "effective_visa",
    "fuse_plans",
    "prune_visa",
    "replay_topology",
]


@dataclass(frozen=True, slots=True)
class ReplaySpec:
    """Bundled structural loop-topology transforms for verified replay."""

    splits: tuple[AxisSplit, ...] = ()
    interchange: tuple[AxisSwap, ...] = ()
    fission: tuple[str, ...] = ()
    fusions: tuple[Fuse, ...] = ()
    subtiles: tuple[SubTile, ...] = ()


def replay_topology(
    schedule: ScheduleIr,
    spec: ReplaySpec,
    machine: Machine,
    envelope: Envelope,
) -> Result[tuple[ScheduleIr, tuple[CountDecl, ...]], tuple[str, str]]:
    """Replays `(splits, interchange, fission, fusions, subtiles)` in canonical order."""
    eff: ScheduleIr | None = schedule
    if spec.splits and (eff := pl_mod.apply_splits(eff, spec.splits)) is None:
        return Err((f"illegal axis split {spec.splits}", "regime.splits"))
    for pair in spec.interchange:
        body, swapped = swap_once(eff.body, pair)
        if body is None or not swapped:
            return Err((f"illegal interchange {spec.interchange}", "regime.interchange"))
        eff = eff.model_copy(update={"body": body})
    if spec.fission and (eff := fiss_mod.apply_fission(eff, spec.fission)) is None:
        return Err((f"illegal fission cut {spec.fission}", "regime.fission"))
    if spec.fusions and (eff := apply_fusions(eff, spec.fusions)) is None:
        return Err((f"illegal fusion {spec.fusions}", "regime.fusions"))
    added: tuple[CountDecl, ...] = ()
    if spec.subtiles:
        pre_c = set(eff.counts)
        cb = {k: max(1, b) for ax, nm, b in eff.counts if b is not None for k in (ax, nm)}
        eb = {e.axis: max(1, e.span.stop - 1) for e in envelope.axes}
        eff = sp_mod.apply_subtiles(eff, spec.subtiles, machine, {**cb, **eb})
        if eff is None:
            return Err((f"illegal subtile {spec.subtiles}", "regime.subtiles"))
        added = tuple(c for c in eff.counts if c not in pre_c)
    return Ok((eff, added))


def apply_fusions(schedule: ScheduleIr, fusions: Sequence[Fuse]) -> ScheduleIr | None:
    """Applies verified `Fuse` steps sequentially; returns `None` if any step is illegal."""
    cur = schedule
    for rule in fusions:
        res = rw.apply(cur, rule)
        if not isinstance(res, Ok):
            return None
        cur = res.value
    return cur


def fuse_plans(
    schedule: ScheduleIr,
    layouts: PyMapping[str, ly.Tensor],
    machine: Machine,
    *,
    limit: int = 4,
) -> tuple[tuple[ScheduleIr, tuple[Fuse, ...]], ...]:
    """Enumerates legal single and chained adjacent-`Each` fusions for disjunctive search."""
    _ = layouts, machine

    def pair_rules(steps: tuple[Step, ...]) -> list[Fuse]:
        counts: dict[str, int] = {}
        found: list[Fuse] = []

        def walk(seq: tuple[Step, ...]) -> None:
            for i in range(len(seq) - 1):
                a, b = seq[i], seq[i + 1]
                if (
                    isinstance(a, Each) and isinstance(b, Each) and a.axis == b.axis
                    and a.count == b.count and a.tile == b.tile and a.trip_offset == b.trip_offset
                    and (a.tile_axis == b.tile_axis or a.tile_axis is None or b.tile_axis is None)
                ):  # fmt: skip
                    idx = counts.get(a.axis, 0)
                    counts[a.axis] = idx + 1
                    found.append(Fuse(a.axis, idx))
            for s in seq:
                if isinstance(s, Each):
                    walk(s.body)
                elif isinstance(s, Branch):
                    walk(s.then_body)
                    walk(s.else_body)

        walk(steps)
        return found

    plans: list[tuple[ScheduleIr, tuple[Fuse, ...]]] = []
    seen: set[tuple[Step, ...]] = {schedule.body}
    frontier: list[tuple[ScheduleIr, tuple[Fuse, ...]]] = [(schedule, ())]
    for cur, seq in frontier:
        for rule in pair_rules(cur.body):
            if len(plans) >= limit:
                return tuple(plans)
            res = rw.apply(cur, rule)
            if isinstance(res, Ok) and res.value.body not in seen:
                seen.add(res.value.body)
                entry = (res.value, (*seq, rule))
                plans.append(entry)
                frontier.append(entry)
    return tuple(plans)


def prune_visa(visa: VisaIr, base: ScheduleIr, fused: ScheduleIr) -> VisaIr:
    """Drops VISA work items whose origins were eliminated by loop fusion (e.g. dead HBM pairs)."""

    def origins(steps: tuple[Step, ...]) -> frozenset[str]:
        return frozenset(
            k for s in steps for k in (
                (s.named, s.bind) if isinstance(s, Run) else origins(s.body)
                if isinstance(s, Each) else origins((*s.then_body, *s.else_body))
            )
        )  # fmt: skip

    dropped = origins(base.body) - origins(fused.body)
    if not dropped:
        return visa
    keep_idx = [i for i, it in enumerate(visa.graph.items) if it.origin not in dropped]
    if len(keep_idx) == len(visa.graph.items):
        return visa
    items = tuple(visa.graph.items[i] for i in keep_idx)
    allocs = tuple(a for a in visa.graph.allocations if a.origin not in dropped)
    edges = tuple(
        e for e in visa.graph.edges if e.source not in dropped and e.target not in dropped
    )
    spans = tuple(visa.caller_spans[i] for i in keep_idx) if visa.caller_spans else ()
    trips = tuple(visa.item_outer_trips[i] for i in keep_idx) if visa.item_outer_trips else ()
    return replace(
        visa,
        graph=work.Graph(items=items, allocations=allocs, edges=edges),
        caller_spans=spans,
        origin_peak_dm={k: v for k, v in visa.origin_peak_dm.items() if k not in dropped},
        origin_output_dm={k: v for k, v in visa.origin_output_dm.items() if k not in dropped},
        dm_lives=tuple(d for d in visa.dm_lives if d.origin not in dropped),
        origin_peak_ppns={k: v for k, v in visa.origin_peak_ppns.items() if k not in dropped},
        item_outer_trips=trips,
        origin_axes={k: v for k, v in visa.origin_axes.items() if k not in dropped},
        origin_peak_trf={k: v for k, v in visa.origin_peak_trf.items() if k not in dropped},
        origin_peak_vrf={k: v for k, v in visa.origin_peak_vrf.items() if k not in dropped},
    )


def effective_visa(
    visa: VisaIr, base: ScheduleIr, cand: ScheduleIr, has_fusions: bool, has_subtiles: bool
) -> VisaIr:
    """Adjusts `visa` for fused-out origins and sub-tiled base dump widths."""
    cur = prune_visa(visa, base, cand) if has_fusions else visa
    if not has_subtiles:
        return cur
    layouts = {t.name: t for t in base.tensors}
    base_tiles: dict[str, tuple[str, int]] = {}

    def walk(steps: tuple[Step, ...], tile_info: tuple[str, int] | None) -> None:
        for s in steps:
            if isinstance(s, Run) and tile_info is not None:
                base_tiles[s.named] = tile_info
                base_tiles[s.bind] = tile_info
            elif isinstance(s, Each):
                nxt = (resolve_tile_axis(s, layouts), s.tile) if s.tile is not None else tile_info
                walk(s.body, nxt)
            elif isinstance(s, Branch):
                walk(s.then_body, tile_info)
                walk(s.else_body, tile_info)

    walk(base.body, None)
    if not base_tiles:
        return cur
    axes = {k: dict(v) for k, v in cur.origin_axes.items()}
    changed = False
    for orig, (tax, width) in base_tiles.items():
        slot = axes.setdefault(orig, {})
        if tax not in slot:
            slot[tax] = width
            changed = True
    return replace(cur, origin_axes=axes) if changed else cur
