"""Coordinate-indexed `OpId` event graphs expanded from canonical `ScheduleIr`, `VisaIr`, `RlIr`."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, replace

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.schedule.ir import parse_op_id
from ..ir.schedule.method import method_tu
from ..ir.visa.ir import VisaIr
from ..machine import Machine
from .fold import LoopFold
from .scaling import TileScale, non_tiled_row_scale
from .transfer import resolve_op_items

__all__ = [
    "Coord", "Event", "EventGraph", "FOLD_THRESHOLD", "Shape", "TileScale",
    "dm_bytes", "expand", "fold_trips", "non_tiled_row_scale", "parse_op_id",
]  # fmt: skip

Coord = tuple[tuple[str, int], ...]
FOLD_THRESHOLD = 6


@dataclass(frozen=True, slots=True)
class Shape:
    """One concrete runtime axis-extent point."""

    axes: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Event:
    """One lowered hardware work item at an exact loop coordinate, keyed by `OpId`."""

    op_id: sc.OpId | None
    coord: Coord
    item: work.Item


@dataclass(frozen=True, slots=True)
class EventGraph:
    """Expanded DAG of coordinate-indexed events, exact RAW/WAR edges, memory, and folds."""

    events: tuple[Event, ...]
    edges: tuple[tuple[int, int], ...]
    memory: work.Memory = work.Memory()
    folds: tuple[LoopFold, ...] = ()

    @classmethod
    def from_visa(cls, visa: VisaIr) -> EventGraph:
        """Lifts a standalone `OpId`-keyed `VisaIr` into an `EventGraph`."""
        events = tuple(Event(oid, (), it) for oid in sorted(visa.ops) for it in visa.ops[oid].items)
        peak = work.Memory()
        for ow in visa.ops.values():
            peak = peak.max(ow.scratch)
        return cls(events, (), visa.static.combine(peak))

    @classmethod
    def from_rl(cls, rl: RlIr) -> EventGraph:
        """Lifts a lowered `RlIr` work graph into an `EventGraph` preserving `OpId` tags."""
        events = tuple(Event(parse_op_id(it.origin), (), it) for it in rl.graph.items)
        by_orig: dict[str, list[int]] = defaultdict(list)
        for idx, it in enumerate(rl.graph.items):
            by_orig[it.origin].append(idx)
        edges = tuple(
            dict.fromkeys(
                (si, di) for e in rl.graph.edges if e.source != e.target
                for si in by_orig.get(e.source, ()) for di in by_orig.get(e.target, ()) if si != di
            )
        )  # fmt: skip
        dm_vals = (a.live for a in rl.graph.allocations if a.memory is work.MemorySpace.DM)
        return cls(events, edges, work.Memory(dm=max(dm_vals, default=0)))


def dm_bytes(vtype: sc.ValueType) -> int:
    """Returns per-chip DM bytes occupied by `vtype`, or `0` for non-DM values."""
    if isinstance(vtype, sc.Dm):
        return vtype.per_chip_size()
    return dm_bytes(vtype.data) + dm_bytes(vtype.scale) if isinstance(vtype, sc.Scaled) else 0


def fold_trips(fold: sc.Fold, extents: PyMapping[str, int], loop_vals: PyMapping[str, int]) -> int:
    """Evaluates trip count of `fold` from its typed `start` and `end` `LoopIndex` bounds."""
    tile = fold.tile

    def resolve(idx: sc.LoopIndex) -> int:
        match idx:
            case sc.Start(off=off):
                return off
            case sc.Loop(var=var, off=off):
                return loop_vals.get(var, 0) + off
            case sc.End(axis=ax, off=off):
                ext = max(0, extents.get(ax, 1))
                return ((ext + tile - 1) // tile if tile and ext > 0 else ext) + off

    return max(0, resolve(fold.end) - resolve(fold.start))


def expand(
    schedule: sc.ScheduleIr, visa: VisaIr, shape: Shape, *,
    dpe_sat_rows: int = 0, machine: Machine | None = None,
) -> EventGraph:  # fmt: skip
    """Expands `schedule` at `shape` with SSA RAW edges, `Op.aliases` WAR edges, and `Fold`s."""
    extents, folds, target = dict(shape.axes), list[LoopFold](), machine or Machine()
    events, edges, edge_set = list[Event](), list[tuple[int, int]](), set[tuple[int, int]]()
    producers: dict[sc.ValId, tuple[int, ...]] = {}
    readers: dict[sc.ValId, list[int]] = defaultdict(list)
    roots: dict[sc.ValId, sc.ValId] = {vid: vid for vid in schedule.values}
    peak_mem = visa.static

    def add_edges(srcs: tuple[int, ...] | list[int], dsts: tuple[int, ...]) -> None:
        for si in srcs:
            for di in dsts:
                if si != di and (pair := (si, di)) not in edge_set:
                    edge_set.add(pair)
                    edges.append(pair)

    def bind(dst: sc.ValId, src: sc.ValId) -> None:
        producers[dst], roots[dst] = producers.get(src, ()), roots[src]

    def emit_op(
        st: sc.Op, coord: Coord, active: tuple[str, int] | None, carried: frozenset[sc.ValId]
    ) -> None:
        nonlocal peak_mem
        ow, ts = visa.work_for(st.id, st.origin), TileScale.for_op(st, schedule, active, extents)
        unit, e0 = method_tu(st.method), len(events)
        for leaf in resolve_op_items(st, visa, schedule, extents, target):
            fac = ts.factor(leaf, dpe_sat_rows) if ts is not None else 1.0
            s_it = leaf.scale(fac) if fac != 1.0 else leaf
            if unit is not None and isinstance(s_it, work.Dpe | work.Ve | work.Switch):
                s_it = replace(s_it, unit=unit)
            events.append(Event(st.id, coord, s_it))
        created, aliased = tuple(range(e0, len(events))), {ai for ai, _ in st.aliases}
        arg_vals = tuple(a.val for a in st.args if isinstance(a, sc.Val))
        for vid in arg_vals:
            add_edges(producers.get(vid, ()), created)
        for ai, oi in st.aliases:
            if isinstance(a := st.args[ai], sc.Val):
                buf = roots[a.val]
                add_edges(readers.pop(buf, ()), created)
                roots[st.outs[oi]] = buf
        for idx, arg in enumerate(st.args):
            if isinstance(arg, sc.Val) and idx not in aliased:
                readers[roots[arg.val]].extend(created)
        producers.update(dict.fromkeys(st.outs, created))
        op_mem = visa.static.combine(ow.scratch if ow is not None else work.Memory())
        live = {roots[v] for v in (*carried, *arg_vals, *st.outs)}
        live_dm = sum(dm_bytes(schedule.values[r]) for r in live)
        peak_mem = peak_mem.max(replace(op_mem, dm=op_mem.dm + live_dm))

    def walk(
        stmts: tuple[sc.Stmt, ...], coord: Coord, loop_vals: dict[str, int],
        active: tuple[str, int] | None, carried: frozenset[sc.ValId],
    ) -> None:  # fmt: skip
        for st in stmts:
            match st:
                case sc.Empty():
                    pass
                case sc.Op():
                    emit_op(st, coord, active, carried)
                case sc.Fold(axis=ax, tile=t, var=var, carries=carries, body=body):
                    trips = fold_trips(st, extents, loop_vals)
                    do_fold = trips > FOLD_THRESHOLD
                    sim, ranges = (3 if do_fold else trips), list[tuple[int, int]]()
                    for c in carries:
                        bind(c.param, c.init)
                    nxt_c, nxt_t = carried | {c.param for c in carries}, (ax, t) if t else active
                    for it in range(sim):
                        e0 = len(events)
                        walk(body, (*coord, (ax, it)), {**loop_vals, var: it}, nxt_t, nxt_c)
                        ranges.append((e0, len(events)))
                        for c in carries:
                            bind(c.param, c.result)
                    if do_fold and len(ranges) >= 3:
                        i1, i2 = tuple(range(*ranges[1])), tuple(range(*ranges[2]))
                        if i1 and i2:
                            folds.append(LoopFold(i1, i2, trips - 3))
                    for c in carries:
                        bind(c.out, c.result if sim > 0 else c.init)
                case sc.Branch(axis=ax, threshold=th, merges=merges, then_body=tb, else_body=eb):
                    taken = extents.get(ax, 0) <= th
                    walk(tb if taken else eb, coord, loop_vals, active, carried)
                    for m in merges:
                        bind(m.out, m.then_val if taken else m.else_val)

    walk(schedule.body, (), {}, None, frozenset())
    return EventGraph(tuple(events), tuple(edges), peak_mem, tuple(folds))
