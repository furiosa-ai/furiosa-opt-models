"""Coordinate-indexed hardware event graphs expanded from `ScheduleIr` and `VisaIr`."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from ..ir import work
from ..ir.schedule import Branch, CountLe, Each, IndexEq, Run, ScheduleIr, Step, method_tu
from ..ir.visa import VisaIr
from .fold import LoopFold
from .scale import Shape, branch_levels, scale_item, tile_ratios, tile_scales

__all__ = [
    "Coord", "Event", "EventGraph", "LoopFold", "Shape", "branch_levels", "expand", "tile_ratios",
]  # fmt: skip

Coord = tuple[tuple[str, int], ...]
FOLD_THRESHOLD = 16


@dataclass(frozen=True, slots=True)
class Event:
    """One lowered hardware work item at an exact loop-iteration coordinate."""

    origin: str
    coord: Coord
    item: work.Item


@dataclass(frozen=True, slots=True)
class EventGraph:
    """Expanded DAG of coordinate-indexed events, exact index edges, and allocations."""

    events: tuple[Event, ...]
    edges: tuple[tuple[int, int], ...]
    allocations: tuple[work.Allocation, ...] = ()
    folds: tuple[LoopFold, ...] = ()

    @classmethod
    def from_work(cls, graph: work.Graph) -> EventGraph:
        """Lifts a flat `work.Graph` into an `EventGraph` with empty loop coordinates."""
        events = tuple(Event(origin=it.origin, coord=(), item=it) for it in graph.items)
        by_o: dict[str, list[int]] = defaultdict(list)
        for idx, ev in enumerate(events):
            by_o[ev.origin].append(idx)
        edge_set, edges = set[tuple[int, int]](), list[tuple[int, int]]()
        for e in graph.edges:
            if e.source == e.target:
                continue
            for si in by_o.get(e.source, ()):
                for di in by_o.get(e.target, ()):
                    if si != di and (pair := (si, di)) not in edge_set:
                        edge_set.add(pair)
                        edges.append(pair)
        return cls(events, tuple(edges), graph.allocations)


def expand(
    schedule: ScheduleIr, visa: VisaIr, shape: Shape, *, dpe_sat_rows: int = 0
) -> EventGraph:
    """Expands `schedule` at `shape` into an exact coordinate-indexed `EventGraph`."""
    extents, ax_cnt = dict(shape.axes), {ax: nm for ax, nm, _ in schedule.counts}

    def all_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r for s in steps for r in (
                (s,) if isinstance(s, Run) else all_runs(s.body) if isinstance(s, Each)
                else (*all_runs(s.then_body), *all_runs(s.else_body))
            )
        ]  # fmt: skip

    runs = all_runs(schedule.body)
    origins = {item.origin for item in visa.graph.items}
    visa = visa.join(runs, allow_positional=len(runs) == 1 and len(origins) == 1)
    scales = tile_scales(schedule, visa, extents)

    def has_high_slot(steps: tuple[Step, ...], var: str) -> bool:
        for s in steps:
            if isinstance(s, Each) and has_high_slot(s.body, var):
                return True
            if isinstance(s, Branch):
                g = s.effective_guard
                if isinstance(g, IndexEq) and g.var == var and g.slot >= 1:
                    return True
                if has_high_slot((*s.then_body, *s.else_body), var):
                    return True
        return False

    def resolve_ext(ax: str, cnt: str | None, default: int) -> int:
        return next((extents[k] for k in (cnt, ax, ax_cnt.get(ax)) if k and k in extents), default)

    events, edge_set, edges = list[Event](), set[tuple[int, int]](), list[tuple[int, int]]()
    folds: list[LoopFold] = []
    producers: dict[str, tuple[int, ...]] = {}
    by_origin: dict[str, list[int]] = defaultdict(list)

    def add_edge(src_index: int, dst_index: int) -> None:
        if src_index != dst_index and (pair := (src_index, dst_index)) not in edge_set:
            edge_set.add(pair)
            edges.append(pair)

    def unpack(text: str | None) -> tuple[str, ...]:
        skip = ("_", "Default::default()", "Carry::zero()")
        cleaned = (text or "").replace("(", " ").replace(")", " ").replace(",", " ")
        return tuple(t for t in cleaned.split() if t and t not in skip)

    def bind_toks(
        dst: tuple[str, ...], src: tuple[str, ...], src_map: dict[str, tuple[int, ...]]
    ) -> None:
        if not dst or not src:
            return
        if len(dst) == len(src):
            for dt, st in zip(dst, src, strict=True):
                if evs := src_map.get(st):
                    producers[dt] = evs
        elif merged := tuple(dict.fromkeys(e for st in src for e in src_map.get(st, ()))):
            for dt in dst:
                producers[dt] = merged

    def walk(
        steps: tuple[Step, ...], coord: Coord, loop_vals: dict[str, int], in_outer: bool = False
    ) -> None:
        for step in steps:
            match step:
                case Run():
                    leaves = visa.items_for(step.named, normalize_outer=in_outer) or visa.items_for(
                        step.bind, normalize_outer=in_outer
                    )
                    ts = scales.get(step.named) or scales.get(step.bind)
                    has_u = step.tu is not None or step.exec_method is not None
                    unit = method_tu(step.method) if has_u else None
                    start_index = len(events)
                    for leaf in leaves:
                        sc = scale_item(leaf, ts, dpe_sat_rows) if ts is not None else leaf
                        item = (
                            replace(sc, unit=unit)
                            if unit is not None and isinstance(sc, work.Dpe | work.Ve | work.Switch)
                            else sc
                        )  # fmt: skip
                        events.append(Event(origin=step.named, coord=coord, item=item))
                    created = tuple(range(start_index, len(events)))
                    if created:
                        base_origin = leaves[0].origin
                        by_origin[base_origin].extend(created)
                        if step.named != base_origin:
                            by_origin[step.named].extend(created)
                        for operand in step.operands:
                            for si in producers.get(operand.name, ()):
                                for di in created:
                                    add_edge(si, di)
                        for output in dict.fromkeys((step.bind, *step.all_outputs())):
                            producers[output] = created
                case Each():
                    ext, t = resolve_ext(step.axis, step.count, 1), step.tile
                    raw = (ext + t - 1) // t if t and t > 0 else ext
                    c_toks = unpack(step.carry)
                    bind_toks(
                        c_toks,
                        unpack(step.init if step.init is not None else step.carry),
                        producers,
                    )
                    r_toks = unpack(step.result or step.carry)
                    acc: dict[str, list[int]] = {rt: [] for rt in r_toks}
                    trips = max(0, raw + step.trip_offset)
                    do_fold = trips > FOLD_THRESHOLD and not has_high_slot(step.body, step.var)
                    sim_trips = 3 if do_fold else trips
                    iter_ranges: list[tuple[int, int]] = []
                    for it in range(sim_trips):
                        ev0 = len(events)
                        walk(
                            step.body,
                            (*coord, (step.axis, it)),
                            {**loop_vals, step.var: it},
                            in_outer or t is None,
                        )
                        iter_ranges.append((ev0, len(events)))
                        for rt in r_toks:
                            acc[rt].extend(producers.get(rt, ()))
                        bind_toks(c_toks, r_toks, producers)
                    if do_fold and len(iter_ranges) >= 3:
                        i1 = tuple(range(*iter_ranges[1]))
                        i2 = tuple(range(*iter_ranges[2]))
                        if i1 and i2:
                            folds.append(LoopFold(i1, i2, trips - 3))
                    rmap = {
                        rt: tuple(dict.fromkeys(acc[rt])) or producers.get(rt, ()) for rt in r_toks
                    }
                    bind_toks(unpack(step.bind), r_toks, rmap)
                case Branch():
                    match guard := step.effective_guard:
                        case IndexEq(var=var, slot=slot):
                            ok = loop_vals.get(var, -1) == slot
                        case CountLe(axis=ax, count=cnt):
                            ok = guard.holds(resolve_ext(ax, cnt, 0))
                    walk(step.then_body if ok else step.else_body, coord, loop_vals, in_outer)

    walk(schedule.body, (), {})

    for edge in visa.graph.edges:
        if edge.source == edge.target:
            continue
        src_i, dst_i = by_origin.get(edge.source, ()), by_origin.get(edge.target, ())
        if not src_i or not dst_i:
            continue
        src_d, dst_d = defaultdict[int, list[int]](list), defaultdict[int, list[int]](list)
        for si in src_i:
            src_d[len(events[si].coord)].append(si)
        for di in dst_i:
            dst_d[len(events[di].coord)].append(di)
        for sd, sg in src_d.items():
            for dd, dg in dst_d.items():
                plen, by_pre = min(sd, dd), defaultdict[Coord, list[int]](list)
                for di in dg:
                    by_pre[events[di].coord[:plen]].append(di)
                for si in sg:
                    for di in by_pre.get(events[si].coord[:plen], ()):
                        add_edge(si, di)
    return EventGraph(tuple(events), tuple(edges), visa.graph.allocations, tuple(folds))
