"""Coordinate-indexed `OpId` event graphs expanded from canonical `ScheduleIr`, `VisaIr`, `RlIr`."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, replace

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.schedule import method as mt
from ..ir.schedule.ir import parse_op_id
from ..ir.schedule.method import method_tu
from ..ir.schedule.rewrite.axis_sem import axis_extent
from ..ir.visa.control import Launch
from ..ir.visa.control_eval import eval_body
from ..ir.visa.ir import VisaIr
from ..machine import Machine
from ..result import Ok
from .scaling import TileScale, non_tiled_row_scale
from .transfer import resolve_op_items

__all__ = [
    "Coord", "Event", "EventGraph", "Shape", "TileScale",
    "count_error", "dm_bytes", "expand", "fold_trips", "non_tiled_row_scale", "parse_op_id",
]  # fmt: skip

Coord = tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Shape:
    axes: tuple[tuple[str, int], ...]
    launch: Launch | None = None


@dataclass(frozen=True, slots=True)
class Event:
    op_id: sc.OpId | None
    coord: Coord
    item: work.Item


@dataclass(frozen=True, slots=True)
class EventGraph:
    """Expanded DAG of coordinate-indexed events, exact RAW/WAR edges, and peak memory."""

    events: tuple[Event, ...]
    edges: tuple[tuple[int, int], ...]
    memory: work.Memory = work.Memory()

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


def count_error(cnt: sc.Count, launch: Launch) -> str | None:
    """Returns an out-of-range error if `launch` projects `cnt` outside `[0, cnt.upper]`."""
    inp = next((x for x in launch.inputs if x.tensor == int(cnt.value)), None)
    if inp is None or cnt.projection.index >= len(inp.words):
        return None
    raw = inp.words[cnt.projection.index]
    if raw < 0:
        return f"raw {raw} < 0"
    if isinstance(cnt.projection, sc.CeilDivProjection):
        proj = (raw + cnt.projection.unit - 1) // cnt.projection.unit if raw > 0 else 0
    else:
        proj = raw
    if proj > cnt.upper:
        return f"projected {proj} > upper {cnt.upper}"
    return None


def fold_trips(
    fold: sc.Fold,
    extents: PyMapping[str, int],
    loop_vals: PyMapping[str, int],
    schedule: sc.ScheduleIr | None = None,
    launch: Launch | None = None,
) -> int:
    """Evaluates trip count of `fold` from its typed `start` and `end` `LoopIndex` bounds."""
    tile = fold.tile

    def apply_off(base: int, off: int) -> int:
        return base + off if off >= 0 else max(0, base + off)

    def bound_count(cnt: sc.Count) -> int | None:
        if launch is None:
            return None
        inp = next((x for x in launch.inputs if x.tensor == int(cnt.value)), None)
        if inp is None or cnt.projection.index >= len(inp.words):
            return None
        raw = max(0, inp.words[cnt.projection.index])
        if isinstance(cnt.projection, sc.CeilDivProjection):
            return (raw + cnt.projection.unit - 1) // cnt.projection.unit if raw > 0 else 0
        return raw

    def resolve(idx: sc.LoopIndex, *, is_start: bool) -> int:
        match idx:
            case sc.Start(off=off):
                return apply_off(0, off)
            case sc.Loop(var=var, off=off):
                return apply_off(loop_vals.get(var, 0), off)
            case sc.Count(upper=upper, off=off):
                if (concrete := bound_count(idx)) is not None:
                    ext = concrete
                else:
                    ext = 0 if is_start else max(0, upper)
                base = (ext + tile - 1) // tile if tile and ext > 0 else ext
                return apply_off(base, off)
            case sc.End(axis=ax, off=off):
                if ax in extents:
                    ext = max(0, extents[ax])
                else:
                    fb = (axis_extent(schedule, ax) or 1) if schedule is not None else 1
                    ext = max(0, fb)
                base = (ext + tile - 1) // tile if tile and ext > 0 else ext
                return apply_off(base, off)

    return max(0, resolve(fold.end, is_start=False) - resolve(fold.start, is_start=True))


def expand(
    schedule: sc.ScheduleIr, visa: VisaIr, shape: Shape, *, machine: Machine | None = None
) -> EventGraph:
    """Expands `schedule` at `shape` with exact trip counts, RAW edges, and `Op.aliases` WAR."""
    extents, target = dict(shape.axes), machine or Machine()
    dpe_sat_rows = target.chip.cluster.pe.tu.dpe.mac_rows
    events, edges, edge_set = list[Event](), list[tuple[int, int]](), set[tuple[int, int]]()
    producers: dict[sc.ValId, tuple[int, ...]] = {}
    readers: dict[sc.ValId, list[int]] = defaultdict(list)
    roots: dict[sc.ValId, sc.ValId] = {vid: vid for vid in schedule.values}
    dm_sz = {vid: dm_bytes(vt) for vid, vt in schedule.values.items()}
    next_slot = -1

    def can_ping_pong(vt: sc.ValueType | None) -> bool:
        if vt is None or isinstance(vt, sc.Hbm | sc.Opaque):
            return False
        sram = target.chip.cluster.pe.sram
        if isinstance(vt, sc.Trf):
            return 2 * vt.slice_size(extents) < sram.trf
        if isinstance(vt, sc.Vrf):
            return 2 * vt.slice_size(extents) <= sram.vrf_usable
        if isinstance(vt, sc.Dm):
            return (
                2 * vt.slice_size(extents) <= sram.dm
                and 2 * vt.per_chip_size(extents) <= target.chip.dm
            )
        if isinstance(vt, sc.Scaled):
            return can_ping_pong(vt.data) and can_ping_pong(vt.scale)
        return False

    def fresh_slot(like: sc.ValId) -> sc.ValId:
        nonlocal next_slot
        sid = sc.ValId(next_slot)
        next_slot -= 1
        dm_sz[sid] = dm_sz.get(like, 0)
        return sid

    it_cache: dict[tuple[sc.OpId, tuple[str, int] | None], tuple[work.Item, ...]] = {}
    ctrl_deps: list[tuple[int, ...]] = []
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
        ow = visa.work_for(st.id, st.origin)
        ck = (st.id, active)
        if (cached := it_cache.get(ck)) is None:
            bound = (
                eval_body(ow.control, shape.launch, visa.digest)
                if ow is not None and ow.control and shape.launch is not None
                else None
            )
            leaves = (
                bound.value
                if isinstance(bound, Ok)
                else resolve_op_items(st, visa, schedule, extents, target)
            )
            ts = TileScale.for_op(
                st, schedule, active, None if isinstance(bound, Ok) else extents,
                ow.axes if ow is not None else None,
            )  # fmt: skip
            unit, built = method_tu(st.method), list[work.Item]()
            for leaf in leaves:
                fac = ts.factor(leaf, dpe_sat_rows) if ts is not None else 1.0
                if isinstance(leaf, work.Dpe) and leaf.fetch is not None and ts is not None:
                    f_fac = ts.factor(leaf.fetch, dpe_sat_rows)
                    ft = leaf.fetch.scale(f_fac) if f_fac != 1.0 else leaf.fetch
                    s_it: work.Item = replace(leaf.scale(fac) if fac != 1.0 else leaf, fetch=ft)
                else:
                    s_it = leaf.scale(fac) if fac != 1.0 else leaf
                if isinstance(s_it, work.Dpe) and isinstance(st.method, mt.DirectMethod):
                    s_it = replace(s_it, fetch=None)
                elif (
                    isinstance(s_it, work.Dpe)
                    and isinstance(st.method, mt.SwitchMethod)
                    and isinstance(sw := st.method.switch, mt.Broadcast1 | mt.TransposedBroadcast1)
                    and (
                        s_it.fetch is None
                        or s_it.fetch.config != sw.kind
                        or s_it.fetch.slice0 != sw.slice0
                        or s_it.fetch.slice1 != sw.slice1
                    )
                    and st.args
                    and isinstance(st.args[0], sc.Val)
                ):
                    raw_a = schedule.values.get(st.args[0].val)
                    a_dm = raw_a.data if isinstance(raw_a, sc.Scaled) else raw_a
                    if isinstance(a_dm, sc.Dm):
                        eff_a = {**a_dm.axis_sizes(), **extents}
                        s_it = replace(
                            s_it,
                            fetch=work.Switch(
                                st.tag, max(1, a_dm.per_chip_size(eff_a)),
                                max(1, sw.slice1 * sw.slice0), sw.kind, sw.slice0,
                                max(1, a_dm.slice_size(eff_a)), st.method.tu, slice1=sw.slice1,
                            ),
                        )  # fmt: skip
                if unit is not None and isinstance(
                    s_it, work.Dpe | work.Ve | work.Te | work.Switch
                ):
                    s_it = (
                        replace(s_it, unit=unit, fetch=replace(s_it.fetch, unit=unit))
                        if isinstance(s_it, work.Dpe) and s_it.fetch is not None
                        else replace(s_it, unit=unit)
                    )
                if isinstance(s_it, work.Link) and isinstance(
                    st.method, mt.TdmaMethod | mt.PdmaMethod
                ):
                    ch = (
                        work.Engine.PDMA
                        if isinstance(st.method, mt.PdmaMethod)
                        else work.Engine.TDMA
                    )
                    kd = work.LinkKind.PCIE if ch is work.Engine.PDMA else work.LinkKind.CHIP_SYNC
                    s_it = replace(s_it, channel=ch, kind=kd)
                built.append(s_it)
            it_cache[ck] = cached = tuple(built)
        e0 = len(events)
        events.extend(Event(st.id, coord, s_it) for s_it in cached)
        created, aliased = tuple(range(e0, len(events))), {ai for ai, _ in st.aliases}
        arg_vals = tuple(a.val for a in st.args if isinstance(a, sc.Val))
        for vid in arg_vals:
            add_edges(producers.get(vid, ()), created)
        for a in st.args:
            if isinstance(a, sc.Idx) and isinstance(a.index, sc.Count):
                add_edges(producers.get(a.index.value, ()), created)
        for dep in ctrl_deps:
            add_edges(dep, created)
        for oi, out_v in enumerate(st.outs):
            if not isinstance(schedule.values.get(out_v), sc.Hbm | sc.Opaque | None) and all(
                o != oi for _, o in st.aliases
            ):
                add_edges(readers.pop(roots[out_v], ()), created)
                add_edges(producers.get(out_v, ()), created)
        for ai, oi in st.aliases:
            if isinstance(a := st.args[ai], sc.Val):
                add_edges(readers.pop(roots[a.val], ()), created)
                roots[st.outs[oi]] = roots[a.val]
        for idx, arg in enumerate(st.args):
            if isinstance(arg, sc.Val) and idx not in aliased:
                readers[roots[arg.val]].extend(created)
        producers.update(dict.fromkeys(st.outs, created))
        op_mem = visa.static.combine(ow.scratch if ow is not None else work.Memory())
        live = {roots[v] for v in (*carried, *arg_vals, *st.outs)}
        peak_mem = peak_mem.max(replace(op_mem, dm=op_mem.dm + sum(dm_sz[r] for r in live)))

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
                    trips = fold_trips(st, extents, loop_vals, schedule, shape.launch)
                    c_evs = tuple(
                        ev
                        for b in (st.start, st.end)
                        if isinstance(b, sc.Count)
                        for ev in producers.get(b.value, ())
                    )
                    if c_evs:
                        ctrl_deps.append(c_evs)
                    pp_slots: dict[sc.ValId, tuple[sc.ValId, sc.ValId]] = {}
                    for c in carries:
                        bind(c.param, c.init)
                        if can_ping_pong(schedule.values.get(c.result)):
                            sa, sb = fresh_slot(c.result), fresh_slot(c.result)
                            pp_slots[c.result] = (sa, sb)
                            roots[c.result] = sa
                    nxt_c, nxt_t = carried | {c.param for c in carries}, (ax, t) if t else active
                    for it in range(trips):
                        walk(body, (*coord, (ax, it)), {**loop_vals, var: it}, nxt_t, nxt_c)
                        for c in carries:
                            bind(c.param, c.result)
                            if (pair := pp_slots.get(c.result)) is not None:
                                roots[c.result] = pair[1] if (it % 2 == 0) else pair[0]
                    if c_evs:
                        ctrl_deps.pop()
                    for c in carries:
                        bind(c.out, c.result if trips > 0 else c.init)
                case sc.Branch(axis=ax, threshold=th, merges=merges, then_body=tb, else_body=eb):
                    taken = extents.get(ax, 0) <= th
                    walk(tb if taken else eb, coord, loop_vals, active, carried)
                    for m in merges:
                        bind(m.out, m.then_val if taken else m.else_val)

    walk(schedule.body, (), {}, None, frozenset())
    return EventGraph(tuple(events), tuple(edges), peak_mem)
