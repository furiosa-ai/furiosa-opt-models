"""Loader for compiler `--dump-visa` JSON projected onto `ir.work.Graph` and SSA DM peaks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from ...result import Err, Ok, Result
from ...structures import break_cycles
from ..schema import ParseError
from ..work import Allocation, Edge, Graph, Item, MemorySpace
from .liveness import DmLive
from .profile import LeafWork, Profile
from .schema import RawVisaDocument
from .span import CallerSpan, OriginKey, lookup_origin, match_run_origins, pick_callsite
from .walk import WalkState, lookup_axis_size

if TYPE_CHECKING:
    from ..schedule.tree import Run

__all__ = ["LeafWork", "Profile", "VisaIr", "acyclic_edges", "load"]


def acyclic_edges(edges: Sequence[Edge]) -> tuple[Edge, ...]:
    """Deduplicates `edges` and removes self-loops and cycles in program order."""
    kept, seen, out = (
        set(break_cycles([(e.source, e.target) for e in edges])),
        set[tuple[str, str]](),
        list[Edge](),
    )
    for e in edges:
        if (pair := (e.source, e.target)) in kept and pair not in seen:
            seen.add(pair)
            out.append(e)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class VisaIr:
    """Real leaf VISA commands from `cargo-furiosa-opt --dump-visa`, grouped by `origin`."""

    function: str
    chips: int
    graph: Graph
    caller_spans: tuple[tuple[CallerSpan, ...], ...] = ()
    origin_peak_dm: dict[str, int] = field(default_factory=dict)
    origin_output_dm: dict[str, int] = field(default_factory=dict)
    dm_lives: tuple[DmLive, ...] = ()
    origin_peak_ppns: dict[str, int] = field(default_factory=dict)
    pinned_outer_ppns: int = 0
    item_outer_trips: tuple[int, ...] = ()
    origin_axes: dict[str, dict[str, int]] = field(default_factory=dict)
    origin_peak_trf: dict[str, int] = field(default_factory=dict)
    origin_peak_vrf: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pinned_outer_ppns < 0 or any(v < 0 for v in self.origin_peak_ppns.values()):
            raise ValueError("PPN counts must be non-negative")

    @classmethod
    def load(
        cls, path: Path, *, origin_map: Mapping[OriginKey, str] | None = None
    ) -> Result[VisaIr, ParseError]:
        """Loads `--dump-visa` JSON, optionally mapping `(caller_file, line)` onto `Run.named`."""
        return load(path, origin_map=origin_map)

    def by_origin(self, origin: str) -> tuple[Item, ...]:
        """Returns lowered items for `origin`."""
        return tuple(item for item in self.graph.items if item.origin == origin)

    def outer_trips_of(self, index: int) -> int:
        """Returns single-origin top-level `For` trip scale for `graph.items[index]`."""
        return self.item_outer_trips[index] if index < len(self.item_outer_trips) else 1

    def tile_of(self, origin: str, tile_axis: str | None = None) -> int | None:
        """Returns dumped extent of `tile_axis` for `origin` from structured VISA shape symbols."""
        return lookup_axis_size(self.origin_axes.get(origin), tile_axis)

    def items_for(self, origin: str, *, normalize_outer: bool = False) -> tuple[Item, ...]:
        """Returns lowered items for `origin`, optionally normalizing single-origin outer `For`s."""
        return tuple(
            item.scale(1.0 / div) if (div := self.outer_trips_of(idx) if normalize_outer else 1) > 1
            else item
            for idx, item in enumerate(self.graph.items)
            if item.origin == origin
        )  # fmt: skip

    def group_allocs(
        self, region: MemorySpace = MemorySpace.DM
    ) -> dict[str, tuple[Allocation, ...]]:
        """Groups on-chip allocations for `region` (`Dm`, `Trf`, `Vrf`) by `origin`."""
        grouped: dict[str, list[Allocation]] = {}
        for alloc in self.graph.allocations:
            if alloc.memory is region:
                grouped.setdefault(alloc.origin, []).append(alloc)
        return {k: tuple(v) for k, v in grouped.items()}

    def by_span(self, file: str, line: int) -> tuple[Item, ...]:
        """Returns items whose `caller_spans` or `origin` matches `(file, line)`."""
        return tuple(
            item
            for idx, item in enumerate(self.graph.items)
            if any(
                sp.matches(file, line)
                for sp in (self.caller_spans[idx] if idx < len(self.caller_spans) else ())
            )
            or ((orig := CallerSpan.parse(item.origin)) is not None and orig.matches(file, line))
        )

    def rebind(
        self,
        origin_map: Mapping[OriginKey, str],
        *,
        drop_origins: frozenset[str] = frozenset(),
    ) -> VisaIr:
        """Rebinds items, edges, allocations, and SSA DM liveness via `origin_map`."""
        old_to_new: dict[str, str] = {}
        new_items, new_spans, new_trips = (
            list[Item](), list[tuple[CallerSpan, ...]](), list[int](),
        )  # fmt: skip
        for idx, item in enumerate(self.graph.items):
            spans = self.caller_spans[idx] if idx < len(self.caller_spans) else ()
            target = lookup_origin(item.origin, spans, origin_map) or item.origin
            old_to_new.setdefault(item.origin, target)
            if item.origin in drop_origins:
                continue
            new_items.append(replace(item, origin=target))
            if self.caller_spans:
                new_spans.append(spans)
            if self.item_outer_trips:
                new_trips.append(self.outer_trips_of(idx))
        new_edges = acyclic_edges(tuple(
            Edge(old_to_new.get(e.source, e.source), old_to_new.get(e.target, e.target), e.reason)
            for e in self.graph.edges
        ))  # fmt: skip

        def map_orig(orig: str) -> str:
            return old_to_new.get(orig) or lookup_origin(orig, (), origin_map) or orig

        new_allocs = tuple(
            replace(a, origin=map_orig(a.origin))
            for a in self.graph.allocations
            if a.origin not in drop_origins
        )
        kept_lives = (
            tuple(lv for lv in self.dm_lives if lv.origin not in drop_origins)
            if drop_origins else self.dm_lives
        )  # fmt: skip
        new_lives = DmLive.rebind_all(kept_lives, old_to_new, origin_map, self.function)

        def remap_dm(table: Mapping[str, int]) -> dict[str, int]:
            remapped: dict[str, int] = {}
            for orig, val in table.items():
                tgt = old_to_new.get(orig) or lookup_origin(orig, (), origin_map) or orig
                remapped[tgt] = max(remapped.get(tgt, 0), val)
            return remapped

        new_axes: dict[str, dict[str, int]] = {}
        for orig, ax_m in self.origin_axes.items():
            if orig not in drop_origins:
                cur = new_axes.setdefault(old_to_new.get(orig, orig), {})
                for sym, sz in ax_m.items():
                    cur[sym] = max(cur.get(sym, 0), sz)
        new_peak, new_out = (
            DmLive.origin_dm(new_lives, self.function) if new_lives
            else (remap_dm(self.origin_peak_dm), remap_dm(self.origin_output_dm))
        )  # fmt: skip
        return VisaIr(
            self.function, self.chips, Graph(tuple(new_items), new_edges, new_allocs),
            tuple(new_spans), new_peak, new_out, new_lives, remap_dm(self.origin_peak_ppns),
            self.pinned_outer_ppns, tuple(new_trips), new_axes,
            remap_dm(self.origin_peak_trf), remap_dm(self.origin_peak_vrf),
        )  # fmt: skip

    def join(
        self, runs: Sequence[Run], *, origin_map: Mapping[OriginKey, str] | None = None,
        allow_positional: bool = True,
    ) -> VisaIr:  # fmt: skip
        """Joins commands onto `runs` by stripped name/source binding, or ordered fallback."""
        base = self.rebind(origin_map) if origin_map else self
        if not runs:
            return base
        uniq: dict[str, tuple[CallerSpan, ...]] = {}
        for idx, item in enumerate(base.graph.items):
            if item.origin not in uniq:
                uniq[item.origin] = base.caller_spans[idx] if idx < len(base.caller_spans) else ()
        matched, dropped = match_run_origins(
            tuple(uniq.items()), tuple((r.named, r.bind) for r in runs)
        )
        if matched:
            if not dropped and all(matched[k] == k for k in matched):
                return base
            return base.rebind(matched, drop_origins=dropped)
        if not allow_positional:
            return base
        has_span = any(base.caller_spans)
        seq_seen = tuple(
            orig for orig, sp in uniq.items()
            if (picked := pick_callsite(sp)) is not None and picked.via_sequencer
        )  # fmt: skip
        seen = seq_seen or tuple(o for o in uniq if has_span or ":" in o)
        if not seen or len(seen) != len(runs):
            return base
        return base.rebind({orig: run.named for orig, run in zip(seen, runs, strict=True)})


def load(
    path: Path, *, origin_map: Mapping[OriginKey, str] | None = None
) -> Result[VisaIr, ParseError]:
    """Loads compiler `--dump-visa` JSON and projects it onto `ir.work.Graph` and SSA DM peaks."""
    try:
        doc = RawVisaDocument.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        return Err(ParseError(path, str(exc)))
    fn_name, chips = next(iter(doc.functions)), 1
    if doc.launches:
        launch_fn, cfg = doc.launches[0]
        if launch_fn in doc.functions:
            fn_name = launch_fn
        if cfg.chip > 0:
            chips = cfg.chip
    st = WalkState(fn_name, chips, origin_map)
    try:
        st.walk(doc.functions[fn_name].body)
    except ValueError as exc:
        return Err(ParseError(path, str(exc)))
    dm_lives = st.live.finalize()
    peak_dm, output_dm = DmLive.origin_dm(dm_lives, fn_name)
    peak_trf = DmLive.origin_dm(tuple(lv.as_slice() for lv in st.trf_live.finalize()), fn_name)[0]
    peak_vrf = DmLive.origin_dm(tuple(lv.as_slice() for lv in st.vrf_live.finalize()), fn_name)[0]
    peak_ppns = (
        {lookup_origin(k, (), origin_map) or k: v for k, v in doc.origin_peak_ppns.items()}
        if origin_map
        else dict(doc.origin_peak_ppns)
    )
    graph = Graph(tuple(st.items), acyclic_edges(st.edges), tuple(st.allocs))
    return Ok(VisaIr(
        fn_name, chips, graph, tuple(st.spans), peak_dm, output_dm, dm_lives,
        peak_ppns, doc.pinned_outer_ppns, tuple(st.item_outer_trips), st.origin_axes,
        peak_trf, peak_vrf,
    ))  # fmt: skip
