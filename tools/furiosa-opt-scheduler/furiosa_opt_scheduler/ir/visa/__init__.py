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
from ..work import Allocation, Dpe, Edge, Graph, Item, MemorySpace, Ve
from .liveness import DmLive
from .schema import RawVisaDocument
from .span import CallerSpan, OriginKey, lookup_origin, pick_callsite, resolve_source_origins
from .walk import WalkState

if TYPE_CHECKING:
    from ..schedule.tree import Run

__all__ = ["VisaIr", "acyclic_edges", "load"]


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

    def __post_init__(self) -> None:
        if self.pinned_outer_ppns < 0:
            raise ValueError(f"pinned_outer_ppns must be non-negative: {self.pinned_outer_ppns!r}")
        if any(val < 0 for val in self.origin_peak_ppns.values()):
            raise ValueError("origin_peak_ppns values must be non-negative")

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        origin_map: Mapping[OriginKey, str] | None = None,
    ) -> Result[VisaIr, ParseError]:
        """Loads `--dump-visa` JSON, optionally mapping `(caller_file, line)` onto `Run.named`."""
        return load(path, origin_map=origin_map)

    def by_origin(self, origin: str) -> tuple[Item, ...]:
        """Returns lowered items for `origin`."""
        return tuple(item for item in self.graph.items if item.origin == origin)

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

    def rebind(self, origin_map: Mapping[OriginKey, str]) -> VisaIr:
        """Rebinds items, edges, allocations, and SSA DM liveness via `origin_map`."""
        targets = tuple(
            (
                item,
                lookup_origin(
                    item.origin,
                    self.caller_spans[idx] if idx < len(self.caller_spans) else (),
                    origin_map,
                )
                or item.origin,
            )
            for idx, item in enumerate(self.graph.items)
        )
        old_to_new: dict[str, str] = {}
        for item, target in targets:
            old_to_new.setdefault(item.origin, target)
        new_items = tuple(replace(item, origin=target) for item, target in targets)
        new_edges = acyclic_edges(
            tuple(
                Edge(
                    old_to_new.get(e.source, e.source), old_to_new.get(e.target, e.target), e.reason
                )
                for e in self.graph.edges
            )
        )

        def map_orig(orig: str) -> str:
            return old_to_new.get(orig) or lookup_origin(orig, (), origin_map) or orig

        new_allocs = tuple(replace(a, origin=map_orig(a.origin)) for a in self.graph.allocations)
        new_lives = DmLive.rebind_all(self.dm_lives, old_to_new, origin_map, self.function)

        def remap_dm(table: Mapping[str, int]) -> dict[str, int]:
            remapped: dict[str, int] = {}
            for orig, val in table.items():
                tgt = old_to_new.get(orig) or lookup_origin(orig, (), origin_map) or orig
                remapped[tgt] = max(remapped.get(tgt, 0), val)
            return remapped

        if new_lives:
            new_peak, new_out = DmLive.origin_dm(new_lives, self.function)
        else:
            new_peak = remap_dm(self.origin_peak_dm)
            new_out = remap_dm(self.origin_output_dm)
        return VisaIr(
            self.function, self.chips, Graph(new_items, new_edges, new_allocs),
            self.caller_spans, new_peak, new_out, new_lives,
            remap_dm(self.origin_peak_ppns), self.pinned_outer_ppns,
        )  # fmt: skip

    def join(
        self,
        runs: Sequence[Run],
        *,
        origin_map: Mapping[OriginKey, str] | None = None,
    ) -> VisaIr:
        """Joins commands onto `runs` by explicit `origin`, `origin_map`, or ordered spans."""
        base = self.rebind(origin_map) if origin_map else self
        known = {r.named for r in runs} | {r.bind for r in runs}
        if not runs or any(item.origin in known for item in base.graph.items):
            return base
        has_span = bool(self.caller_spans and any(self.caller_spans))
        seq_seen = tuple(
            dict.fromkeys(
                item.origin
                for idx, item in enumerate(base.graph.items)
                if (
                    picked := pick_callsite(
                        self.caller_spans[idx] if idx < len(self.caller_spans) else ()
                    )
                )
                is not None
                and picked.via_sequencer
            )
        )
        all_seen = tuple(
            dict.fromkeys(
                item.origin for item in base.graph.items if has_span or ":" in item.origin
            )
        )
        seen = seq_seen or all_seen
        if not seen:
            return base
        if src_map := resolve_source_origins(seen, runs):
            live_o = frozenset(lv.origin for lv in base.dm_lives)
            wins: dict[str, tuple[str, tuple[int, int, int]]] = {}
            for orig, tgt in src_map.items():
                its = base.by_origin(orig)
                wt = sum(
                    it.macs if isinstance(it, Dpe) else it.ops if isinstance(it, Ve)
                    else it.bytes_count for it in its
                )  # fmt: skip
                rk = (int(orig in live_o), wt, len(its))
                if tgt not in wins or rk > wins[tgt][1]:
                    wins[tgt] = (orig, rk)
            keep = frozenset(o for o, _ in wins.values())
            dropped = frozenset(orig for orig in src_map if orig not in keep)
            if dropped:
                kp = tuple(
                    (it, base.caller_spans[i] if i < len(base.caller_spans) else ())
                    for i, it in enumerate(base.graph.items) if it.origin not in dropped
                )  # fmt: skip
                k_sp = tuple(p[1] for p in kp) if base.caller_spans else ()
                k_al = tuple(a for a in base.graph.allocations if a.origin not in dropped)
                base = replace(
                    base, graph=Graph(tuple(p[0] for p in kp), base.graph.edges, k_al),
                    caller_spans=k_sp,
                )  # fmt: skip
            return base.rebind({o: t for o, t in src_map.items() if o in keep})
        auto_map: dict[OriginKey, str] = {
            orig: runs[min(i, len(runs) - 1)].named for i, orig in enumerate(seen)
        }
        return base.rebind(auto_map)


def load(
    path: Path,
    *,
    origin_map: Mapping[OriginKey, str] | None = None,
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
    peak_ppns = (
        {lookup_origin(k, (), origin_map) or k: v for k, v in doc.origin_peak_ppns.items()}
        if origin_map
        else dict(doc.origin_peak_ppns)
    )
    graph = Graph(tuple(st.items), acyclic_edges(st.edges), tuple(st.allocs))
    return Ok(VisaIr(
        fn_name, chips, graph, tuple(st.spans), peak_dm, output_dm,
        dm_lives, peak_ppns, doc.pinned_outer_ppns,
    ))  # fmt: skip
