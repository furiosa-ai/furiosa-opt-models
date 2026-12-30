from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

from ..ir import work
from ..ir.schema import StrictModel
from ..ir.visa.access import Region
from .events import EventGraph

__all__ = ["Hazard", "validate"]

SHORT_CUSTOM_BROADCAST_RINGS = frozenset({16, 64, 128})


class Hazard(StrictModel):
    code: Literal["HAZARD"] = "HAZARD"
    kind: Literal[
        "RAW",
        "WAR",
        "WAW",
        "STRIDE",
        "BOUNDS",
        "BROADCAST_RING",
        "INTRA_REDUCE_ACC",
        "LUT_TO_TRF",
        "HALF_PE_PACKET",
        "PADDED_SLICE_PAIR",
    ]
    event: int
    buffer: int | str
    previous: int | None = None
    detail: str


@dataclass(frozen=True, slots=True)
class Use:
    event: int
    mode: Literal["R", "W"]
    region: Region


@dataclass(slots=True)
class History:
    readers: list[Use] = field(default_factory=list)
    writers: list[Use] = field(default_factory=list)


def validate(graph: EventGraph) -> tuple[Hazard, ...]:
    events = graph.events
    explicit = any(e.command and e.command.waits is not None for e in events)
    parents: dict[int, set[int]] = defaultdict(set)
    history: dict[int | str, History] = defaultdict(History)
    slots: dict[int, History] = defaultdict(History)
    issues: list[Hazard] = []
    if explicit or any(e.command and (e.command.reads or e.command.writes) for e in events):
        for src, dst in graph.edges:
            parents[dst].add(src)

    def ordered(src: int, dst: int) -> bool:
        if src in parents[dst]:
            return True
        seen: set[int] = set()
        stack = [dst]
        while stack:
            current = stack.pop()
            if current == src:
                return True
            if current not in seen:
                seen.add(current)
                stack.extend(p for p in parents[current] if p >= src)
        return False

    def visit(prior: History, use: Use) -> None:
        dst, region = use.event, use.region
        pending = prior.writers
        if use.mode == "W":
            pending = pending + prior.readers
            prior.writers, prior.readers = [], []
        for old in pending:
            src, other = old.event, old.region
            lo = max(region.offset, other.offset)
            hi = min(region.offset + region.size, other.offset + other.size)
            if use.mode == "W":
                if hi - lo == other.size and ordered(src, dst):
                    continue
                (prior.writers if old.mode == "W" else prior.readers).append(old)
            if lo >= hi or src == dst or ordered(src, dst):
                continue
            if events[src].item.engine != events[dst].item.engine and not (
                events[src].op_id == events[dst].op_id and events[src].coord == events[dst].coord
            ):
                issues.append(
                    Hazard(
                        kind="RAW" if use.mode == "R" else "WAR" if old.mode == "R" else "WAW",
                        event=dst,
                        previous=src,
                        buffer=region.buffer,
                        detail=f"{events[src].item.engine}->{events[dst].item.engine} [{lo},{hi})",
                    )
                )
        (prior.writers if use.mode == "W" else prior.readers).append(use)

    for i, event in enumerate(events):
        sw = (
            event.item
            if isinstance(event.item, work.Switch)
            else event.item.fetch
            if isinstance(event.item, work.Dpe)
            else None
        )
        if (
            sw is not None
            and sw.config == "CustomBroadcast"
            and sw.active_slices == 1
            and sw.ring_size in SHORT_CUSTOM_BROADCAST_RINGS
        ):
            issues.append(
                Hazard(
                    kind="BROADCAST_RING",
                    event=i,
                    buffer=sw.origin,
                    detail=f"single-slice CustomBroadcast ring_size={sw.ring_size}",
                )
            )
        cmd = event.command
        if cmd is None:
            continue
        for chk in cmd.checks:
            issues.append(Hazard(kind=chk.kind, event=i, buffer=chk.buffer, detail=chk.detail))
        if (view := cmd.indirect) is not None:
            if len(view.strides) > 1:
                issues.append(
                    Hazard(
                        kind="STRIDE",
                        event=i,
                        buffer=view.table,
                        detail=f"indices {view.indices}: row strides {sorted(view.strides)}",
                    )
                )
            if (
                view.first < 0
                or (view.rows is not None and view.first >= view.rows)
                or (
                    view.last is not None
                    and (
                        view.last < view.first or (view.rows is not None and view.last >= view.rows)
                    )
                )
            ):
                issues.append(
                    Hazard(
                        kind="BOUNDS",
                        event=i,
                        buffer=view.table,
                        detail=f"indices {view.indices}: [{view.first},{view.last}] vs {view.rows}",
                    )
                )
        for region in cmd.reads:
            visit(history[region.buffer], Use(i, "R", region))
        for region in cmd.writes:
            visit(history[region.buffer], Use(i, "W", region))
        if explicit and not (cmd.reads or cmd.writes):
            for slot in event.inputs:
                visit(slots[slot], Use(i, "R", Region(buffer=slot, size=1)))
            for slot in event.outputs:
                visit(slots[slot], Use(i, "W", Region(buffer=slot, size=1)))
    return tuple(issues)
