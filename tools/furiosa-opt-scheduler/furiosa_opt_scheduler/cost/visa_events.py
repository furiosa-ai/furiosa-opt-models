"""Projection of a `VisaProgram` under a concrete choice assignment into an `EventGraph`."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from itertools import count

from ..ir import work
from ..ir.schedule.values import OpId
from ..ir.visa.program import (
    Phi,
    ProgBranch,
    ProgCmd,
    ProgFor,
    ProgStmt,
    VisaProgram,
    resolve_program,
)
from ..ir.visa.walk import WalkState
from ..result import Err, Ok, Result
from ..structures.interval import DemandSpan, peak_load
from .events import Coord, Event, EventGraph

__all__ = ["build_event_graph", "check_acyclic"]


def weight(stmts: tuple[ProgStmt, ...]) -> int:
    """Sums unrolled work, taking the heavier arm of every runtime branch."""
    total = 0
    for st in stmts:
        match st:
            case ProgCmd(items=items):
                total += sum(map(WalkState.item_weight, items))
            case ProgFor(trips=trips, body=body):
                total += trips * weight(body)
            case ProgBranch(then_body=yes, else_body=no):
                total += max(weight(yes), weight(no))
    return total


@dataclass(slots=True)
class Storage:
    """One buffer instance: its last writers, the readers since, and its live command span."""

    writers: tuple[int, ...] = ()
    readers: dict[int, None] = field(default_factory=dict)
    size: int = 0
    born: int = 0
    last: int = 0


@dataclass(slots=True)
class Unroller:
    """Executes a resolved tree in program order, binding each tensor to its storage."""

    runtime: PyMapping[int, bool]
    events: list[Event] = field(default_factory=list)
    edges: dict[tuple[int, int], None] = field(default_factory=dict)
    bound: dict[int, tuple[int, ...]] = field(default_factory=dict)
    storage: dict[int, Storage] = field(default_factory=lambda: defaultdict(Storage))
    fresh: count[int] = field(default_factory=count)
    clock: count[int] = field(default_factory=count)
    heavier: dict[int, bool] = field(default_factory=dict)

    def slots(self, tensors: Iterable[int]) -> tuple[int, ...]:
        """Returns the storage of `tensors`, giving a parameter its own on first use."""
        for v in tensors:
            if v not in self.bound:
                self.bound[v] = (next(self.fresh),)
        return tuple(dict.fromkeys(s for v in tensors for s in self.bound[v]))

    def bind(self, phis: tuple[Phi, ...], side: int) -> None:
        """Assigns every phi result at once from operand `side` as bound before the merge."""
        merged: dict[int, dict[int, None]] = defaultdict(dict)
        for p in phis:
            merged[p[0]].update(dict.fromkeys(self.slots((p[side],))))
        self.bound.update((lhs, tuple(slots)) for lhs, slots in merged.items())

    def emit(self, cmd: ProgCmd, coord: Coord) -> None:
        """Appends the command's events after the writers it reads and the accesses it replaces."""
        now = next(self.clock)
        read = [self.storage[s] for s in self.slots(cmd.uses)]
        written = [self.storage[s] for s in self.slots(cmd.mutates)]
        before = dict.fromkeys(e for st in (*read, *written) for e in st.writers)
        before.update((e, None) for st in written for e in st.readers)
        start = len(self.events)
        self.events.extend(Event(OpId(cmd.stmt_id), coord, item) for item in cmd.items)
        made = tuple(range(start, len(self.events)))
        self.edges.update(((src, dst), None) for src in before for dst in made)
        # A command without work forwards its predecessors, so order through it is kept.
        done = made or tuple(before)
        for st in (*read, *written):
            st.last = now
        for st in read:
            st.readers.update(dict.fromkeys(done))
        for st in written:
            st.writers, st.readers = done, {}
        for v in cmd.defs:
            self.bound[v] = (slot := next(self.fresh),)
            self.storage[slot] = Storage(done, size=cmd.dm_bytes, born=now, last=now)

    def takes_then(self, st: ProgBranch) -> bool:
        """Returns the caller's arm for the condition scalar, else whether then is the heavier."""
        if st.cond_var is not None and st.cond_var in self.runtime:
            return self.runtime[st.cond_var]
        if id(st) not in self.heavier:
            self.heavier[id(st)] = weight(st.then_body) >= weight(st.else_body)
        return self.heavier[id(st)]

    def walk(self, stmts: tuple[ProgStmt, ...], coord: Coord) -> None:
        for st in stmts:
            match st:
                case ProgCmd():
                    self.emit(st, coord)
                case ProgFor(axis_var=axis, trips=trips, body=body, phis=phis):
                    self.bind(phis, 1)
                    for trip in range(trips):
                        self.walk(body, (*coord, (f"v{axis}", trip)))
                        self.bind(phis, 2)
                case ProgBranch(then_body=yes, else_body=no, phis=phis):
                    taken = self.takes_then(st)
                    self.walk(yes if taken else no, coord)
                    self.bind(phis, 1 if taken else 2)

    def graph(self) -> EventGraph:
        lives = (DemandSpan(s.born, s.last + 1, s.size) for s in self.storage.values())
        return EventGraph(tuple(self.events), tuple(self.edges), work.Memory(dm=peak_load(lives)))


def check_acyclic(graph: EventGraph) -> Result[EventGraph, str]:
    """Returns `graph` unchanged, or an error when its edges contain a cycle."""
    order = TopologicalSorter[int]()
    for src, dst in graph.edges:
        order.add(dst, src)
    try:
        order.prepare()
    except CycleError:
        return Err("cycle in EventGraph")
    return Ok(graph)


def build_event_graph(
    prog: VisaProgram, picks: PyMapping[str, bool], runtime: PyMapping[int, bool] | None = None
) -> Result[EventGraph, str]:
    """Unrolls `prog` under `picks`; an unlisted runtime branch takes its heavier arm."""

    def unroll(body: tuple[ProgStmt, ...]) -> Result[EventGraph, str]:
        unroller = Unroller(runtime or {})
        unroller.walk(body, ())
        return check_acyclic(unroller.graph())

    return resolve_program(prog, picks).bind(unroll)
