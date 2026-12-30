"""Projection of a `VisaProgram` under a concrete choice assignment into an `EventGraph`."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field, replace
from itertools import count

from ..ir import OpId, work
from ..ir.visa.control import Const, Var
from ..ir.visa.control_eval import eval_expr, format_unbound
from ..ir.visa.program import (
    Phi,
    ProgBranch,
    ProgCmd,
    ProgFor,
    ProgStmt,
    VisaProgram,
    resolve_program,
)
from ..ir.visa.program_tree import MissingParameter
from ..result import Err, Ok, Result
from ..structures.interval import DemandSpan, peak_load
from .events import Coord, Event, EventGraph

__all__ = [
    "bind_control", "build_event_graph", "check_acyclic",
    "needs_replay", "replay_size", "takes_then",
]  # fmt: skip


def takes_then(st: ProgBranch) -> bool:
    assert isinstance(st.condition, Const)
    return bool(st.condition.value)


def needs_replay(stmts: tuple[ProgStmt, ...], threshold: int) -> bool:
    engines: set[work.Engine] = set()
    carried = False

    def visit(body: tuple[ProgStmt, ...]) -> None:
        nonlocal carried
        for st in body:
            match st:
                case ProgCmd(items=items):
                    engines.update(item.engine for item in items)
                case ProgFor(trips=n):
                    if n:
                        carried |= n > threshold and bool(st.phis)
                        visit(st.body)
                case ProgBranch():
                    visit(st.then_body if takes_then(st) else st.else_body)

    visit(stmts)
    return carried or {work.Engine.MAIN, work.Engine.SUB} <= engines


def replay_size(stmts: tuple[ProgStmt, ...], threshold: int) -> int:
    def count_body(body: tuple[ProgStmt, ...]) -> int:
        nonlocal largest
        size = 0
        for stmt in body:
            match stmt:
                case ProgCmd(items=items):
                    size += max(1, len(items))
                case ProgFor(trips=n, body=inner):
                    largest = max(largest, n)
                    size += n * max(1, count_body(inner))
                case ProgBranch(then_body=yes, else_body=no):
                    size += count_body(yes if takes_then(stmt) else no)
        return size

    largest = 0
    expanded = count_body(stmts)
    # A zero-trip parent still separates fold segments when its body contains a long loop.
    return max(1, expanded) if largest > threshold else 0


def bind_control(
    stmts: tuple[ProgStmt, ...],
    runtime: PyMapping[int, int],
    names: PyMapping[int, str] | None = None,
) -> Result[tuple[ProgStmt, ...], str]:
    """Split loops into runs with identical control flow before steady-state extrapolation."""
    out: list[ProgStmt] = []
    for st in stmts:
        if isinstance(st, ProgFor) and st.extent is not None:
            if isinstance(counted := eval_expr(st.extent.expr, runtime), Err):
                detail = format_unbound(counted.error, names)
                return Err(f"loop variable {st.axis_var}: {detail}")
            if st.extent.limit is not None and not 0 <= counted.value <= st.extent.limit:
                return Err(f"loop variable {st.axis_var}: extent {counted.value} outside range")
            st = replace(st, trips=max(0, counted.value), extent=None)
        match st:
            case ProgCmd():
                out.append(st)
            case ProgBranch(then_body=yes, else_body=no, cond_var=var):
                expr = st.condition or (Var(var) if var is not None else None)
                if expr is None:
                    return Err("BindingError: missing or unsupported branch condition")
                if isinstance(result := eval_expr(expr, runtime), Err):
                    error = result.error
                    tensors = [src for v, src in st.parameters if v in error.missing]
                    reason = f"BindingError: branch {error.reason}"
                    if tensors:
                        return Err(MissingParameter(f"{reason}; parameter tensors {tensors}"))
                    return Err(reason)
                taken = bool(result.value)
                if isinstance(arm := bind_control(yes if taken else no, runtime, names), Err):
                    return arm
                if not arm.value and not st.phis:
                    continue
                out.append(
                    replace(
                        st,
                        condition=Const(int(taken)),
                        then_body=arm.value if taken else (),
                        else_body=() if taken else arm.value,
                    )
                )
            case ProgFor(trips=0):
                out.append(replace(st, body=()))
            case ProgFor(axis_var=axis, body=body, begin=begin, trips=n):
                if axis is None or not st.varies:
                    if isinstance(inner := bind_control(body, runtime, names), Err):
                        return inner
                    out.append(replace(st, body=inner.value))
                    continue
                run: ProgFor | None = None
                for i in range(begin, begin + n):
                    if isinstance(inner := bind_control(body, {**runtime, axis: i}, names), Err):
                        return inner
                    if run is not None and inner.value == run.body:
                        run = replace(run, trips=run.trips + 1)
                        out[-1] = run
                        continue
                    # A later run starts from the preceding exit phi, not the loop initializer.
                    phis = st.phis if run is None else tuple((v, v, r) for v, _, r in st.phis)
                    run = ProgFor(axis, 1, inner.value, phis, i)
                    out.append(run)
    return Ok(tuple(out))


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

    runtime: PyMapping[int, int]
    events: list[Event] = field(default_factory=list)
    edges: dict[tuple[int, int], None] = field(default_factory=dict)
    bound: dict[int, tuple[int, ...]] = field(default_factory=dict)
    storage: dict[int, Storage] = field(default_factory=lambda: defaultdict(Storage))
    fresh: count[int] = field(default_factory=count)
    clock: count[int] = field(default_factory=count)
    sinks: set[int] = field(default_factory=set)
    fence: tuple[int, ...] = ()
    boundary: int = 0
    issued: dict[int, tuple[int, ...]] = field(default_factory=dict)
    invalid: str | None = None

    def drain(self) -> None:
        self.fence = tuple(sorted(self.sinks))
        self.boundary = len(self.events)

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
        inputs, targets = self.slots(cmd.uses), self.slots(cmd.mutates)
        read = [self.storage[s] for s in inputs]
        written = [self.storage[s] for s in targets]
        before = dict.fromkeys(e for st in (*read, *written) for e in st.writers)
        before.update((e, None) for st in written for e in st.readers)
        start = len(self.events)
        made = tuple(range(start, start + len(cmd.items)))
        if cmd.waits is not None:
            before.clear()
            for wait in cmd.waits:
                if wait not in self.issued:
                    self.invalid = f"statement {cmd.stmt_id}: unknown wait target {wait}"
                before.update(dict.fromkeys(self.issued.get(wait, ())))
        self.issued[cmd.stmt_id] = made
        if made:
            if self.fence and not any(e >= self.boundary for e in before):
                before.update(dict.fromkeys(self.fence))
            self.sinks.difference_update(before)
            self.sinks.update(made)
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
        outputs = targets + self.slots(cmd.defs)
        for item in cmd.items:
            self.events.append(
                Event(OpId(cmd.stmt_id), coord, item, cmd.scopes, 0, cmd, inputs, outputs)
            )

    def walk(self, stmts: tuple[ProgStmt, ...], coord: Coord) -> None:
        for st in stmts:
            match st:
                case ProgCmd(sync=sync) if sync:
                    self.drain()
                case ProgCmd():
                    self.emit(st, coord)
                case ProgFor(axis_var=axis, trips=trips, body=body, phis=phis):
                    self.bind(phis, 1)
                    prior_reads: dict[int, tuple[int, ...]] = {}
                    for trip in range(st.begin, st.begin + trips):
                        self.walk(body, (*coord, (f"v{axis}", trip)))
                        for lhs, _, back in phis:
                            if lhs == back:
                                continue
                            cur = tuple(
                                e for s in self.bound.get(lhs, ()) for e in self.storage[s].readers
                            )
                            ws = tuple(
                                e for s in self.slots((back,)) for e in self.storage[s].writers
                            )
                            for r in (*prior_reads.get(lhs, ()), *cur):
                                for w in ws:
                                    if r < w:
                                        self.edges[(r, w)] = None
                                        self.sinks.discard(r)
                            prior_reads[lhs] = cur
                        self.bind(phis, 2)
                case ProgBranch(then_body=yes, else_body=no, phis=phis):
                    taken = takes_then(st)
                    arm = yes if taken else no
                    self.walk(arm, coord)
                    self.bind(phis, 1 if taken else 2)
                    if arm:
                        self.drain()

    def graph(self) -> EventGraph:
        lives = (DemandSpan(s.born, s.last + 1, s.size) for s in self.storage.values())
        return EventGraph(tuple(self.events), tuple(self.edges), work.Memory(dm=peak_load(lives)))


check_acyclic = EventGraph.check_acyclic


def build_event_graph(
    prog: VisaProgram, picks: PyMapping[str, bool], runtime: PyMapping[int, int] | None = None
) -> Result[EventGraph, str]:
    """Unrolls `prog` under `picks` and the reachable runtime bindings."""

    def unroll(body: tuple[ProgStmt, ...]) -> Result[EventGraph, str]:
        unroller = Unroller({**dict(prog.scalars), **(runtime or {})})
        if isinstance(bound := bind_control(body, unroller.runtime, dict(prog.scalar_names)), Err):
            return bound
        unroller.walk(bound.value, ())
        return Err(unroller.invalid) if unroller.invalid else check_acyclic(unroller.graph())

    return resolve_program(prog, picks).bind(unroll)
