"""Choice-arm selection for a `VisaProgram`, priced directly on its fluid event timeline.

- Every assignment is unrolled, checked against DM capacity, and simulated whole.
- Few choices are searched exhaustively; many use multi-start coordinate descent, not a proof.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field, replace
from itertools import product

from pydantic import TypeAdapter

from ..cost.fabric import simulate_fluid
from ..cost.timeline import TimelineSpan
from ..cost.visa_events import build_event_graph
from ..ir.visa.program import VisaProgram
from ..ir.work import Engine
from ..machine import Compiler, Interval, Machine
from ..result import Err, Ok, Result

__all__ = [
    "ChoiceMargin",
    "DirectDecision",
    "emit_rust_choices",
    "format_decision_json",
    "optimize_visa_program",
]

EXHAUSTIVE_CHOICES = 12
INFEASIBLE = "no feasible choice assignment within DM limit"

Picks = tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class ChoiceMargin:
    """Makespan of both arms with every other choice fixed; infinite when an arm exceeds DM."""

    name: str
    picked: bool
    true_us: float
    false_us: float
    margin_us: float


@dataclass(frozen=True, slots=True)
class DirectDecision:
    """Selected arms with their predicted cost; `engines` holds each engine's busy fraction."""

    function: str
    chips: int
    picks: tuple[tuple[str, bool], ...]
    total: Interval
    dm_bytes: int
    dm_limit: int
    evaluated: int
    exhaustive: bool
    margins: tuple[ChoiceMargin, ...]
    engines: tuple[tuple[Engine, float], ...] = ()


@dataclass(frozen=True, slots=True)
class Score:
    """One priced assignment; `total` is absent when `excess` bytes do not fit in DM."""

    picks: Picks
    dm_bytes: int
    excess: int
    total: Interval | None = None
    engines: tuple[tuple[Engine, float], ...] = ()

    def finish(self, spans: tuple[TimelineSpan, ...], total: Interval) -> Score:
        """Adds the makespan and each engine's occupied share of it."""
        busy = dict.fromkeys(Engine, 0.0)
        for span in spans:
            busy[span.engine] += (span.end.midpoint - span.start.midpoint).microseconds
        makespan = total.midpoint.microseconds or 1.0
        return replace(
            self, total=total, engines=tuple((e, us / makespan) for e, us in busy.items())
        )

    @property
    def cost_us(self) -> float:
        return math.inf if self.total is None else self.total.midpoint.microseconds

    @property
    def rank(self) -> tuple[int, float, int, Picks]:
        """Total order: feasible first, then faster, then smaller, then false arms."""
        return self.excess, self.cost_us, self.dm_bytes, self.picks


def flip(picks: Picks, at: int) -> Picks:
    return (*picks[:at], not picks[at], *picks[at + 1 :])


@dataclass(frozen=True, slots=True)
class Pricer:
    """Prices assignments of one program, each at most once."""

    prog: VisaProgram
    machine: Machine
    compiler: Compiler
    runtime: PyMapping[int, bool]
    seen: dict[Picks, Score] = field(default_factory=dict)

    @property
    def exhaustive(self) -> bool:
        return len(self.prog.choices) <= EXHAUSTIVE_CHOICES

    def score(self, picks: Picks) -> Result[Score, str]:
        if picks in self.seen:
            return Ok(self.seen[picks])
        named = dict(zip(self.prog.choices, picks, strict=True))
        if isinstance(built := build_event_graph(self.prog, named, self.runtime), Err):
            return built
        dm = built.value.memory.dm
        got = Score(picks, dm, max(0, dm - self.compiler.dm_limit(self.machine)))
        if got.excess == 0:
            sync = self.compiler.extra_sync.interval
            run = simulate_fluid(built.value, self.machine, sync, self.compiler)
            if isinstance(run, Err):
                return Err(run.error.reason)
            got = got.finish(*run.value[:2])
        self.seen[picks] = got
        return Ok(got)

    def best(self, candidates: Iterable[Picks]) -> Result[Score, str]:
        """Returns the lowest-ranked candidate, or the first pricing failure."""
        scores: list[Score] = []
        for picks in candidates:
            if isinstance(got := self.score(picks), Err):
                return got
            scores.append(got.value)
        return Ok(min(scores, key=lambda s: s.rank))

    def descend(self, start: Picks) -> Result[Score, str]:
        """Settles one choice at a time until no single flip improves the rank."""
        here, before = start, None
        while here != before:
            before = here
            for at in range(len(here)):
                if isinstance(got := self.best((here, flip(here, at))), Err):
                    return got
                here = got.value.picks
        return self.score(here)

    def starts(self) -> Iterator[Picks]:
        """Yields index-bit patterns and complements; any two choices see all four arm pairs."""
        count = len(self.prog.choices)
        for bit in range(count.bit_length() + 1):
            picks = tuple(bool(i >> bit & 1) for i in range(count))
            yield picks
            yield tuple(not p for p in picks)

    def search(self) -> Result[Score, str]:
        """Finds the best assignment exhaustively, or the best local optimum over all starts."""
        if self.exhaustive:
            return self.best(product((False, True), repeat=len(self.prog.choices)))
        ends: list[Picks] = []
        for start in self.starts():
            if isinstance(got := self.descend(start), Err):
                return got
            ends.append(got.value.picks)
        return self.best(ends)

    def margins(self, win: Score) -> Result[tuple[ChoiceMargin, ...], str]:
        """Prices the other arm of every choice around `win`."""
        out: list[ChoiceMargin] = []
        for at, (name, picked) in enumerate(zip(self.prog.choices, win.picks, strict=True)):
            if isinstance(other := self.score(flip(win.picks, at)), Err):
                return other
            ours, theirs = win.cost_us, other.value.cost_us
            true_us, false_us = (ours, theirs) if picked else (theirs, ours)
            out.append(ChoiceMargin(name, picked, true_us, false_us, abs(true_us - false_us)))
        return Ok(tuple(out))


def const_name(choice: str) -> str:
    return "".join(c if c.isascii() and c.isalnum() else "_" for c in choice).upper()


def optimize_visa_program(
    prog: VisaProgram,
    machine: Machine,
    compiler: Compiler | None = None,
    runtime: PyMapping[int, bool] | None = None,
) -> Result[DirectDecision, str]:
    """Selects the fastest assignment that fits in DM; `runtime` fixes launch-time branches."""
    if prog.chips != machine.chips:
        return Err(f"program is lowered for {prog.chips} chips, machine has {machine.chips}")
    owners: dict[str, str] = {}
    for choice in prog.choices:
        const = const_name(choice)
        if not const.strip("_") or const[0].isdigit():
            return Err(f"choice {choice!r} has no valid Rust constant name")
        if const in owners:
            return Err(f"choices {owners[const]!r} and {choice!r} share Rust constant {const}")
        owners[const] = choice
    comp = compiler or Compiler()
    pricer = Pricer(prog, machine, comp, runtime or {})
    if isinstance(found := pricer.search(), Err):
        return found
    win = found.value
    if win.total is None:
        searched = "" if pricer.exhaustive else f" among {len(pricer.seen)} searched"
        return Err(INFEASIBLE + searched)
    if isinstance(margins := pricer.margins(win), Err):
        return margins
    return Ok(
        DirectDecision(
            function=prog.function,
            chips=machine.chips,
            picks=tuple(zip(prog.choices, win.picks, strict=True)),
            total=win.total,
            dm_bytes=win.dm_bytes,
            dm_limit=comp.dm_limit(machine),
            evaluated=len(pricer.seen),
            exhaustive=pricer.exhaustive,
            margins=margins.value,
            engines=win.engines,
        )
    )


def emit_rust_choices(decision: DirectDecision) -> str:
    """Emits a Rust module with one `bool` constant per choice; `true` is the then arm."""
    consts = [f"pub const {const_name(n)}: bool = {str(p).lower()};\n" for n, p in decision.picks]
    return "".join(("//! Selected schedule choices.\n", *(["\n"] if consts else []), *consts))


def format_decision_json(decision: DirectDecision) -> str:
    """Serializes `decision` field by field; an infinite time becomes `null`."""
    return TypeAdapter(DirectDecision).dump_json(decision, indent=2).decode() + "\n"
