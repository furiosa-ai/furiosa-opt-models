"""O(1) bottom-up steady-state loop folding over resolved `VisaProgram` statement trees."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..ir.visa.program import ProgBranch, ProgCmd, ProgFor, ProgStmt, VisaProgram
from ..ir.visa.walk import WalkState
from ..ir.work import Engine
from ..machine import Compiler, Interval, Machine
from ..result import Err, Ok, Result
from .fabric import simulate_fluid
from .visa_events import build_event_graph
from .visa_fold_graph import Composer, FoldBlock, FoldCtrl, FoldStmt, ReadUse
from .visa_fold_sim import EngineWindow, FoldGraph, FoldSpan, simulate_folded

__all__ = ["FoldGraph", "FoldSpan", "FoldedCost", "price_resolved_stmts", "simulate_folded"]

FOLD_THRESHOLD = 3
FlatOut = tuple[Interval, dict[Engine, EngineWindow], dict[int, tuple[float, float]], int]
ReadMap = dict[tuple[int, Engine | None], tuple[float, float]]


@dataclass(frozen=True, slots=True)
class FoldedCost:
    """Makespan interval, per-engine midpoint busy microseconds, and peak DM bytes."""

    total: Interval
    busy: tuple[tuple[Engine, float], ...]
    dm_bytes: int

    def utilization(self) -> tuple[tuple[Engine, float], ...]:
        """Returns each engine's busy fraction of the midpoint makespan."""
        makespan = self.total.midpoint.microseconds or 1.0
        return tuple((engine, us / makespan) for engine, us in self.busy)


@dataclass(slots=True)
class Folder:
    """Bottom-up steady-state loop folder bound to `(Machine, Compiler, runtime)`."""

    machine: Machine
    compiler: Compiler
    runtime: PyMapping[int, bool]

    def weight(self, stmts: tuple[ProgStmt, ...]) -> int:
        return sum(
            sum(map(WalkState.item_weight, st.items))
            if isinstance(st, ProgCmd)
            else st.trips * self.weight(st.body)
            if isinstance(st, ProgFor)
            else max(self.weight(st.then_body), self.weight(st.else_body))
            for st in stmts
        )

    def takes_then(self, st: ProgBranch) -> bool:
        if st.cond_var is not None and st.cond_var in self.runtime:
            return self.runtime[st.cond_var]
        return self.weight(st.then_body) >= self.weight(st.else_body)

    def has_large(self, stmts: tuple[ProgStmt, ...]) -> bool:
        for st in stmts:
            if isinstance(st, ProgFor) and (st.trips > FOLD_THRESHOLD or self.has_large(st.body)):
                return True
            if isinstance(st, ProgBranch):
                arm = st.then_body if self.takes_then(st) else st.else_body
                if self.has_large(arm):
                    return True
        return False

    def cap_trips(self, stmts: tuple[ProgStmt, ...], depth: int = 0) -> tuple[ProgStmt, ...]:
        lim = FOLD_THRESHOLD if depth < 5 else 1
        out: list[ProgStmt] = []
        for st in stmts:
            if isinstance(st, ProgFor):
                body = self.cap_trips(st.body, depth + 1)
                out.append(ProgFor(st.axis_var, min(st.trips, lim), body, st.phis))
            elif isinstance(st, ProgBranch):
                yes = self.cap_trips(st.then_body, depth)
                no = self.cap_trips(st.else_body, depth)
                out.append(ProgBranch(None, st.cond_var, yes, no, st.phis))
            else:
                out.append(st)
        return tuple(out)

    def run_flat(self, stmts: tuple[ProgStmt, ...]) -> Result[FlatOut, str]:
        prog = VisaProgram("", self.machine.chips, (), stmts)
        if isinstance(built := build_event_graph(prog, {}, self.runtime), Err):
            return built
        sync = self.compiler.extra_sync.interval
        if isinstance(sim := simulate_fluid(built.value, self.machine, sync, self.compiler), Err):
            return Err(sim.error.reason)
        spans, total, _ = sim.value
        wins, st_ends = dict[Engine, EngineWindow](), dict[int, tuple[float, float]]()
        for sp in spans:
            sl, el = sp.start.lower.microseconds, sp.end.lower.microseconds
            sh, eh = sp.start.upper.microseconds, sp.end.upper.microseconds
            w = EngineWindow(sl, el, sh, eh, (sp.end.midpoint - sp.start.midpoint).microseconds)
            wins[sp.engine] = w if sp.engine not in wins else wins[sp.engine].merge(w)
            if sp.op_id is not None:
                sid = int(sp.op_id)
                prev = st_ends.get(sid, (0.0, 0.0))
                st_ends[sid] = (max(prev[0], el), max(prev[1], eh))
        return Ok((total, wins, st_ends, built.value.memory.dm))

    def fold_loop(self, loop: ProgFor) -> Result[FoldBlock, str]:
        flat_body = not self.has_large(loop.body)
        if flat_body:
            raw_body: tuple[FoldStmt, ...] = loop.body
        else:
            if isinstance(fb := self.fold_stmts(loop.body), Err):
                return fb
            raw_body = fb.value

        def eval_k(
            k: int,
        ) -> Result[tuple[Interval, dict[Engine, EngineWindow], ReadMap, Composer], str]:
            if flat_body:
                probe = (ProgFor(loop.axis_var, k, loop.body, loop.phis),)
                if isinstance(ran := self.run_flat(probe), Err):
                    return ran
                tot, wins, st_ends, _ = ran.value
                comp = Composer(self.takes_then, st_ends)
                comp.bind(loop.phis, 1)
                for _ in range(k):
                    comp.walk(raw_body)
                    comp.bind(loop.phis, 2)
                return Ok((tot, wins, comp.resolved_reads(None), comp))
            comp = Composer(self.takes_then)
            comp.bind(loop.phis, 1)
            for _ in range(k):
                comp.walk(raw_body)
                comp.bind(loop.phis, 2)
            g = FoldGraph(tuple(comp.nodes), tuple(comp.edges), tuple(comp.delayed), 0)
            if isinstance(sim := simulate_folded(g), Err):
                return sim
            tot, wins, ends = sim.value
            return Ok((tot, wins, comp.resolved_reads(ends), comp))

        if isinstance(r2 := eval_k(2), Err):
            return r2
        if isinstance(r3 := eval_k(3), Err):
            return r3
        (t2, w2, rd2, _), (t3, w3, rd3, c3) = r2.value, r3.value
        dt_lo = max(0.0, t3.lower.microseconds - t2.lower.microseconds)
        dt_hi = max(0.0, t3.upper.microseconds - t2.upper.microseconds)
        e2_n, e3_n = loop.trips - 2, loop.trips - 3

        def extrap(v2: float, v3: float, dt: float) -> float:
            return v3 + e3_n * min(dt, max(0.0, v3 - v2))

        tot_lo = t2.lower.microseconds + e2_n * dt_lo
        tot_hi = t2.upper.microseconds + e2_n * dt_hi
        wins: dict[Engine, EngineWindow] = {}
        for eng, e3 in w3.items():
            w = w2.get(eng) or e3
            de_lo = min(dt_lo, max(0.0, e3.end_lo - w.end_lo))
            de_hi = min(dt_hi, max(0.0, e3.end_hi - w.end_hi))
            end_lo = min(tot_lo, e3.end_lo + e3_n * de_lo + max(0.0, 2.0 * de_lo - w.end_lo))
            end_hi = min(tot_hi, e3.end_hi + e3_n * de_hi + max(0.0, 2.0 * de_hi - w.end_hi))
            wins[eng] = EngineWindow(
                w.offset_lo,
                max(w.offset_lo, end_lo),
                w.offset_hi,
                max(w.offset_hi, end_hi),
                w.busy + e2_n * max(0.0, e3.busy - w.busy),
            )
        reads: list[ReadUse] = []
        for (var, eng), (r3l, r3h) in rd3.items():
            r2l, r2h = rd2.get((var, eng), (r3l, r3h))
            w_eng = wins.get(eng) if eng is not None else None
            cap_lo = w_eng.end_lo if w_eng is not None else math.inf
            cap_hi = w_eng.end_hi if w_eng is not None else math.inf
            lo = min(extrap(r2l, r3l, dt_lo), cap_lo)
            hi = min(extrap(r2h, r3h, dt_hi), cap_hi)
            reads.append(ReadUse(var, eng, lo, hi))
        return Ok(c3.to_block(wins, tuple(reads)))

    def fold_stmts(self, stmts: tuple[ProgStmt, ...]) -> Result[tuple[FoldStmt, ...], str]:
        out, flat_buf = list[FoldStmt](), list[ProgStmt]()

        def flush() -> Result[None, str]:
            if not flat_buf:
                return Ok(None)
            seg = tuple(flat_buf)
            flat_buf.clear()
            if isinstance(ran := self.run_flat(seg), Err):
                return ran
            _, wins, st_ends, _ = ran.value
            comp = Composer(self.takes_then, st_ends)
            comp.walk(seg)
            reads = tuple(
                ReadUse(v, e, lo, hi) for (v, e), (lo, hi) in comp.resolved_reads(None).items()
            )
            out.append(comp.to_block(wins, reads))
            return Ok(None)

        for st in stmts:
            if not self.has_large((st,)):
                flat_buf.append(st)
                continue
            if isinstance(fl := flush(), Err):
                return fl
            match st:
                case ProgFor(trips=t) if t > FOLD_THRESHOLD:
                    if isinstance(blk := self.fold_loop(st), Err):
                        return blk
                    out.append(blk.value)
                case ProgFor(trips=t, body=b, phis=phis):
                    if isinstance(fb := self.fold_stmts(b), Err):
                        return fb
                    out.append(FoldCtrl(t, fb.value, phis))
                case ProgBranch(phis=phis):
                    t = self.takes_then(st)
                    if isinstance(fa := self.fold_stmts(st.then_body if t else st.else_body), Err):
                        return fa
                    out.append(FoldCtrl(-1, fa.value, phis, 1 if t else 2))
                case ProgCmd():
                    flat_buf.append(st)
        return flush().map(lambda _: tuple(out))

    def price(self, stmts: tuple[ProgStmt, ...]) -> Result[FoldedCost, str]:
        if not self.has_large(stmts):
            return self.run_flat(stmts).map(
                lambda r: FoldedCost(
                    r[0], tuple((e, r[1][e].busy if e in r[1] else 0.0) for e in Engine), r[3]
                )
            )
        capped = VisaProgram("", self.machine.chips, (), self.cap_trips(stmts))
        if isinstance(dm_graph := build_event_graph(capped, {}, self.runtime), Err):
            return dm_graph
        if isinstance(folded := self.fold_stmts(stmts), Err):
            return folded
        comp = Composer(self.takes_then)
        comp.walk(folded.value)
        g = FoldGraph(
            tuple(comp.nodes), tuple(comp.edges), tuple(comp.delayed), dm_graph.value.memory.dm
        )
        return simulate_folded(g).map(
            lambda r: FoldedCost(
                r[0], tuple((e, r[1][e].busy if e in r[1] else 0.0) for e in Engine), g.dm_bytes
            )
        )


def price_resolved_stmts(
    stmts: tuple[ProgStmt, ...],
    machine: Machine,
    compiler: Compiler | None = None,
    runtime: PyMapping[int, bool] | None = None,
) -> Result[FoldedCost, str]:
    """Prices resolved VISA statements via O(1) bottom-up folding of loops with `trips > 3`."""
    return Folder(machine, compiler or Compiler(), runtime or {}).price(stmts)
