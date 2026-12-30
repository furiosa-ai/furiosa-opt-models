"""Folded VISA statement block IR and per-engine dependency graph composer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field
from itertools import count

from ..ir.visa.program import Phi, ProgBranch, ProgCmd, ProgFor, ProgStmt
from ..ir.work import Engine
from .visa_fold_sim import EngineWindow, FoldSpan

__all__ = ["Composer", "ExitDef", "FoldBlock", "FoldCtrl", "FoldStmt", "ReadUse"]

ANCHOR = FoldSpan(None, 0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class ReadUse:
    """External tensor read by `engine`, completing at `(done_lo, done_hi)` inside the block."""

    var: int
    engine: Engine | None
    done_lo: float
    done_hi: float


@dataclass(frozen=True, slots=True)
class ExitDef:
    """Escaping variable bound to inner `slot`, produced by `engine`."""

    var: int
    slot: int
    engine: Engine | None
    position: int = 0


@dataclass(frozen=True, slots=True)
class FoldBlock:
    """O(1) summary of a folded loop or a fluid-simulated flat segment."""

    windows: tuple[tuple[Engine, EngineWindow], ...]
    reads: tuple[ReadUse, ...]
    muts: tuple[tuple[int, tuple[Engine, ...]], ...]
    aliases: tuple[tuple[int, tuple[int, ...]], ...]
    defs: tuple[ExitDef, ...]


@dataclass(frozen=True, slots=True)
class FoldCtrl:
    """Control node wrapping folded statements (`trips == -1` for branch, `>= 0` for small loop)."""

    trips: int
    body: tuple[FoldStmt, ...]
    phis: tuple[Phi, ...]
    side: int = 0


FoldStmt = ProgStmt | FoldBlock | FoldCtrl


@dataclass(slots=True)
class Composer:
    """Composes `FoldStmt` trees into a `FoldGraph` with per-engine RAW/WAR and read-done timing."""

    takes_then: Callable[[ProgBranch], bool]
    stmt_ends: PyMapping[int, tuple[float, float]] = field(
        default_factory=dict[int, tuple[float, float]]
    )
    nodes: list[FoldSpan] = field(default_factory=list)
    edges: dict[tuple[int, int], None] = field(default_factory=dict)
    delayed: list[tuple[int, int, float, float]] = field(default_factory=list)
    bound: dict[int, tuple[int, ...]] = field(default_factory=dict)
    writers: dict[int, tuple[int, ...]] = field(default_factory=lambda: defaultdict(tuple))
    readers: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))
    slot_eng: dict[int, Engine | None] = field(default_factory=dict)
    ext_vars: dict[int, int] = field(default_factory=dict)
    read_nodes: dict[tuple[int, Engine | None], list[int]] = field(
        default_factory=lambda: defaultdict(list)
    )
    read_done: dict[tuple[int, Engine | None], tuple[float, float]] = field(default_factory=dict)
    mut_engs: dict[int, dict[Engine, None]] = field(default_factory=lambda: defaultdict(dict))
    fresh: count[int] = field(default_factory=count)

    def slots(self, tensors: Iterable[int]) -> tuple[int, ...]:
        for v in tensors:
            if v not in self.bound:
                self.bound[v] = (sid := next(self.fresh),)
                self.ext_vars[sid] = v
        return tuple(dict.fromkeys(s for v in tensors for s in self.bound[v]))

    def bind(self, phis: tuple[Phi, ...], side: int) -> None:
        merged: dict[int, dict[int, None]] = defaultdict(dict)
        for p in phis:
            merged[p[0]].update(dict.fromkeys(self.slots((p[side],))))
        self.bound.update((lhs, tuple(sids)) for lhs, sids in merged.items())

    def touch(
        self,
        sids: Iterable[int],
        eng: Engine | None,
        done: tuple[float, float],
        nodes: tuple[int, ...],
    ) -> None:
        for sid in sids:
            if (v := self.ext_vars.get(sid)) is None:
                continue
            key = (v, eng)
            if nodes:
                self.read_nodes[key].extend(nodes)
            p = self.read_done.get(key, (0.0, 0.0))
            self.read_done[key] = (max(p[0], done[0]), max(p[1], done[1]))

    def emit_block(self, blk: FoldBlock) -> None:
        win_by_eng, eng_node = dict(blk.windows), dict[Engine, int]()
        for eng, w in blk.windows:
            eng_node[eng] = len(self.nodes)
            lo, hi = max(0.0, w.end_lo - w.offset_lo), max(0.0, w.end_hi - w.offset_hi)
            self.nodes.append(FoldSpan(eng, lo, hi, w.busy, w.hbm_read, w.hbm_write))
        all_nodes = tuple(eng_node.values()) or (len(self.nodes),)
        if not eng_node:
            self.nodes.append(ANCHOR)
        elif len(eng_node) > 1:
            f_eng = min(blk.windows, key=lambda p: p[1].offset_lo)[0]
            fi, fw = eng_node[f_eng], win_by_eng[f_eng]
            for eng, w in blk.windows:
                dl, dh = max(0.0, w.offset_lo - fw.offset_lo), max(0.0, w.offset_hi - fw.offset_hi)
                if dl > 0.0 or dh > 0.0:
                    self.delayed.append((fi, eng_node[eng], dl, dh))
        # Snapshot prior writers/readers first so read+mutate on one slot adds no self-edge.
        r_sids = [self.slots((ru.var,)) for ru in blk.reads]
        w_sids = [self.slots((var,)) for var, _ in blk.muts]
        touched = {s for ids in (*r_sids, *w_sids) for s in ids}
        prior_w = {s: self.writers[s] for s in touched}
        prior_rw = {s: (*self.writers[s], *self.readers[s]) for s in touched}
        for ru, sids in zip(blk.reads, r_sids, strict=True):
            r_eng = ru.engine
            dsts = (eng_node[r_eng],) if r_eng is not None and r_eng in eng_node else all_nodes
            rel = dsts
            if r_eng is not None and r_eng in win_by_eng:
                w = win_by_eng[r_eng]
                if ru.done_lo < w.end_lo - 1e-6 or ru.done_hi < w.end_hi - 1e-6:
                    rel_i = len(self.nodes)
                    self.nodes.append(ANCHOR)
                    dl, dh = max(0.0, ru.done_lo - w.offset_lo), max(0.0, ru.done_hi - w.offset_hi)
                    self.delayed.append((dsts[0], rel_i, dl, dh))
                    rel = (rel_i,)
            self.touch(sids, r_eng, (0.0, 0.0), rel)
            for sid in sids:
                self.edges.update(((src, dst), None) for src in prior_w[sid] for dst in dsts)
                self.readers[sid].update(rel)
        for (_, engs), sids in zip(blk.muts, w_sids, strict=True):
            dsts = tuple(eng_node[e] for e in engs if e in eng_node) or all_nodes
            for sid in sids:
                if (v := self.ext_vars.get(sid)) is not None:
                    self.mut_engs[v].update(dict.fromkeys(engs or tuple(eng_node)))
                self.edges.update(((src, dst), None) for src in prior_rw[sid] for dst in dsts)
                self.writers[sid], self.readers[sid] = dsts, set()
                self.slot_eng[sid] = engs[0] if len(engs) == 1 else None
        self.bind_exits(blk, eng_node)

    def advance(self, loop: FoldCtrl) -> None:
        """Raise the simultaneous body and back-edge assignment to the remaining trip count."""
        if not loop.phis:
            return
        step = Composer(self.takes_then)
        step.walk(loop.body)
        step.bind(loop.phis, 2)
        trips = loop.trips
        while trips > 0:
            block = step.to_block({}, ())
            if trips & 1:
                self.bind_exits(block, {})
            trips >>= 1
            if trips:
                step.bind_exits(block, {})

    def bind_exits(self, blk: FoldBlock, eng_node: PyMapping[Engine, int]) -> None:
        # A later run can reuse its own inputs as phi destinations, so commit all exits together.
        exits = {v: [self.slots((ref,)) for ref in refs] for v, refs in blk.aliases}
        inner_map: dict[int, int] = {}
        for ex in blk.defs:
            if ex.slot not in inner_map:
                inner_map[ex.slot] = (sid := next(self.fresh))
                ex_eng = ex.engine
                self.writers[sid] = (
                    (eng_node[ex_eng],) if ex_eng is not None and ex_eng in eng_node else ()
                )
                self.slot_eng[sid] = ex_eng
            exits.setdefault(ex.var, []).insert(ex.position, (inner_map[ex.slot],))
        for var, groups in exits.items():
            self.bound[var] = tuple(dict.fromkeys(s for group in groups for s in group))

    def walk(self, stmts: tuple[FoldStmt, ...]) -> None:
        for st in stmts:
            match st:
                case ProgCmd():
                    r_ids, w_ids = self.slots(st.uses), self.slots(st.mutates)
                    engs = tuple(dict.fromkeys(it.engine for it in st.items))
                    done = self.stmt_ends.get(st.stmt_id, (0.0, 0.0))
                    for eng in engs or (None,):
                        self.touch(r_ids, eng, done, ())
                    for sid in w_ids:
                        if (v := self.ext_vars.get(sid)) is not None:
                            self.mut_engs[v].update(dict.fromkeys(engs))
                        if engs:
                            self.slot_eng[sid] = engs[0]
                    fallback = (self.slot_eng[s] for s in (*r_ids, *w_ids) if s in self.slot_eng)
                    prod = engs[0] if engs else next(fallback, None)
                    for v in st.defs:
                        self.bound[v] = (sid := next(self.fresh),)
                        self.slot_eng[sid] = prod
                case FoldBlock():
                    self.emit_block(st)
                case ProgBranch(phis=phis):
                    t = self.takes_then(st)
                    self.walk(st.then_body if t else st.else_body)
                    self.bind(phis, 1 if t else 2)
                case FoldCtrl(trips=-1, body=b, phis=phis, side=side):
                    self.walk(b)
                    self.bind(phis, side)
                case FoldCtrl(trips=n, body=b, phis=phis) | ProgFor(trips=n, body=b, phis=phis):
                    self.bind(phis, 1)
                    prior_reads: dict[int, tuple[int, ...]] = {}
                    for _ in range(n):
                        self.walk(b)
                        for lhs, _, back in phis:
                            if lhs == back:
                                continue
                            cur = tuple(
                                dict.fromkeys(
                                    e for s in self.bound.get(lhs, ()) for e in self.readers[s]
                                )
                            )
                            writers = tuple(
                                dict.fromkeys(
                                    e for s in self.slots((back,)) for e in self.writers[s]
                                )
                            )
                            for r in (*prior_reads.get(lhs, ()), *cur):
                                for w in writers:
                                    if r < w:
                                        self.edges[(r, w)] = None
                            prior_reads[lhs] = cur
                        self.bind(phis, 2)

    def resolved_reads(
        self, ends: tuple[list[float], list[float]] | None
    ) -> dict[tuple[int, Engine | None], tuple[float, float]]:
        out = dict(self.read_done)
        if ends is not None:
            for key, idxs in self.read_nodes.items():
                p = out.get(key, (0.0, 0.0))
                out[key] = (
                    max(p[0], *(ends[0][i] for i in idxs)),
                    max(p[1], *(ends[1][i] for i in idxs)),
                )
        return out

    def to_block(self, wins: dict[Engine, EngineWindow], reads: tuple[ReadUse, ...]) -> FoldBlock:
        aliases, defs = list[tuple[int, tuple[int, ...]]](), list[ExitDef]()
        for var, sids in self.bound.items():
            if len(sids) == 1 and self.ext_vars.get(sids[0]) == var:
                continue
            if refs := tuple(self.ext_vars[s] for s in sids if s in self.ext_vars):
                aliases.append((var, refs))
            for i, sid in enumerate(sids):
                if sid not in self.ext_vars:
                    defs.append(ExitDef(var, sid, self.slot_eng.get(sid), i))
        muts = tuple((v, tuple(es)) for v, es in self.mut_engs.items())
        return FoldBlock(tuple(wins.items()), reads, muts, tuple(aliases), tuple(defs))
