"""Integer-interned CutGroup lattice and EngineClock abstract states for TCB bounds."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ...cost.clock import ALL_ENGINES, EngineClock
from ...cost.timeline import TimelineStep
from ...ir.program import ShapeKey, ShapeTemplate
from ...machine.spec import Machine
from ..space import translayout
from ..space.cuts import CutCandidate, ParetoFrontier

ENG_IDX = {e: i for i, e in enumerate(ALL_ENGINES)}


class EngineBridgeAlt(NamedTuple):
    eng_idx: int
    us: float


class CompiledStep(NamedTuple):
    eng_idx: int
    us: float
    deps: tuple[int, ...]
    ports: tuple[int, ...]


class GroupMember(NamedTuple):
    steps: tuple[CompiledStep, ...]
    output_steps: tuple[int, ...]


class PortBound(NamedTuple):
    ready_us: float
    work: EngineClock
    release: EngineClock
    end: EngineClock


@dataclass(slots=True)
class CutGroup:
    in_ids: tuple[int, ...]
    out_ids: tuple[int, ...]
    topo: str
    in_cuts: tuple[ShapeTemplate, ...]
    out_cuts: tuple[ShapeTemplate, ...]
    out_pages: tuple[int, ...]
    out_spaces: tuple[str, ...]
    members: list[GroupMember]


@dataclass(frozen=True, slots=True)
class BoundState:
    clock: EngineClock
    ready: dict[int, dict[int, float]]
    loaded: dict[tuple[int, int], float]


def collapse_steps(steps: Sequence[TimelineStep]) -> tuple[EngineBridgeAlt, ...]:
    return tuple(EngineBridgeAlt(ENG_IDX[s.engine], max(0.0, s.us)) for s in steps)


def collapse_options(
    opts: Sequence[translayout.TranslayoutOption],
) -> tuple[EngineBridgeAlt, ...] | None:
    if not opts:
        return None
    if any(not o.steps for o in opts):
        return ()
    by_e: dict[int, float] = {}
    for o in opts:
        ei, dur = ENG_IDX[o.steps[0].engine], sum(max(0.0, s.us) for s in o.steps)
        if ei not in by_e or dur < by_e[ei]:
            by_e[ei] = dur
    return tuple(EngineBridgeAlt(ei, us) for ei, us in by_e.items())


class CutInterner:
    __slots__ = ("key_to_id", "templates", "topo_tags", "bridge_cache")

    def __init__(self) -> None:
        self.key_to_id: dict[ShapeKey, int] = {}
        self.templates: list[ShapeTemplate] = []
        self.topo_tags: list[tuple[object, ...]] = []
        self.bridge_cache: dict[int, dict[int, tuple[EngineBridgeAlt, ...] | None]] = {}

    def intern(self, tpl: ShapeTemplate) -> int:
        if (cid := self.key_to_id.get(key := tpl.canonical_key())) is not None:
            return cid
        cid = len(self.templates)
        self.key_to_id[key] = cid
        self.templates.append(tpl)
        self.topo_tags.append(translayout.topo_tag(tpl.cuts))
        return cid

    def bridge_alts(self, sid: int, did: int, m: Machine) -> tuple[EngineBridgeAlt, ...] | None:
        row = self.bridge_cache.get(sid)
        if row is not None and did in row:
            return row[did]
        alts = collapse_options(translayout.options(self.templates[sid], self.templates[did], m))
        self.bridge_cache.setdefault(sid, {})[did] = alts
        return alts


def build_groups(
    domains: Mapping[str, Sequence[CutCandidate]], m: Machine, it: CutInterner, ops: Iterable[str]
) -> dict[str, list[CutGroup]]:
    out: dict[str, list[CutGroup]] = {}
    for nm in sorted(set(ops)):
        grps: dict[tuple[tuple[int, ...], tuple[int, ...], str], CutGroup] = {}
        for c in domains.get(nm, ()):
            if c.trf_kib > m.trf_total_kib + 1e-6 or c.vrf_kib > m.vrf_kib + 1e-6:
                continue
            if c.sram_pages > m.sram_pages:
                continue
            ii = tuple(it.intern(ic) for ic in c.in_cuts)
            oi = tuple(it.intern(oc) for oc in c.out_cuts)
            gk = (ii, oi, c.topology)
            st = tuple(
                CompiledStep(
                    ENG_IDX[s.engine],
                    max(0.0, s.us),
                    tuple(d for d in s.deps if 0 <= d < i),
                    s.input_ports or (() if s.deps else (0,)),
                )
                for i, s in enumerate(c.steps)
            )
            if gk not in grps:
                pg = tuple(translayout.tensor_sram_pages(oc, m) for oc in c.out_cuts)
                sp = tuple(oc.space.value for oc in c.out_cuts)
                grps[gk] = CutGroup(ii, oi, c.topology, c.in_cuts, c.out_cuts, pg, sp, [])
            grps[gk].members.append(GroupMember(st, c.output_steps))
        for g in grps.values():
            if len(g.members) > 1:
                g.members = ParetoFrontier.filter_grouped(
                    g.members,
                    lambda u: (
                        tuple((s.eng_idx, s.deps, s.ports) for s in u.steps),
                        u.output_steps,
                    ),
                    lambda u: tuple(s.us for s in u.steps),
                )
        out[nm] = list(grps.values())
    return out


def cap_states(states: list[BoundState], live: set[int], cap: int) -> list[BoundState]:
    live_ord = sorted(live)

    def dom(s1: BoundState, s2: BoundState) -> bool:
        if not s1.clock.dominates(s2.clock):
            return False
        for v in live_ord:
            if not (m2 := s2.ready.get(v)):
                continue
            m1 = s1.ready.get(v)
            if not m1 or any((r := m1.get(c)) is None or r > r2 + 1e-9 for c, r2 in m2.items()):
                return False
        l1, l2 = s1.loaded, s2.loaded
        if any((v1 := l1.get(k)) is None or v1 > v2 + 1e-9 for k, v2 in l2.items()):
            return False
        return all(k in l2 or v1 <= 1e-9 for k, v1 in l1.items())

    def join(s1: BoundState, s2: BoundState) -> BoundState:
        rdy: dict[int, dict[int, float]] = {}
        for v in live_ord:
            m1, m2 = s1.ready.get(v), s2.ready.get(v)
            if m1 and m2:
                mg = dict(m1)
                for c, r2 in m2.items():
                    if c not in mg or r2 < mg[c]:
                        mg[c] = r2
                rdy[v] = mg
            elif m1 or m2:
                rdy[v] = dict(m1 or m2 or {})
        l1, l2 = s1.loaded, s2.loaded
        ld = (
            l1
            if l1 is l2
            else {
                k: min(l1[k], l2[k]) if k in l1 and k in l2 else 0.0
                for k in sorted(set(l1) | set(l2))
            }
        )
        return BoundState(s1.clock.join_min(s2.clock), rdy, ld)

    states.sort(key=lambda s: (s.clock.makespan, s.clock.total, s.clock.values()))
    kept: list[BoundState] = []
    for st in states:
        if not any(dom(k, st) for k in kept):
            kept.append(st)
    while len(kept) > cap:
        st_i = min(cap // 2, len(kept) - 2)
        bi = min(
            range(st_i, len(kept) - 1),
            key=lambda i: (
                kept[i].clock.l1_distance(kept[i + 1].clock)
                + 4.0 * abs(kept[i].clock.makespan - kept[i + 1].clock.makespan)
            ),
        )
        kept[bi] = join(kept[bi], kept[bi + 1])
        kept.pop(bi + 1)
    return kept


def eval_internal_port(
    r_vid: Mapping[int, float], did: int, ta: tuple[float, ...], m: Machine, it: CutInterner
) -> PortBound | None:
    bp, ok = float("inf"), False
    ew, er, ee = [float("inf")] * 5, [float("inf")] * 5, [float("inf")] * 5
    for sk, rt in r_vid.items():
        if (alts := it.bridge_alts(sk, did, m)) is None:
            continue
        ok = True
        if not alts:
            bp, ew, ee = min(bp, rt), [0.0] * 5, [0.0] * 5
        elif len(alts) == 1:
            ei, us = alts[0].eng_idx, alts[0].us
            rd = ta[ei] if ta[ei] > rt else rt
            dep = rd + us
            bp = dep if dep < bp else bp
            for e in range(5):
                if e == ei and us > 0.0:
                    ew[e], er[e], ee[e] = min(ew[e], us), min(er[e], rd), min(ee[e], dep)
                else:
                    ew[e], ee[e] = 0.0, min(ee[e], 0.0)
        else:
            ew, ee = [0.0] * 5, [0.0] * 5
            for alt in alts:
                bp = min(bp, max(ta[alt.eng_idx], rt) + alt.us)
    return PortBound(bp, EngineClock(*ew), EngineClock(*er), EngineClock(*ee)) if ok else None


def run_member(
    base: Sequence[float],
    pr: Mapping[int, float],
    mem: GroupMember,
    eout: Sequence[tuple[int, tuple[EngineBridgeAlt, ...]]],
    wc: list[float],
    rc: list[float],
    ec: list[float],
) -> tuple[list[float], list[float]]:
    cur = [base[0], base[1], base[2], base[3], base[4]]
    ends: list[float] = []
    ends_append, pr_get = ends.append, pr.get
    for cs in mem.steps:
        ei = cs.eng_idx
        rd = cur[ei]
        for d in cs.deps:
            if (ed := ends[d]) > rd:
                rd = ed
        for p in cs.ports:
            if (pv := pr_get(p)) is not None and pv > rd:
                rd = pv
        us = cs.us
        cur[ei] = end = rd + us
        ends_append(end)
        if us > 0.0:
            wc[ei] += us
            if rd < rc[ei]:
                rc[ei] = rd
            if end > ec[ei]:
                ec[ei] = end
    if eout:
        ost, has_s = mem.output_steps, bool(mem.steps)
        for oi, bsteps in eout:
            dep = ends[ost[oi]] if has_s else 0.0
            for alt in bsteps:
                ei, us = alt.eng_idx, alt.us
                rd = cur[ei] if cur[ei] > dep else dep
                cur[ei] = dep = rd + us
                if us > 0.0:
                    wc[ei] += us
                    if rd < rc[ei]:
                        rc[ei] = rd
                    if dep > ec[ei]:
                        ec[ei] = dep
    return cur, ends
