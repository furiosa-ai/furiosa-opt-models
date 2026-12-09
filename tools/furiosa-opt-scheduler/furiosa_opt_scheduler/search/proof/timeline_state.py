"""Abstract-state lattice and cut-group compilation for TCB timeline lower bounds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...cost.timeline import TimelineStep
from ...ir.program import Engine, ShapeTemplate
from ...machine.spec import Machine
from ..space import bridge as br
from ..space.cuts import CutCandidate

ENG_IDX = {Engine.MAIN: 0, Engine.DMA: 1, Engine.SUB: 2, Engine.COLLECTIVE: 3, Engine.SYNC: 4}

CutKey = tuple[object, ...]
StepSpec = tuple[int, float, tuple[int, ...], tuple[int, ...]]
BridgeSteps = tuple[tuple[int, float], ...]
ReadyMap = dict[int, dict[CutKey, tuple[float, ShapeTemplate]]]
LoadedMap = dict[tuple[int, CutKey], float]
AbsState = tuple[tuple[float, ...], ReadyMap, LoadedMap]
Member = tuple[tuple[StepSpec, ...], tuple[int, ...]]


@dataclass(slots=True)
class CutGroup:
    in_k: tuple[CutKey, ...]
    out_k: tuple[CutKey, ...]
    topo: str
    in_c: tuple[ShapeTemplate, ...]
    out_c: tuple[ShapeTemplate, ...]
    out_pg: tuple[int, ...]
    out_sp: tuple[str, ...]
    members: list[Member]


def compile_bridge(steps: Sequence[TimelineStep]) -> BridgeSteps:
    return tuple((ENG_IDX[s.engine], max(0.0, s.us)) for s in steps)


def run_bridge(t: list[float], dep: float, steps: BridgeSteps) -> float:
    for ei, us in steps:
        dep = (t[ei] if t[ei] > dep else dep) + us
        t[ei] = dep
    return dep


def _reduce_members(members: list[Member]) -> list[Member]:
    by_shape: dict[
        tuple[tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...], tuple[int, ...]],
        list[tuple[float, ...]],
    ] = {}
    for st_comp, out_steps in members:
        skel = tuple((ei, deps, ports) for ei, _, deps, ports in st_comp)
        by_shape.setdefault((skel, out_steps), []).append(tuple(us for _, us, _, _ in st_comp))
    out: list[Member] = []
    for (skel, out_steps), vecs in by_shape.items():
        vecs.sort(key=lambda v: (sum(v), v))
        kept: list[tuple[float, ...]] = []
        for v in vecs:
            if not any(all(k[i] <= v[i] + 1e-12 for i in range(len(v))) for k in kept):
                kept.append(v)
        out.extend(
            (tuple((ei, v[i], d, p) for i, (ei, d, p) in enumerate(skel)), out_steps) for v in kept
        )
    return out


def build_groups(
    domains: Mapping[str, Sequence[CutCandidate]], machine: Machine
) -> dict[str, list[CutGroup]]:
    out: dict[str, list[CutGroup]] = {}
    for oname, cs in domains.items():
        grps: dict[tuple[tuple[CutKey, ...], tuple[CutKey, ...], str], CutGroup] = {}
        for c in cs:
            if (
                c.trf_kib > machine.trf_total_kib + 1e-6
                or c.vrf_kib > machine.vrf_kib + 1e-6
                or c.sram_pages > machine.sram_pages
            ):
                continue
            in_k = tuple(ic.canonical_key() for ic in c.in_cuts)
            out_k = tuple(oc.canonical_key() for oc in c.out_cuts)
            gk = (in_k, out_k, c.topology)
            st = tuple(
                (
                    ENG_IDX[s.engine],
                    max(0.0, s.us),
                    tuple(d for d in s.deps if 0 <= d < si),
                    s.input_ports if s.input_ports else (() if s.deps else (0,)),
                )
                for si, s in enumerate(c.steps)
            )
            if gk not in grps:
                pg = tuple(br.tensor_sram_pages(oc, machine) for oc in c.out_cuts)
                sp = tuple(oc.space.value for oc in c.out_cuts)
                grps[gk] = CutGroup(in_k, out_k, c.topology, c.in_cuts, c.out_cuts, pg, sp, [])
            grps[gk].members.append((st, c.output_steps))
        for g in grps.values():
            g.members = _reduce_members(g.members)
        out[oname] = list(grps.values())
    return out


def join_loaded(l1: LoadedMap, l2: LoadedMap) -> LoadedMap:
    if l1 is l2:
        return l1
    return {k: min(l1[k], l2[k]) if k in l1 and k in l2 else 0.0 for k in set(l1) | set(l2)}


def _dominates(s1: AbsState, s2: AbsState, live: set[int]) -> bool:
    t1, r1, l1 = s1
    t2, r2, l2 = s2
    if any(t1[e] > t2[e] + 1e-9 for e in range(5)):
        return False
    for v in live:
        m2 = r2.get(v)
        if not m2:
            continue
        m1 = r1.get(v)
        if not m1 or any(
            (p1 := m1.get(ck)) is None or p1[0] > rt2 + 1e-9 for ck, (rt2, _) in m2.items()
        ):
            return False
    return all((v1 := l1.get(k)) is not None and v1 <= v2 + 1e-9 for k, v2 in l2.items()) and all(
        k in l2 or v1 <= 1e-9 for k, v1 in l1.items()
    )


def _join_states(s1: AbsState, s2: AbsState, live: set[int]) -> AbsState:
    t1, r1, l1 = s1
    t2, r2, l2 = s2
    t = tuple(min(t1[e], t2[e]) for e in range(5))
    r: ReadyMap = {}
    for v in live:
        m1, m2 = r1.get(v), r2.get(v)
        if m1 and m2:
            merged = dict(m1)
            for ck, (rt2, sc2) in m2.items():
                if ck not in merged or rt2 < merged[ck][0]:
                    merged[ck] = (rt2, sc2)
            r[v] = merged
        elif m1 or m2:
            r[v] = dict(m1 or m2 or {})
    return (t, r, join_loaded(l1, l2))


def cap_states(states: list[AbsState], live: set[int], cap: int) -> list[AbsState]:
    states.sort(key=lambda s: (max(s[0]), sum(s[0])))
    kept: list[AbsState] = []
    for s in states:
        if not any(_dominates(k, s, live) for k in kept):
            kept.append(s)
    prot = cap // 2
    while len(kept) > cap:
        start = min(prot, len(kept) - 2)
        bi = min(
            range(start, len(kept) - 1),
            key=lambda i: (
                sum(abs(kept[i][0][e] - kept[i + 1][0][e]) for e in range(5))
                + 4.0 * abs(max(kept[i][0]) - max(kept[i + 1][0]))
            ),
        )
        kept[bi] = _join_states(kept[bi], kept[bi + 1], live)
        kept.pop(bi + 1)
    return kept
