"""Basic-block/loop-scoped wait-elision reachability checker backed by DagPoset (TCB)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from ...ir.dag import DagPoset
from ...ir.rlir import RlirGraph
from .cert import WaitStatus, WaitVerdict


class MemInterval(NamedTuple):
    space: str
    page: int
    lo: int
    hi: int


def extract_intervals(entries: tuple[Mapping[str, Any], ...]) -> list[MemInterval] | None:
    out: list[MemInterval] = []
    for item in entries:
        if not isinstance(item, Mapping) or "space" not in item:
            return None
        sp = str(item["space"]).lower()
        if "range" in item:
            r = item["range"]
            if not isinstance(r, (list, tuple)) or len(r) != 2 or int(r[1]) < int(r[0]):
                return None
            out.append(MemInterval(sp, -1, int(r[0]), int(r[1])))
        elif "pages" in item and isinstance(item["pages"], (list, tuple)):
            for p in item["pages"]:
                if not isinstance(p, (list, tuple)) or len(p) != 3 or int(p[2]) < int(p[1]):
                    return None
                out.append(MemInterval(sp, int(p[0]), int(p[1]), int(p[2])))
        else:
            return None
    return out


def intervals_overlap(
    a: Sequence[MemInterval | tuple[str, int, int, int]],
    b: Sequence[MemInterval | tuple[str, int, int, int]],
) -> str | None:
    for s1, p1, l1, h1 in a:
        for s2, p2, l2, h2 in b:
            if s1 == s2 and p1 == p2 and l1 < h2 and l2 < h1:
                return f"{s1}:p{p1}[{max(l1, l2)},{min(h1, h2)})"
    return None


def verify_wait_elision(graph: RlirGraph) -> WaitVerdict:
    def bad(msg: str) -> WaitVerdict:
        return WaitVerdict(WaitStatus.INVALID_GRAPH, 0, (), (msg,))

    seen: dict[str, int] = {}
    for idx, cmd in enumerate(graph.commands):
        if cmd.path in seen:
            return bad(f"duplicate command path: {cmd.path!r}")
        seen[cmd.path] = idx
    if graph.schema.startswith("rlir-structure/v2"):
        return WaitVerdict(
            WaitStatus.INCOMPLETE,
            0,
            (),
            ("rlir-structure/v2 omits cross-engine wait edges; use v3 for race proofs",),
        )
    reads, writes = [], []
    for cmd in graph.commands:
        if (
            not (cmd.context.lower() == "control" and cmd.kind.lower() == "pages")
            and not cmd.reads
            and not cmd.writes
        ):
            return bad(f"command {cmd.path!r} missing directional reads/writes descriptors")
        r_iv, w_iv = extract_intervals(cmd.reads), extract_intervals(cmd.writes)
        if r_iv is None or w_iv is None:
            return bad(f"malformed reads/writes intervals on command {cmd.path!r}")
        reads.append(r_iv)
        writes.append(w_iv)
    edges, last_in = [], {}
    for i, cmd in enumerate(graph.commands):
        key = (cmd.path.rsplit("/", 1)[0] if "/" in cmd.path else "root", cmd.context)
        if key in last_in:
            edges.append((last_in[key], i))
        last_in[key] = i
        for dep in cmd.deps:
            if dep not in seen:
                return bad(f"command {cmd.path!r} references unknown dep {dep!r}")
            edges.append((seen[dep], i))
    dag = DagPoset.from_edges(len(graph.commands), edges)
    if dag.has_cycle():
        return bad("cyclic wait dependency graph")
    anc, checked, races = dag.ancestor_map(), 0, []
    for i in range(len(graph.commands)):
        if not reads[i] and not writes[i]:
            continue
        for j in range(i + 1, len(graph.commands)):
            if not writes[i] and not writes[j]:
                continue
            ov = (
                intervals_overlap(writes[i], writes[j])
                or intervals_overlap(writes[i], reads[j])
                or intervals_overlap(reads[i], writes[j])
            )
            if ov is not None:
                checked += 1
                if i not in anc[j] and j not in anc[i]:
                    races.append((graph.commands[i].path, graph.commands[j].path, ov))
    if races:
        return WaitVerdict(
            WaitStatus.RACE,
            checked,
            tuple(races),
            (f"found {len(races)} unordered memory hazard(s)",),
        )
    return WaitVerdict(WaitStatus.SAFE, checked, (), ())
