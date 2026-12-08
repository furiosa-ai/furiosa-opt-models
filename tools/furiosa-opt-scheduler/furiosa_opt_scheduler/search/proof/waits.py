"""Basic-block/loop-scoped wait-elision dependency-reachability checker (TCB)."""

from __future__ import annotations

from collections.abc import Mapping
from graphlib import CycleError, TopologicalSorter
from typing import Any

from ...ir.rlir import RlirCommand, RlirGraph
from .cert import WaitStatus, WaitVerdict


def _extract_intervals(
    entries: tuple[Mapping[str, Any], ...],
) -> tuple[list[tuple[str, int, int, int]], bool]:
    """Extract (space, page, lo, hi) intervals; returns (intervals, valid)."""
    out: list[tuple[str, int, int, int]] = []
    for item in entries:
        if not isinstance(item, Mapping) or "space" not in item:
            return [], False
        sp = str(item["space"]).lower()
        if "range" in item:
            rng = item["range"]
            if not isinstance(rng, (list, tuple)) or len(rng) != 2:
                return [], False
            lo, hi = int(rng[0]), int(rng[1])
            if hi < lo:
                return [], False
            out.append((sp, -1, lo, hi))
        elif "pages" in item:
            pages = item["pages"]
            if not isinstance(pages, (list, tuple)):
                return [], False
            for p in pages:
                if not isinstance(p, (list, tuple)) or len(p) != 3:
                    return [], False
                pg, lo, hi = int(p[0]), int(p[1]), int(p[2])
                if hi < lo:
                    return [], False
                out.append((sp, pg, lo, hi))
        else:
            return [], False
    return out, True


def intervals_overlap(
    a: list[tuple[str, int, int, int]], b: list[tuple[str, int, int, int]]
) -> str | None:
    """Return overlapping interval description if any (space, page, [lo, hi)) overlaps."""
    for sp1, pg1, lo1, hi1 in a:
        for sp2, pg2, lo2, hi2 in b:
            if sp1 == sp2 and pg1 == pg2 and lo1 < hi2 and lo2 < hi1:
                return f"{sp1}:p{pg1}[{max(lo1, lo2)},{min(hi1, hi2)})"
    return None


def _block_scope(path: str) -> str:
    """Scope sequential happens-before edges strictly within the same basic block / loop body."""
    return path.rsplit("/", 1)[0] if "/" in path else "root"


def _is_data_cmd(cmd: RlirCommand) -> bool:
    return not (cmd.context.lower() == "control" and cmd.kind.lower() == "pages")


def verify_wait_elision(graph: RlirGraph) -> WaitVerdict:
    """Verify happens-before reachability over overlapping memory intervals (S5 invariant)."""
    # Check duplicate command paths first.
    seen_paths: dict[str, int] = {}
    for idx, cmd in enumerate(graph.commands):
        if cmd.path in seen_paths:
            return WaitVerdict(
                WaitStatus.INVALID_GRAPH, 0, (), (f"duplicate command path: {cmd.path!r}",)
            )
        seen_paths[cmd.path] = idx

    # S5 invariant: rlir-structure/v2 omits cross-engine wait targets -> cleanly INCOMPLETE.
    if graph.schema.startswith("rlir-structure/v2"):
        return WaitVerdict(
            WaitStatus.INCOMPLETE,
            0,
            (),
            ("rlir-structure/v2 omits cross-engine wait edges; use v3 for race proofs",),
        )

    n = len(graph.commands)
    reads: list[list[tuple[str, int, int, int]]] = []
    writes: list[list[tuple[str, int, int, int]]] = []
    for cmd in graph.commands:
        if _is_data_cmd(cmd) and not cmd.reads and not cmd.writes:
            return WaitVerdict(
                WaitStatus.INVALID_GRAPH,
                0,
                (),
                (f"command {cmd.path!r} missing directional reads/writes descriptors",),
            )
        r_iv, r_ok = _extract_intervals(cmd.reads)
        w_iv, w_ok = _extract_intervals(cmd.writes)
        if not r_ok or not w_ok:
            return WaitVerdict(
                WaitStatus.INVALID_GRAPH,
                0,
                (),
                (f"malformed reads/writes intervals on command {cmd.path!r}",),
            )
        reads.append(r_iv)
        writes.append(w_iv)

    # Build basic-block/loop-scoped DAG: sequential edges only within (scope, context).
    preds: dict[int, set[int]] = {i: set() for i in range(n)}
    last_in_block: dict[tuple[str, str], int] = {}
    for i, cmd in enumerate(graph.commands):
        key = (_block_scope(cmd.path), cmd.context)
        if key in last_in_block:
            preds[i].add(last_in_block[key])
        last_in_block[key] = i
        for dep_path in cmd.deps:
            if dep_path not in seen_paths:
                return WaitVerdict(
                    WaitStatus.INVALID_GRAPH,
                    0,
                    (),
                    (f"command {cmd.path!r} references unknown dep {dep_path!r}",),
                )
            preds[i].add(seen_paths[dep_path])

    try:
        order = list(TopologicalSorter(preds).static_order())
    except CycleError:
        return WaitVerdict(WaitStatus.INVALID_GRAPH, 0, (), ("cyclic wait dependency graph",))

    # Exact bitset reachability: anc[i] has bit j set iff j happens-before i.
    anc = [0] * n
    for node in order:
        mask = 1 << node
        for p in preds[node]:
            mask |= anc[p]
        anc[node] = mask

    checked = 0
    races: list[tuple[str, str, str]] = []
    for i in range(n):
        if not reads[i] and not writes[i]:
            continue
        for j in range(i + 1, n):
            if not writes[i] and not writes[j]:
                continue
            ov = (
                intervals_overlap(writes[i], writes[j])
                or intervals_overlap(writes[i], reads[j])
                or intervals_overlap(reads[i], writes[j])
            )
            if ov is None:
                continue
            checked += 1
            if not ((anc[j] >> i) & 1) and not ((anc[i] >> j) & 1):
                races.append((graph.commands[i].path, graph.commands[j].path, ov))

    if races:
        return WaitVerdict(
            WaitStatus.RACE,
            checked,
            tuple(races),
            (f"found {len(races)} unordered memory hazard(s)",),
        )
    return WaitVerdict(WaitStatus.SAFE, checked, (), ())
