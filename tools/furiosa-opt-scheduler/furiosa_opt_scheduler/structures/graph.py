"""Generic deterministic topological sort, reachability, and DAG longest path."""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TypeVar

__all__ = ["break_cycles", "longest_path", "reachable", "toposort"]

T = TypeVar("T", bound=Hashable)


def break_cycles(edges: Sequence[tuple[T, T]]) -> tuple[tuple[T, T], ...]:
    """Drops self-loops and DFS back-edges deterministically in input order to form a DAG."""
    adj: dict[T, list[T]] = {}
    order: list[T] = []
    seen_n: set[T] = set()
    dedup: list[tuple[T, T]] = []
    seen_e: set[tuple[T, T]] = set()
    for src, dst in edges:
        if src == dst or (src, dst) in seen_e:
            continue
        seen_e.add((src, dst))
        dedup.append((src, dst))
        adj.setdefault(src, []).append(dst)
        for node in (src, dst):
            if node not in seen_n:
                seen_n.add(node)
                order.append(node)
    state: dict[T, int] = {}
    bad: set[tuple[T, T]] = set()
    for root in order:
        if root in state:
            continue
        stack: list[tuple[T, int]] = [(root, 0)]
        state[root] = 1
        while stack:
            node, idx = stack[-1]
            nbrs = adj.get(node, ())
            if idx < len(nbrs):
                stack[-1] = (node, idx + 1)
                nxt = nbrs[idx]
                st = state.get(nxt, 0)
                if st == 0:
                    state[nxt] = 1
                    stack.append((nxt, 0))
                elif st == 1:
                    bad.add((node, nxt))
            else:
                state[node] = 2
                stack.pop()
    return tuple(e for e in dedup if e not in bad)


def toposort(nodes: Sequence[T], edges: Iterable[tuple[T, T]]) -> tuple[T, ...]:
    """Returns a deterministic topological order preserving input tie-break order."""
    unique = tuple(dict.fromkeys(nodes))
    if len(unique) <= 1:
        return unique
    order_idx = {node: idx for idx, node in enumerate(unique)}
    indeg: dict[T, int] = {node: 0 for node in unique}
    adj: dict[T, list[T]] = {node: [] for node in unique}
    seen_edges: set[tuple[T, T]] = set()
    for src, dst in edges:
        if src in order_idx and dst in order_idx and src != dst and (src, dst) not in seen_edges:
            seen_edges.add((src, dst))
            adj[src].append(dst)
            indeg[dst] += 1

    ready = [idx for idx, node in enumerate(unique) if indeg[node] == 0]
    ordered: list[T] = []
    while ready:
        cur = unique[heapq.heappop(ready)]
        ordered.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(ready, order_idx[nxt])
    if len(ordered) < len(unique):
        visited = set(ordered)
        ordered.extend(node for node in unique if node not in visited)
    return tuple(ordered)


def reachable(starts: Iterable[T], edges: Iterable[tuple[T, T]]) -> frozenset[T]:
    """Returns every node reachable from `starts` along directed `(source, target)` edges."""
    adj: dict[T, list[T]] = {}
    for src, dst in edges:
        adj.setdefault(src, []).append(dst)
    visited: set[T] = set(starts)
    frontier: deque[T] = deque(visited)
    while frontier:
        cur = frontier.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                frontier.append(nxt)
    return frozenset(visited)


def longest_path(
    nodes: Sequence[T],
    edges: Iterable[tuple[T, T]],
    weight: Callable[[T], float],
) -> float:
    """Computes the maximum weighted path sum over a directed acyclic graph."""
    unique = tuple(dict.fromkeys(nodes))
    if not unique:
        return 0.0
    edge_list = tuple(edges)
    order = toposort(unique, edge_list)
    node_set = set(unique)
    preds: dict[T, list[T]] = {node: [] for node in unique}
    for src, dst in edge_list:
        if src in node_set and dst in node_set and src != dst:
            preds[dst].append(src)
    dist: dict[T, float] = {}
    for node in order:
        pred_dists = [dist[src] for src in preds[node] if src in dist]
        dist[node] = weight(node) + (max(pred_dists) if pred_dists else 0.0)
    return max(dist.values(), default=0.0)
