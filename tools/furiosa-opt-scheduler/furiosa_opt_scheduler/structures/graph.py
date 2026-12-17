"""Generic deterministic topological sort, reachability, and DAG longest path via `rustworkx`."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TypeVar

import rustworkx as rx
from rustworkx.visit import DFSVisitor

__all__ = ["break_cycles", "longest_path", "reachability", "reachable", "toposort"]

T = TypeVar("T", bound=Hashable)


def break_cycles(edges: Sequence[tuple[T, T]]) -> tuple[tuple[T, T], ...]:
    """Drops self-loops and DFS back-edges deterministically in input order to form a DAG."""
    order: list[T] = []
    idx_of: dict[T, int] = {}
    dedup: list[tuple[T, T]] = []
    seen_e: set[tuple[T, T]] = set()
    for src, dst in edges:
        if src == dst or (src, dst) in seen_e:
            continue
        seen_e.add((src, dst))
        dedup.append((src, dst))
        for node in (src, dst):
            if node not in idx_of:
                idx_of[node] = len(order)
                order.append(node)
    if not dedup:
        return ()
    graph: rx.PyDiGraph[T, None] = rx.PyDiGraph(multigraph=False)
    graph.add_nodes_from(order)
    # petgraph prepends outgoing edges; reversed insertion preserves forward neighbor order.
    for src, dst in reversed(dedup):
        graph.add_edge(idx_of[src], idx_of[dst], None)
    bad: set[tuple[T, T]] = set()

    class BackEdgeVisitor(DFSVisitor[None]):
        def back_edge(self, e: tuple[int, int, None]) -> None:
            bad.add((order[e[0]], order[e[1]]))

    rx.digraph_dfs_search(graph, None, BackEdgeVisitor())
    return tuple(e for e in dedup if e not in bad)


def toposort(nodes: Sequence[T], edges: Iterable[tuple[T, T]]) -> tuple[T, ...]:
    """Returns a deterministic topological order preserving input tie-break order."""
    unique = tuple(dict.fromkeys(nodes))
    if len(unique) <= 1:
        return unique
    order_idx = {node: idx for idx, node in enumerate(unique)}
    graph: rx.PyDiGraph[int, None] = rx.PyDiGraph(multigraph=False)
    graph.add_nodes_from(range(len(unique)))
    for src, dst in edges:
        if src in order_idx and dst in order_idx and src != dst:
            graph.add_edge(order_idx[src], order_idx[dst], None)

    width = len(str(len(unique) - 1))
    ordered_idx = rx.lexicographical_topological_sort(graph, key=lambda i: f"{i:0{width}d}")
    if len(ordered_idx) == len(unique):
        return tuple(unique[i] for i in ordered_idx)
    visited = set(ordered_idx)
    return tuple(unique[i] for i in ordered_idx) + tuple(
        node for idx, node in enumerate(unique) if idx not in visited
    )


def reachable(starts: Iterable[T], edges: Iterable[tuple[T, T]]) -> frozenset[T]:
    """Returns every node reachable from `starts` along directed `(source, target)` edges."""
    start_nodes = tuple(dict.fromkeys(starts))
    if not start_nodes:
        return frozenset()
    graph: rx.PyDiGraph[T, None] = rx.PyDiGraph(multigraph=False)
    idx_of: dict[T, int] = {}

    def intern(node: T) -> int:
        if (idx := idx_of.get(node)) is None:
            idx = graph.add_node(node)
            idx_of[node] = idx
        return idx

    start_idx = [intern(node) for node in start_nodes]
    for src, dst in edges:
        graph.add_edge(intern(src), intern(dst), None)
    layers = rx.digraph_bfs_layers(graph, start_idx)
    return frozenset(graph[idx] for layer in layers for idx in layer)


def reachability(edges: Iterable[tuple[T, T]]) -> dict[T, frozenset[T]]:
    """Returns `{source: reachable_set}` for every edge source over a single `PyDiGraph`."""
    graph: rx.PyDiGraph[T, None] = rx.PyDiGraph(multigraph=False)
    idx_of: dict[T, int] = {}
    sources: list[T] = []
    seen_src: set[T] = set()

    def intern(node: T) -> int:
        if (idx := idx_of.get(node)) is None:
            idx = graph.add_node(node)
            idx_of[node] = idx
        return idx

    for src, dst in edges:
        if src not in seen_src:
            seen_src.add(src)
            sources.append(src)
        graph.add_edge(intern(src), intern(dst), None)
    return {
        src: frozenset((src, *(graph[idx] for idx in rx.descendants(graph, idx_of[src]))))
        for src in sources
    }


def longest_path(
    nodes: Sequence[T],
    edges: Iterable[tuple[T, T]],
    weight: Callable[[T], float],
) -> float:
    """Computes the maximum weighted path sum over a directed acyclic graph."""
    unique = tuple(dict.fromkeys(nodes))
    if not unique:
        return 0.0
    weights = [weight(node) for node in unique]
    order_idx = {node: idx for idx, node in enumerate(unique)}
    edge_pairs = tuple(
        dict.fromkeys(
            (order_idx[src], order_idx[dst])
            for src, dst in edges
            if src in order_idx and dst in order_idx and src != dst
        )
    )
    if min(weights) >= 0.0:
        graph: rx.PyDiGraph[int, float] = rx.PyDiGraph(multigraph=False)
        source = graph.add_node(-1)
        node_ids = [graph.add_node(i) for i in range(len(unique))]
        for i, nid in enumerate(node_ids):
            graph.add_edge(source, nid, weights[i])
        for u, v in edge_pairs:
            graph.add_edge(node_ids[u], node_ids[v], weights[v])
        try:
            return float(rx.dag_weighted_longest_path_length(graph, lambda _u, _v, w: w))
        except rx.DAGHasCycle:
            pass
    order = toposort(unique, ((unique[u], unique[v]) for u, v in edge_pairs))
    preds: dict[T, list[T]] = {node: [] for node in unique}
    for u, v in edge_pairs:
        preds[unique[v]].append(unique[u])
    dist: dict[T, float] = {}
    for node in order:
        pred_dists = [dist[src] for src in preds[node] if src in dist]
        dist[node] = weights[order_idx[node]] + (max(pred_dists) if pred_dists else 0.0)
    return max(dist.values(), default=0.0)
