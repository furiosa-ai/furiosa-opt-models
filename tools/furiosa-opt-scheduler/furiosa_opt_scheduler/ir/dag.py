"""Pure DAG poset algebra backed by networkx.DiGraph."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import networkx as nx

from .program import Op


@dataclass(frozen=True, slots=True)
class EdgeSpec:
    src_idx: int
    src_op: str
    src_port: int
    dst_idx: int
    dst_op: str
    dst_port: int
    vid: int


@dataclass(frozen=True, slots=True)
class DagPoset:
    graph: nx.DiGraph
    edges: tuple[EdgeSpec, ...]
    node_count: int

    @classmethod
    def from_ops(cls, ops: Sequence[Op]) -> DagPoset:
        g: nx.DiGraph = nx.DiGraph()
        g.add_nodes_from(range(len(ops)))
        prod = {vid: (i, o.name, p) for i, o in enumerate(ops) for p, vid in enumerate(o.outputs)}
        edges: list[EdgeSpec] = []
        for di, op in enumerate(ops):
            for dp, vid in enumerate(op.inputs):
                if (hit := prod.get(vid)) is not None and hit[0] != di:
                    g.add_edge(hit[0], di)
                    edges.append(EdgeSpec(hit[0], hit[1], hit[2], di, op.name, dp, vid))
        return cls(g, tuple(edges), len(ops))

    @classmethod
    def from_edges(cls, node_count: int, raw_edges: Iterable[tuple[int, int]]) -> DagPoset:
        g: nx.DiGraph = nx.DiGraph()
        g.add_nodes_from(range(node_count))
        g.add_edges_from(raw_edges)
        return cls(g, (), node_count)

    def has_cycle(self) -> bool:
        return not nx.is_directed_acyclic_graph(self.graph)

    def topological_order(self) -> tuple[int, ...]:
        return tuple(int(n) for n in nx.topological_sort(self.graph))

    def is_topological(self, order: Sequence[int]) -> bool:
        if len(order) != self.node_count or len(set(order)) != self.node_count:
            return False
        rk = {n: p for p, n in enumerate(order)}
        return all(rk[u] < rk[v] for u, v in self.graph.edges())

    def ancestors(self, node: int) -> frozenset[int]:
        return frozenset(int(x) for x in nx.ancestors(self.graph, node))

    def descendants(self, node: int) -> frozenset[int]:
        return frozenset(int(x) for x in nx.descendants(self.graph, node))

    def reachable(self, src: int, dst: int) -> bool:
        return src == dst or nx.has_path(self.graph, src, dst)

    def ancestor_map(self) -> tuple[frozenset[int], ...]:
        return tuple(self.ancestors(i) for i in range(self.node_count))

    def series_blocks(self, offset: int = 0) -> tuple[tuple[int, ...], ...]:
        n = self.node_count
        if n <= 1:
            return ((offset,),) if n == 1 else ()
        anc = self.ancestor_map()
        inc: nx.Graph = nx.Graph()
        inc.add_nodes_from(range(n))
        for u in range(n):
            for v in range(u + 1, n):
                if u not in anc[v] and v not in anc[u]:
                    inc.add_edge(u, v)
        comps = sorted(
            (tuple(sorted(int(x) for x in c)) for c in nx.connected_components(inc)),
            key=lambda c: c[0],
        )
        return tuple(tuple(offset + i for i in c) for c in comps)
