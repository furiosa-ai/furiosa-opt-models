"""Dataflow, carry, loop-init, inner-barrier, phase, and VISA precedence law generators."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from ...ir.schedule import Each, Index, OpKind, Run, Step
from ...ir.visa import VisaIr
from . import law
from .branch import each_aliases, resolve_alias_ops, split_tuple
from .law import ShiftScope
from .loops import HoistKind, RunSite, carry_edges, max_extent
from .model import Envelope, OperationId, Parameters, TensorId

__all__ = ["InnerShiftGraph", "inner_shift_ops", "op_consumers", "precedence_laws"]


@dataclass(frozen=True, slots=True)
class InnerShiftGraph:
    """Dataflow and loop-extent context for computing inner-loop prefix-shift eligibility."""

    producers: Mapping[str, int]
    consumers: Sequence[Sequence[OperationId]]
    tids: Mapping[str, TensorId]
    resolve: Callable[[str], str]
    envelope: Envelope
    tiled_count: int
    count_bounds: Mapping[str, int]


def inner_shift_ops(
    sites: Sequence[RunSite], graph: InnerShiftGraph, max_depth: int = 8
) -> frozenset[int]:
    """Returns op indices eligible for inner-loop pipelining (roots and tiled prefix chains)."""

    def loop_locals(each: Each) -> tuple[frozenset[str], frozenset[str]]:
        def walk(body: tuple[Step, ...]) -> set[str]:
            found: set[str] = set()
            for step in body:
                if isinstance(step, Run):
                    found.add(step.bind)
                    found.update(step.all_outputs())
                elif isinstance(step, Each):
                    if step.bind:
                        found.add(step.bind)
                    found.update(walk(step.body))
                else:
                    found.update(walk(step.then_body))
                    found.update(walk(step.else_body))
            return found

        toks = each.carry.replace("(", " ").replace(")", " ").replace(",", " ").split()
        carry_set = frozenset(t for t in toks if t and t != "_")
        return frozenset(walk(each.body) | carry_set), carry_set

    scopes: dict[int, tuple[frozenset[str], frozenset[str]]] = {}

    def get_scope(lid: int, each: Each) -> tuple[frozenset[str], frozenset[str]]:
        if lid not in scopes:
            scopes[lid] = loop_locals(each)
        return scopes[lid]

    def base_ok(op_idx: int) -> bool:
        site = sites[op_idx]
        run, enc = site.run, site.enclosing
        if not enc or run.call in ("write_at", "write2_at"):
            return False
        inner = enc[-1]
        if len(enc) >= 2 and site.hoist_kind == HoistKind.INVARIANT:
            return False
        ext_in = all(graph.producers.get(graph.resolve(o.name)) is None for o in run.operands)
        if len(enc) < 2 and inner.tile is None and ext_in:
            return False
        res_toks = frozenset(split_tuple(inner.result))
        if (
            run not in inner.body or run.bind in res_toks or run.output in res_toks
            or run.op_kind in (OpKind.TILE_STORE, OpKind.CONTRACT)
        ):  # fmt: skip
            return False
        _, carry_toks = get_scope(site.enclosing_ids[-1], inner)
        if any(o.name in carry_toks for o in run.operands):
            return False
        out_cons = [
            int(c) for out in run.all_outputs() for c in graph.consumers[int(graph.tids[out])]
        ]
        inner_id = site.enclosing_ids[-1]
        if not out_cons or not all(inner_id in sites[c].enclosing_ids for c in out_cons):
            return False
        if inner.tile is not None and inner.tile > 0:
            ext = max_extent(inner, graph.envelope, graph.tiled_count, graph.count_bounds)
            return ext > inner.tile
        return graph.count_bounds.get(inner.count, graph.count_bounds.get(inner.axis, 2)) >= 2

    prefix: dict[int, int] = {}
    for depth in range(max_depth):
        for i in range(len(sites)):
            if i in prefix or not base_ok(i):
                continue
            site = sites[i]
            lid, inner = site.enclosing_ids[-1], site.enclosing[-1]
            loc, _ = get_scope(lid, inner)
            if depth == 0:
                if any(
                    isinstance(c, Index) and c.var == inner.var for c in site.run.position
                ) and not any(o.name in loc for o in site.run.operands):
                    prefix[i] = 0
            elif (
                inner.tile is not None and inner.tile > 0
                and any(o.name in loc for o in site.run.operands)
                and all(
                    o.name not in loc or (
                        (p := graph.producers.get(graph.resolve(o.name))) is not None
                        and p in prefix and sites[p].enclosing_ids[-1] == lid
                    ) for o in site.run.operands
                )
            ):  # fmt: skip
                prefix[i] = depth
    return frozenset(prefix)


def op_consumers(params: Parameters, op_idx: int) -> tuple[int, ...]:
    """Returns distinct consumer operation indices across every output of `op_idx`."""
    c = (int(x) for t in params.tensors if int(t.producer) == op_idx for x in t.consumers)
    return tuple(dict.fromkeys(c))


def precedence_laws(
    params: Parameters, sites: Sequence[RunSite], visa: VisaIr
) -> Iterator[law.Precedence]:
    """Yields dataflow, carry, loop-init, inner-barrier, phase, and acyclic VISA precedence laws."""
    ops, tensors, by_name = params.operations, params.tensors, dict[str, int]()
    for i, op in enumerate(ops):
        by_name.setdefault(op.named, i)
    by_bind = {site.run.bind: i for i, site in enumerate(sites)}
    seen: dict[tuple[int, int], int] = {}
    edges: list[tuple[str, int, int, int, ShiftScope]] = []
    adj: list[list[int]] = [[] for _ in ops]

    def edge_scope(src: int, dst: int) -> ShiftScope:
        if ops[src].inner_shift and not ops[dst].inner_shift:
            same = sites[src].enclosing_ids[-1] in sites[dst].enclosing_ids
            return ShiftScope.PRODUCER if same else ShiftScope.CONSUMER
        if ops[src].inner_shift and sites[src].enclosing_ids[-1] not in sites[dst].enclosing_ids:
            return ShiftScope.NONE
        if ops[dst].inner_shift and sites[dst].enclosing_ids[-1] not in sites[src].enclosing_ids:
            return ShiftScope.PRODUCER
        return ShiftScope.BOTH

    def reaches(start: int, target: int) -> bool:
        queue, visited = deque((start,)), {start}
        while queue:
            if (cur := queue.popleft()) == target:
                return True
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def add(tag: str, src: int, dst: int, dist: int = 0) -> None:
        if (idx := seen.get((src, dst))) is None:
            seen[(src, dst)] = len(edges)
            edges.append((tag, src, dst, dist, edge_scope(src, dst)))
            if dist == 0:
                adj[src].append(dst)
        elif dist < edges[idx][3] and (dist > 0 or (src != dst and not reaches(dst, src))):
            edges[idx] = (tag, src, dst, dist, edges[idx][4])
            if dist == 0:
                adj[src].append(dst)

    for dst, op in enumerate(ops):
        for use in op.inputs:
            t = tensors[int(use.tensor)]
            src = int(t.producer)
            if src >= 0 and (src != dst or t.recurrent):
                add("dep", src, dst, int(t.recurrent))
    for src, dst in carry_edges(sites, by_bind):
        add("carry", src, dst, 1)

    loops_by_id = {
        lid: e for st in sites for lid, e in zip(st.enclosing_ids, st.enclosing, strict=True)
    }
    by_out = {out: i for i, st in enumerate(sites) for out in st.run.all_outputs()}
    aliases = each_aliases(loops_by_id.values())
    for dst, st in enumerate(sites):
        for o in st.run.operands:
            if o.name in aliases:
                for src in resolve_alias_ops(o.name, aliases, by_bind, by_out):
                    if src != dst and not (
                        sites[src].enclosing_ids
                        and sites[src].enclosing_ids[-1] in st.enclosing_ids
                    ):
                        add("dep", src, dst)
    for lid, loop in loops_by_id.items():
        if not loop.init:
            continue
        carry_toks = frozenset(t for t in split_tuple(loop.carry) if t != "_")
        for tok in split_tuple(loop.init):
            for src in resolve_alias_ops(tok, aliases, by_bind, by_out):
                if lid in sites[src].enclosing_ids:
                    continue
                for dst, st in enumerate(sites):
                    if lid in st.enclosing_ids and any(
                        o.name in carry_toks for o in st.run.operands
                    ):
                        add("einit", src, dst)

    inner_lids = dict.fromkeys(
        sites[i].enclosing_ids[-1] for i, op in enumerate(ops) if op.inner_shift
    )
    for lid in inner_lids:
        members = tuple(m for m, st in enumerate(sites) if lid in st.enclosing_ids)
        ext_preds = tuple(dict.fromkeys(
            p for m in members for use in ops[m].inputs
            if (p := int(tensors[int(use.tensor)].producer)) >= 0
            and lid not in sites[p].enclosing_ids
        ))  # fmt: skip
        ext_cons = tuple(dict.fromkeys(
            after for m in members for after in op_consumers(params, m)
            if lid not in sites[after].enclosing_ids
        ))  # fmt: skip
        for m in members:
            if sites[m].hoist_kind != HoistKind.INVARIANT:
                for p in ext_preds:
                    add("ientry", p, m)
            for after in ext_cons:
                add("iexit", m, after)
    for dst, site in enumerate(sites):
        prev = by_bind.get(site.prev_end_bind) if site.prev_end_bind else None
        if prev is not None and prev != dst and not (
            site.tiled_id is None
            and all(int(tensors[int(u.tensor)].producer) < 0 for u in ops[dst].inputs)
        ):  # fmt: skip
            add("phase", prev, dst)
    prev_ends = {site.prev_end_bind for site in sites if site.prev_end_bind}
    for src, site in enumerate(sites):
        end_i = by_bind.get(site.loop_end_bind) if site.loop_end_bind in prev_ends else None
        if end_i is not None and src != end_i and not op_consumers(params, src):
            add("pclose", src, end_i)
    for edge in visa.graph.edges:
        src, dst = by_name.get(edge.source, -1), by_name.get(edge.target, -1)
        same_t = src >= 0 and dst >= 0 and src != dst and sites[src].tiled_id == sites[dst].tiled_id
        if same_t and not reaches(dst, src):
            add("edge", src, dst)
    for s in range(len(params.shapes)):
        for tag, src, dst, dist, scope in edges:
            yield law.Precedence(f"{tag}_{src}_{dst}_s{s}", src, dst, s, dist, scope)
