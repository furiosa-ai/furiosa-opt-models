from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import NamedTuple

from ..cost.logical import Floor
from ..ir.graph import Graph, Order
from ..ir.plan import Factors, Kind, Plan, Undecided
from ..ir.work import MemorySpace as Mem
from .space.legality import Limits
from .space.projection import splits
from .space.sequence import Frontier
from .space.tiles import Block
from .space.topology import Region
from .space.transitions import Boundary, Path

__all__ = ["Partitions", "cuts"]
Cut = frozenset[str]
Price = Callable[[Region, Factors, int], Block | None]


def cuts(graph: Graph, order: Order) -> list[Cut]:
    writer = {n: o.id for o in order for n in o.outputs}
    states: set[Cut] = {frozenset()}
    for op in order:
        deps = {writer[n] for n in op.inputs if n in writer}
        states.update([s | {op.id} for s in states if deps <= s])
    for axis, updates in graph.carries.items():
        group = Region.members(order, axis, updates)
        states = {s for s in states if not s & group or group <= s}
    return sorted(states, key=lambda s: (len(s), sorted(s)))


class State(NamedTuple):
    cut: Cut
    live: Boundary


@dataclass(slots=True)
class Edge:
    region: Region
    split: Factors
    lower: int
    block: Block | None = None

    def extend(self, path: Path, live: Boundary, budget: int, price: Price) -> Path | None:
        if self.lower >= budget:
            return None
        if not self.block:
            self.block = price(self.region, self.split, budget)
            if not self.block:
                self.lower = budget
                return None
            self.lower = self.block.cost
        return path.connect(live, self.block, self.region.limits)


@dataclass(order=True, slots=True)
class Pending:
    bound: int
    state: State = field(compare=False)
    path: Path = field(compare=False)
    end: Cut = field(compare=False)
    edge: Edge = field(compare=False)


@dataclass(frozen=True, slots=True)
class Partitions:
    graph: Graph
    point: Factors
    limits: Limits
    frontier: Frontier

    def edges(self, source: Plan[Undecided], names: Cut) -> Iterator[Edge]:
        members = tuple(o for o in source.ops if o.id in names)
        region = Region.cut(self.graph, members, self.limits, self.point)
        if not region:
            return
        plan = region.plan
        tensors = {t.id: t for t in plan.tensors}
        arrays = {
            o.id: Floor.of(plan.model_copy(update={"ops": (o,)})).array_us
            for o in members
            if o.kind == Kind.CONTRACT
        }
        for split in splits(self.graph, self.point, plan):
            axis = next(iter(split), None)
            array = sum(
                arrays[o.id] * (1 if any(axis in tensors[n].axes for n in o.inputs) else plan.chips)
                for o in members
                if o.id in arrays
            )
            volume = sum(
                t.volume // (plan.chips if axis in t.axes else 1)
                for t in plan.tensors
                if t.memory == Mem.HBM
            )
            traffic = volume * 1e6 / self.limits.machine.chip.hbm.peak
            if any(o.kind in (Kind.TRANSFER, Kind.GATHER, Kind.VIEW) or o.windows for o in members):
                traffic = 0.0
            links = sum(tensors[o.outputs[0]].volume for o in members if axis in o.reduce_axes)
            remote = links * (plan.chips - 1) / plan.chips
            exchange = 2 * remote * 1e6 / self.limits.machine.interconnect.peak
            lower = 0 if any(t.space for t in plan.tensors) else max(array, traffic, exchange)
            yield Edge(region, split, int(lower * 1e6))

    def best(self, source: Plan[Undecided], incumbent: int, price: Price) -> list[Block]:
        ordered = cuts(self.graph, source.ops)
        empty, full = ordered[0], ordered[-1]
        future = {s: {n for o in source.ops if o.id not in s for n in o.inputs} for s in ordered}
        cache: dict[Cut, list[Edge]] = {}
        outgoing: dict[Cut, dict[Cut, list[Edge]]] = {s: {} for s in ordered}
        for start in ordered:
            for end in ordered:
                if start < end:
                    names = end - start
                    if names not in cache:
                        cache[names] = sorted(self.edges(source, names), key=lambda e: e.lower)
                    if cache[names]:
                        outgoing[start][end] = cache[names]

        def advance(state: State, end: Cut, path: Path) -> State:
            bound = {
                n: t.space
                for n, t in path.blocks[-1].tensors.items()
                if t.memory == Mem.HBM and t.space
            }
            current = dict(state.live)
            current.update(
                (n, bound[path.aliases.get(n, n)])
                for n in future[end]
                if path.aliases.get(n, n) in bound
            )
            return State(end, frozenset((n, v) for n, v in current.items() if n in future[end]))

        root = State(empty, frozenset())
        paths = {root: Path(0, [], {})}
        winner: list[Block] = []
        state, path = root, paths[root]
        while state.cut != full:
            options = ((end, edge) for end, edges in outgoing[state.cut].items() for edge in edges)
            for end, edge in sorted(options, key=lambda pair: pair[1].lower):
                step = edge.extend(path, state.live, incumbent - path.cost, price)
                if step and step.cost < incumbent:
                    state, path = advance(state, end, step), step
                    break
            else:
                break
        if state.cut == full:
            incumbent, winner = path.cost, path.blocks
            self.frontier.counts["seed_ps"] = incumbent

        lower = {full: 0}

        def refresh() -> None:
            for start in reversed(ordered[:-1]):
                lower[start] = min(
                    (e.lower + lower[end] for end, edges in outgoing[start].items() for e in edges),
                    default=incumbent,
                )

        refresh()
        pending: list[Pending] = []

        def enqueue(state: State, path: Path) -> None:
            for end, edges in outgoing[state.cut].items():
                for edge in edges:
                    bound = path.cost + edge.lower + lower[end]
                    if bound < incumbent:
                        heappush(pending, Pending(bound, state, path, end, edge))
                    else:
                        self.frontier.counts["cut_bound"] += 1

        enqueue(root, paths[root])
        while pending:
            item = heappop(pending)
            if item.bound >= incumbent:
                break
            state, path, end = item.state, item.path, item.end
            if paths[state] is not path:
                continue
            limit = incumbent - lower[end]
            bound = path.cost + item.edge.lower + lower[end]
            if bound > item.bound:
                heappush(pending, Pending(bound, state, path, end, item.edge))
                continue
            fresh = not item.edge.block
            step = item.edge.extend(path, state.live, limit - path.cost, price)
            if fresh:
                refresh()
            if not step or step.cost >= limit:
                continue
            target = advance(state, end, step)
            if target in paths and paths[target].cost <= step.cost:
                self.frontier.counts["cut_dominated"] += 1
                continue
            paths[target] = step
            if end == full:
                incumbent, winner = step.cost, step.blocks
            else:
                enqueue(target, step)
        return winner
