from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import NamedTuple

from ..cost.logical import Floor, compulsory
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
    searched: int = 0

    @property
    def floor(self) -> int:
        return self.block.cost if self.block else max(self.lower, self.searched)

    def extend(self, path: Path, live: Boundary, budget: int, price: Price) -> Path | None:
        if self.floor >= budget:
            return None
        if not self.block and budget > self.searched:
            self.block = price(self.region, self.split, budget)
            self.searched = budget
        if not self.block or self.block.cost >= budget:
            return None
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
        accesses = compulsory(plan)
        for split in splits(self.graph, self.point, plan):
            axis = next(iter(split), None)
            array = sum(
                arrays[o.id] * (1 if any(axis in tensors[n].axes for n in o.inputs) else plan.chips)
                for o in members
                if o.id in arrays
            )
            volume = sum(
                t.volume // (plan.chips if axis in t.axes else 1) for t in accesses.values()
            )
            traffic = volume * 1e6 / self.limits.machine.chip.hbm.peak
            if any(o.windows for o in members):
                traffic = (
                    sum(t.volume for t in accesses.values())
                    * 1e6
                    / (plan.chips * self.limits.machine.chip.hbm.peak)
                )
            links = sum(tensors[o.outputs[0]].volume for o in members if axis in o.reduce_axes)
            remote = links * (plan.chips - 1) / plan.chips
            link_rate = self.limits.machine.interconnect.rate
            link_fast = min(
                link_rate.nominal * (1 + link_rate.tolerance),
                self.limits.machine.interconnect.peak,
            )
            exchange = 2 * remote * 1e6 / link_fast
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

        lower = {full: 0}

        def refresh() -> None:
            for start in reversed(ordered[:-1]):
                lower[start] = min(
                    (e.floor + lower[end] for end, edges in outgoing[start].items() for e in edges),
                    default=incumbent,
                )

        refresh()
        root = State(empty, frozenset())
        paths = {root: Path(0, [], {})}
        winner: list[Block] = []
        state, path = root, paths[root]
        while state.cut != full:
            live_splits = {a for _, sp in state.live for a in sp.chip.axes()}
            options = ((end, edge) for end, edges in outgoing[state.cut].items() for edge in edges)
            for end, edge in sorted(
                options,
                key=lambda pair: (
                    len(pair[0] - state.cut) if self.point else 0,
                    pair[1].floor + lower[pair[0]],
                    bool(live_splits) and not (live_splits & pair[1].split.keys()),
                    pair[1].floor,
                ),
            ):
                step = edge.extend(path, state.live, incumbent - path.cost, price)
                if step and step.cost < incumbent:
                    state, path = advance(state, end, step), step
                    break
            else:
                break
        if state.cut == full:
            incumbent, winner = path.cost, path.blocks
            self.frontier.counts["seed_ps"] = incumbent
        refresh()

        pending: list[Pending] = []

        def enqueue(state: State, path: Path) -> None:
            for end, edges in outgoing[state.cut].items():
                for edge in edges:
                    bound = path.cost + edge.floor + lower[end]
                    if bound < incumbent:
                        heappush(pending, Pending(bound, state, path, end, edge))
                    else:
                        self.frontier.counts["cut_bound"] += 1

        enqueue(root, paths[root])
        while pending:
            item = heappop(pending)
            if item.bound >= incumbent:
                self.frontier.counts["cut_bound"] += 1 + len(pending)
                break
            state, path, end = item.state, item.path, item.end
            if paths[state] is not path:
                continue
            fresh = path.cost + item.edge.floor + lower[end]
            if fresh >= incumbent:
                self.frontier.counts["cut_bound"] += 1
                continue
            if fresh > item.bound:
                heappush(pending, Pending(fresh, state, path, end, item.edge))
                continue
            limit = incumbent - lower[end]
            before = item.edge.floor
            step = item.edge.extend(path, state.live, limit - path.cost, price)
            if item.edge.floor > before:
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
