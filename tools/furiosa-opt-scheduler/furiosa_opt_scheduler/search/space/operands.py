"""Slice coordinates that the operands of one local command share."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from itertools import combinations

from ...ir import mapping as mp
from ...ir.plan import Kind, Op, Undecided
from ...ir.work import MemorySpace
from .legality import Limits, Placement

__all__ = ["Digit", "Operands", "Shard", "joins", "operand"]


@dataclass(frozen=True, slots=True)
class Digit:
    """Slice index positions `start..stop` that select one coordinate of `axis`."""

    axis: str
    stride: int
    start: int
    stop: int

    def matches(self, other: Digit) -> bool:
        return self.axis == other.axis and self.stride * other.start == other.stride * self.start

    def agrees(self, other: Digit) -> bool:
        if self.start < other.stop and other.start < self.stop:
            return self.matches(other)
        return self.separates(other)

    def separates(self, other: Digit) -> bool:
        """One coordinate at two positions would leave most slices without a match."""
        return (
            self.axis != other.axis
            or self.stride * self.stop <= other.stride * self.start
            or other.stride * other.stop <= self.stride * other.start
        )

    def within(self, other: Digit) -> bool:
        return other.start <= self.start and self.stop <= other.stop and self.matches(other)


@dataclass(frozen=True, slots=True)
class Shard:
    """Cluster and slice coordinates of one resident tensor."""

    cluster: tuple[Digit, ...]
    slice: tuple[Digit, ...]
    clusters: int
    slices: int

    @classmethod
    def of(cls, p: Placement) -> Shard:
        axes = p.tensor.axes

        def digits(level: mp.Mapping) -> Iterable[Digit]:
            start = 1
            for f in reversed(mp.merge_factors(mp.to_factors(level, axes) or ())):
                if f.kind is mp.FactorKind.AXIS:
                    yield Digit(f.axis, f.stride, start, start * f.extent)
                start *= f.extent

        cluster, slices = p.space.cluster, p.space.slice
        return cls(
            tuple(digits(cluster)),
            tuple(digits(slices)),
            cluster.allocated(axes),
            slices.allocated(axes),
        )

    def reaches(self, other: Shard) -> bool:
        return all(d.stop <= self.clusters for d in other.cluster) and all(
            d.stop <= self.slices for d in other.slice
        )

    def aligns(self, other: Shard) -> bool:
        """Whether each slice can pair every coordinate that both tensors assign to it."""
        return (
            self.reaches(other)
            and other.reaches(self)
            and all(a.agrees(b) for a in self.cluster for b in other.cluster)
            and all(a.agrees(b) for a in self.slice for b in other.slice)
            and all(a.separates(b) for a in self.cluster for b in other.slice)
            and all(a.separates(b) for a in self.slice for b in other.cluster)
        )

    def covers(self, out: Shard) -> bool:
        """Whether each slice of `out` already holds the coordinates that it stores."""
        return (
            out.clusters <= self.clusters
            and out.slices <= self.slices
            and all(any(d.within(o) for o in out.cluster) for d in self.cluster)
            and all(any(d.within(o) for o in out.slice) for d in self.slice)
        )


@dataclass(frozen=True, slots=True)
class Operands:
    shards: tuple[Shard, ...]

    @classmethod
    def of(cls, places: Iterable[Placement]) -> Operands:
        """Keeps resident operands; storage loads address the slices that consume them."""
        return cls(tuple(Shard.of(p) for p in places if p.memory != MemorySpace.HBM))

    @property
    def aligned(self) -> bool:
        return all(a.aligns(b) for a, b in combinations(self.shards, 2))

    def covers(self, out: Operands) -> bool:
        return all(s.covers(o) for s in self.shards for o in out.shards)

    def owners(self, axes: Collection[str]) -> int:
        """Counts slices that hold distinct parts of one reduction over `axes`."""
        count = end = 1
        for d in self.digits(axes):
            if d.stop > end:
                count *= d.stop // max(d.start, end)
                end = d.stop
        return count

    def digits(self, axes: Collection[str]) -> list[Digit]:
        found = (d for s in self.shards for d in s.slice if d.axis in axes)
        return sorted(found, key=lambda d: d.start)

    def yields(self, out: Shard, reduced: Collection[str], loaded: Collection[str]) -> bool:
        """Whether a reduction leaves each slice with the results that it stores.

        Slices that shared a reduction divide its result; other coordinates stay in place, and a
        direct storage load supplies any coordinate of its axes.
        """
        for shard in self.shards:
            cluster, slices = (
                tuple(d for d in level if d.axis not in reduced)
                for level in (shard.cluster, shard.slice)
            )
            if not Shard(cluster, slices, shard.clusters, shard.slices).covers(out):
                return False
        ring = self.digits(reduced)
        for o in out.slice:
            end = o.stop if o.axis in loaded else o.start
            held = [d for s in self.shards for d in s.slice if d.within(o)]
            for d in sorted((*held, *ring), key=lambda d: d.start):
                if d.start <= end:
                    end = max(end, d.stop)
            if end < o.stop:
                return False
        sources = [d for s in self.shards for d in s.cluster]
        return all(o.axis in loaded or any(map(o.matches, sources)) for o in out.cluster)


def operand(op: Op[Undecided], src: Placement, dst: Placement, limits: Limits) -> Placement | None:
    """Finds the layout in which `op` consumes `src`."""
    name, axes = src.tensor.id, src.tensor.axes
    same = axes == dst.tensor.axes and src.memory == dst.memory == MemorySpace.DM
    space = op.ports.get(name, dst.space if same else src.space)
    if name in op.port_partitions:
        space = limits.partition(axes, op.port_partitions[name])
        if not space:
            return None
    owners = dst.space.chip
    replicas = (mp.Broadcast(size=1), mp.Broadcast(size=limits.machine.chips))
    if op.local in src.space.chip.axes() and op.local in op.reduce_axes:
        owners = src.space.chip
    elif not owners.axes() <= axes.keys():
        owners = replicas[0]
    if src.space.chip in replicas and (not same or space == src.space):
        owners = src.space.chip
    explicit = name in op.ports or name in op.port_partitions
    if explicit and space.chip != owners and not (space.chip in replicas and owners in replicas):
        return None
    return Placement(src.tensor, src.memory, space.model_copy(update={"chip": owners}))


def joins(
    op: Op[Undecided],
    inputs: tuple[Placement, ...],
    outputs: tuple[Placement, ...],
    limits: Limits,
) -> bool:
    """Whether every slice holds the operands it combines without another exchange."""
    if op.kind not in (Kind.POINTWISE, Kind.CONTRACT, Kind.REDUCE):
        return True
    # A recurrent seed joins the reduced value at its owner, not each unreduced element.
    online = op.monoid is not None and op.monoid.op == "OnlineSoftmax"
    seeds = op.carry.keys() if online and op.kind == Kind.REDUCE else ()
    operands = Operands.of(p for p in inputs if p.tensor.id not in seeds)
    results = Operands.of(outputs)
    if not operands.aligned:
        return False
    if op.kind == Kind.POINTWISE:
        return operands.covers(results)
    pe = limits.machine.chip.cluster.pe
    loaded = {a for p in inputs if p.memory == MemorySpace.HBM for a in p.tensor.axes}
    return (
        all(d.stop <= pe.slices for d in operands.digits(op.reduce_axes))
        and Operands.of(p for p in inputs if p.tensor.id in seeds).covers(results)
        and all(operands.yields(s, op.reduce_axes, loaded) for s in results.shards)
        and all(limits.reduces(p, q, op.reduce_axes, op.local) for p in inputs for q in outputs)
    )
