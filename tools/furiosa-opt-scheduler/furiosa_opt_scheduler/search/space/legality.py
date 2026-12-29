from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from itertools import product
from math import gcd, prod

from ...cost.atoms import divisors
from ...ir import mapping as mp
from ...ir import work
from ...ir.plan import Layout, Partition, PlanError, Tensor, Undecided
from ...ir.work import MemorySpace
from ...machine import Compiler, Machine

__all__ = ["Placement", "Limits"]
DM_ALIGNMENT_BYTES = 8


@dataclass(frozen=True, slots=True)
class Placement:
    tensor: Tensor[Undecided]
    memory: MemorySpace
    space: Layout

    @property
    def slices(self) -> int:
        return prod(level.allocated(self.tensor.axes) for level in self.space.levels[1:3])

    def owners(self, axes: Collection[str], level: mp.Mapping | None = None) -> int:
        return mp.shards(level or self.space.slice, self.tensor.axes, axes)

    @property
    def workers(self) -> int:
        return prod(self.owners(self.tensor.axes, m) for m in self.space.levels[1:3])

    @property
    def per_slice(self) -> int:
        return self.tensor.dtype.byte_size(
            prod(m.allocated(self.tensor.axes) for m in (self.space.lane, self.space.element))
        )

    @property
    def dm(self) -> int:
        return self.per_slice * self.slices if self.memory == MemorySpace.DM else 0

    @property
    def volume(self) -> int:
        return self.tensor.volume // self.owners(self.tensor.axes, self.space.chip)

    def contains(self, child: Placement, offsets: dict[str, int]) -> bool:
        if self.memory != MemorySpace.DM or child.memory != MemorySpace.DM:
            return False
        if self.space.levels[:4] != child.space.levels[:4]:
            return False
        axes, shape = self.tensor.axes, child.tensor.axes
        if any(offsets.get(a, 0) + shape.get(a, 1) > n for a, n in axes.items()):
            return False
        source = mp.to_factors(self.space.element, axes)
        target = mp.to_factors(child.space.element, shape)
        if source is None or target is None:
            return False
        # A contiguous subrange may drop outer coordinates and narrow the first retained digit.
        skip = len(source) - len(target)
        if skip < 0 or (target and source[skip + 1 :] != target[1:]):
            return False
        start = 0
        for i, f in enumerate(source):
            if f.kind != mp.FactorKind.AXIS:
                return False
            digit = offsets.get(f.axis, 0) // f.stride % f.extent
            if i >= skip:
                part = target[i - skip]
                if (
                    part.axis != f.axis
                    or part.stride != f.stride
                    or part.kind != f.kind
                    or digit + part.extent > f.extent
                ):
                    return False
            start = start * f.extent + digit
        return start * self.tensor.dtype.bits % (DM_ALIGNMENT_BYTES * 8) == 0

    def moves(self, out: Placement, machine: Machine, origin: str) -> Iterator[work.Sram | work.Te]:
        if self.memory != MemorySpace.DM or self.space.levels[:3] != out.space.levels[:3]:
            return
        if out.memory in (MemorySpace.TRF, MemorySpace.VRF):
            for unit in work.ComputeUnit:
                yield work.Sram(
                    origin,
                    self.dm,
                    max(1, self.slices // machine.chip.cluster.pe.slices),
                    False,
                    slice_bytes=self.per_slice,
                    unit=unit,
                )
        elif (
            out.memory == MemorySpace.DM
            and self.space.lane == out.space.lane
            and self.space.element != out.space.element
            and self.space.element.axes() == out.space.element.axes()
        ):
            for unit in work.ComputeUnit:
                yield work.Te(
                    origin, self.dm, 1, self.tensor.dtype, slice_bytes=self.per_slice, unit=unit
                )


@dataclass(frozen=True, slots=True)
class Limits:
    machine: Machine
    compiler: Compiler = Compiler()

    def pages(self, volume: int) -> int:
        page = self.compiler.ppn_bytes(self.machine)
        return (volume + page - 1) // page

    def fits(self, volume: int) -> bool:
        c = self.compiler
        return volume <= c.dm_limit(self.machine) and (
            not c.enforce_ppn or self.pages(volume) * c.dm_ppn_subunits <= c.ppn_limit(self.machine)
        )

    def layouts(self, tensor: Tensor[Undecided]) -> Iterator[Layout]:
        axes = tensor.axes
        chip = self.machine.chip
        if tensor.partitions:
            for part in tensor.partitions:
                if layout := self.partition(axes, part):
                    yield layout
            return
        rep = {"_": self.machine.chips} if self.machine.chips > 1 else {}
        if tensor.memory in (None, MemorySpace.HBM) and (
            layout := self.partition(axes, Partition(chip=rep))
        ):
            yield layout
        if tensor.memory == MemorySpace.HBM:
            return
        pe = chip.cluster.pe
        for clusters in (1, chip.clusters):
            for axis in axes if clusters > 1 else ("",):
                if axis and axes[axis] % clusters:
                    continue
                cl = {axis: clusters} if axis else {}
                for pes in divisors(chip.cluster.pes):
                    count = pes * pe.slices
                    ranges = [divisors(gcd(n // cl.get(a, 1), count)) for a, n in axes.items()]
                    for split in product(*ranges):
                        if prod(split) == count:
                            sl = {a: n for a, n in zip(axes, split, strict=True) if n > 1}
                            if layout := self.partition(
                                axes, Partition(chip=rep, cluster=cl, slice=sl)
                            ):
                                yield layout

    def partition(self, axes: dict[str, int], part: Partition) -> Layout | None:
        left = dict(axes)
        levels: list[mp.Mapping] = []
        for index, level in enumerate((part.chip, part.cluster, part.slice, part.lane)):
            factors: list[mp.Factor] = []
            for axis, count in level.items():
                if axis == "_":
                    factors.append(mp.Factor("", 0, count, mp.FactorKind.BROADCAST))
                    continue
                if axis not in left or left[axis] % count:
                    return None
                left[axis] //= count
                factors.append(mp.Factor(axis, 1 if index == 3 else left[axis], count))
            levels.append(mp.factors_to_mapping(factors, axes))
        order = part.order or tuple(axes)
        if set(order) != axes.keys() or len(order) != len(axes):
            return None
        return Layout(
            chip=levels[0],
            cluster=levels[1],
            slice=levels[2],
            lane=levels[3],
            element=mp.factors_to_mapping(
                [mp.Factor(a, part.lane.get(a, 1), left[a]) for a in order], axes
            ),
        )

    def reduces(
        self, src: Placement, dst: Placement, axes: tuple[str, ...], local: str | None = None
    ) -> bool:
        if src.owners(axes) > self.machine.chip.cluster.pe.slices:
            return False
        split = src.space.chip.axes() | src.space.cluster.axes()
        if any(a != local for a in split.intersection(axes)):
            return False
        for a, b in zip(src.space.levels[:3], dst.space.levels[:3], strict=True):
            if a == b:
                continue
            left = mp.to_factors(a, src.tensor.axes)
            right = mp.to_factors(b, dst.tensor.axes)
            if left is None or right is None:
                return False
            for axis in dst.tensor.axes.keys() & src.tensor.axes.keys():
                old = prod(f.extent for f in left if f.axis == axis)
                new = prod(f.extent for f in right if f.axis == axis)
                if new % old:
                    return False
                if new != old and any(f.kind == mp.FactorKind.BROADCAST for f in right):
                    return False
        return True

    def is_legal(self, p: Placement) -> bool:
        chip = self.machine.chip
        sram = chip.cluster.pe.sram
        t, g = p.tensor, p.space
        found: dict[str, list[mp.Factor]] = {a: [] for a in t.axes}
        for i, level in enumerate(g.levels):
            if not level.axes() <= t.axes.keys() or any(
                t.axes[a] != n for a, n in level.axis_sizes().items()
            ):
                return False
            if isinstance(level, mp.At):
                if i or not 0 <= level.index < self.machine.chips:
                    return False
                continue
            factors = mp.to_factors(level, t.axes)
            if factors is None or (i == 0 and any(f.kind == mp.FactorKind.PAD for f in factors)):
                return False
            for factor in factors:
                if factor.kind == mp.FactorKind.AXIS:
                    found[factor.axis].append(factor)
        for axis, parts in found.items():
            stride = 1
            for part in sorted(parts, key=lambda f: f.stride):
                if stride != part.stride:
                    return False
                stride *= part.extent
            if stride != t.axes[axis]:
                return False
        slices = g.slice.allocated(t.axes)
        if (
            g.chip.allocated(t.axes) > self.machine.chips
            or g.cluster.allocated(t.axes) not in (1, chip.clusters)
            or slices not in (1, *(chip.cluster.pe.slices * n for n in divisors(chip.cluster.pes)))
            or slices == 1
            and g.slice.axes()
        ):
            return False
        match p.memory:
            case MemorySpace.HBM:
                return p.per_slice % 8 == 0
            case MemorySpace.DM:
                return (
                    p.per_slice % DM_ALIGNMENT_BYTES == 0
                    and p.per_slice <= self.compiler.slice_dm_limit(self.machine)
                    and self.fits(p.dm)
                )
            case MemorySpace.TRF:
                return p.per_slice <= sram.trf and p.per_slice % 8 == 0
            case MemorySpace.VRF:
                return g.element.allocated(t.axes) % 4 == 0 and p.per_slice <= sram.vrf
            case MemorySpace.SPM:
                return False

    def places(self, t: Tensor[Undecided]) -> tuple[Placement, ...]:
        legal = self.options(t)
        if not legal:
            raise PlanError(f"{t.id}: no legal storage or mapping")
        return legal

    def options(self, t: Tensor[Undecided]) -> tuple[Placement, ...]:
        spaces = (t.space,) if t.space else tuple(self.layouts(t))
        memories = (t.memory,) if t.memory else (MemorySpace.HBM, MemorySpace.DM)
        fixed = bool(t.space or t.partitions)
        return tuple(
            p
            for g in spaces
            for m in memories
            if (fixed or (m == MemorySpace.HBM) == (g.slice.allocated(t.axes) == 1))
            and self.is_legal(p := Placement(t, m, g))
        )
