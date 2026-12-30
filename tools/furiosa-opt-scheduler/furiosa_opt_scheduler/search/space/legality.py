from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import gcd, prod

from ...cost.atoms import divisors
from ...ir import mapping as mp
from ...ir import work
from ...ir.mapping import Scalar
from ...ir.plan import Layout, Partition, PlanError, Tensor, Undecided
from ...ir.visa.checks import has_padded_pair, packet_crosses_axis
from ...ir.work import MemorySpace
from ...machine import Compiler, Machine
from .stripe import build_partition

__all__ = ["Placement", "Limits"]
DM_ALIGNMENT_BYTES = 8
AxesKey = tuple[tuple[str, int], ...]
LegalSpec = tuple[int, int, int, int, int, int, int, int, bool, int, int]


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
        axes, shape = self.tensor.axes, child.tensor.axes
        if (
            self.memory != MemorySpace.DM
            or child.memory != MemorySpace.DM
            or self.space.levels[:4] != child.space.levels[:4]
            or any(offsets.get(a, 0) + shape.get(a, 1) > n for a, n in axes.items())
        ):
            return False
        source, target = (
            mp.to_factors(self.space.element, axes),
            mp.to_factors(child.space.element, shape),
        )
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
                q = target[i - skip]
                if (q.axis, q.stride, q.kind) != (
                    f.axis,
                    f.stride,
                    f.kind,
                ) or digit + q.extent > f.extent:
                    return False
            start = start * f.extent + digit
        return start * self.tensor.dtype.bits % (DM_ALIGNMENT_BYTES * 8) == 0

    def moves(self, out: Placement, machine: Machine, origin: str) -> Iterator[work.Sram | work.Te]:
        if self.memory != MemorySpace.DM or self.space.levels[:3] != out.space.levels[:3]:
            return
        if out.memory in (MemorySpace.TRF, MemorySpace.VRF):
            pes = max(1, self.slices // machine.chip.cluster.pe.slices)
            yield from (
                work.Sram(origin, self.dm, pes, False, slice_bytes=self.per_slice, unit=u)
                for u in work.ComputeUnit
            )
        elif (
            out.memory == MemorySpace.DM
            and self.space.lane == out.space.lane
            and self.space.element != out.space.element
            and self.space.element.axes() == out.space.element.axes()
        ):
            dt = self.tensor.dtype
            yield from (
                work.Te(origin, self.dm, 1, dt, slice_bytes=self.per_slice, unit=u)
                for u in work.ComputeUnit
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
            yield from (g for part in tensor.partitions if (g := self.partition(axes, part)))
            return
        rep = {"_": self.machine.chips} if self.machine.chips > 1 else {}
        if tensor.memory in (None, MemorySpace.HBM) and (
            g := self.partition(axes, Partition(chip=rep))
        ):
            yield g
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
                        if prod(split) != count:
                            continue
                        sl = {a: n for a, n in zip(axes, split, strict=True) if n > 1}
                        if g := self.partition(axes, Partition(chip=rep, cluster=cl, slice=sl)):
                            yield g

    def partition(self, axes: dict[str, int], part: Partition) -> Layout | None:
        spec = tuple(tuple(lv.items()) for lv in (part.chip, part.cluster, part.slice, part.lane))
        return build_partition(tuple(axes.items()), spec, part.order)

    def reduces(
        self, src: Placement, dst: Placement, axes: tuple[str, ...], local: str | None = None
    ) -> bool:
        split = src.space.chip.axes() | src.space.cluster.axes()
        if src.owners(axes) > self.machine.chip.cluster.pe.slices or any(
            a != local for a in split.intersection(axes)
        ):
            return False
        for a, b in zip(src.space.levels[:3], dst.space.levels[:3], strict=True):
            if a == b:
                continue
            left, right = mp.to_factors(a, src.tensor.axes), mp.to_factors(b, dst.tensor.axes)
            if left is None or right is None:
                return False
            for axis in dst.tensor.axes.keys() & src.tensor.axes.keys():
                old = prod(f.extent for f in left if f.axis == axis)
                new = prod(f.extent for f in right if f.axis == axis)
                if new % old or (
                    new != old and any(f.kind == mp.FactorKind.BROADCAST for f in right)
                ):
                    return False
        return True

    @staticmethod
    def legal_contraction(p: Placement, reduce_axes: Collection[str]) -> bool:
        """Rejects TRF contraction operands whose reduced axes cross a contraction packet."""
        pkt = 64 if p.tensor.dtype.bits <= 8 else 32
        return packet_crosses_axis(p.space.element, pkt, p.tensor.axes, reduce_axes) is None

    def is_legal(self, p: Placement) -> bool:
        t, m, c = p.tensor, self.machine, self.compiler
        ch, sram = m.chip, m.chip.cluster.pe.sram
        spec: LegalSpec = (
            m.chips, ch.clusters, ch.cluster.pes, ch.cluster.pe.slices, sram.trf, sram.vrf,
            c.slice_dm_limit(m), c.dm_limit(m), c.enforce_ppn, c.ppn_bytes(m),
            c.ppn_limit(m) // c.dm_ppn_subunits,
        )  # fmt: skip
        return Limits.check_legal(spec, tuple(t.axes.items()), t.dtype, p.memory, p.space.levels)

    @staticmethod
    @lru_cache(maxsize=32768)
    def check_legal(
        spec: LegalSpec,
        axis_items: AxesKey,
        dtype: Scalar,
        memory: MemorySpace,
        levels: tuple[mp.Mapping, ...],
    ) -> bool:
        chips, clusters, pes, pe_slices, trf, vrf, slice_cap, dm_cap, check_ppn, page, max_pages = (
            spec
        )
        axes, found = dict(axis_items), {a: list[mp.Factor]() for a, _ in axis_items}
        for i, level in enumerate(levels):
            if not level.axes() <= axes.keys() or any(
                axes[a] != n for a, n in level.axis_sizes().items()
            ):
                return False
            if isinstance(level, mp.At):
                if i or not 0 <= level.index < chips:
                    return False
                continue
            factors = mp.to_factors(level, axes)
            if factors is None or (i == 0 and any(f.kind == mp.FactorKind.PAD for f in factors)):
                return False
            for f in factors:
                if f.kind == mp.FactorKind.AXIS:
                    found[f.axis].append(f)
        for axis, parts in found.items():
            stride = 1
            for part in sorted(parts, key=lambda f: f.stride):
                if stride != part.stride:
                    return False
                stride *= part.extent
            if stride != axes[axis]:
                return False
        slices = levels[2].allocated(axes)
        valid_slices = (1, *(pe_slices * n for n in divisors(pes)))
        if (
            levels[0].allocated(axes) > chips
            or levels[1].allocated(axes) not in (1, clusters)
            or slices not in valid_slices
            or (slices == 1 and levels[2].axes())
        ):
            return False
        per_slice = dtype.byte_size(levels[3].allocated(axes) * levels[4].allocated(axes))
        match memory:
            case MemorySpace.HBM:
                return per_slice % 8 == 0
            case MemorySpace.DM:
                dm = per_slice * levels[1].allocated(axes) * slices
                return (
                    not has_padded_pair(levels[2]) and per_slice % DM_ALIGNMENT_BYTES == 0
                    and per_slice <= slice_cap and dm <= dm_cap
                    and (not check_ppn or (dm + page - 1) // page <= max_pages)
                )  # fmt: skip
            case MemorySpace.TRF:
                return per_slice <= trf and per_slice % 8 == 0
            case MemorySpace.VRF:
                return levels[4].allocated(axes) % 4 == 0 and per_slice <= vrf
            case MemorySpace.SPM:
                return False

    def places(self, t: Tensor[Undecided]) -> tuple[Placement, ...]:
        if legal := self.options(t):
            return legal
        raise PlanError(f"{t.id}: no legal storage or mapping")

    def options(self, t: Tensor[Undecided]) -> tuple[Placement, ...]:
        spaces = (t.space,) if t.space else tuple(self.layouts(t))
        memories = (t.memory,) if t.memory else (MemorySpace.HBM, MemorySpace.DM)
        fixed = bool(t.space or t.partitions)
        return tuple(
            p for g in spaces for m in memories
            if (fixed or (m == MemorySpace.HBM) == (g.slice.allocated(t.axes) == 1))
            and self.is_legal(p := Placement(t, m, g))
        )  # fmt: skip
