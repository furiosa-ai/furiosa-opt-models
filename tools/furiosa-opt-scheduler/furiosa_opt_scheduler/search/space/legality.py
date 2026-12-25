from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import prod

from ...ir import mapping as mp
from ...ir.plan import Layout, PlanError, Tensor, Undecided
from ...ir.work import MemorySpace
from ...machine import Compiler, Machine

__all__ = ["Placement", "Limits"]


@dataclass(frozen=True, slots=True)
class Placement:
    tensor: Tensor[Undecided]
    memory: MemorySpace
    space: Layout

    @property
    def slices(self) -> int:
        return self.space.cluster.allocated(self.tensor.axes) * self.space.slice.allocated(
            self.tensor.axes
        )

    @property
    def per_slice(self) -> int:
        return self.tensor.dtype.byte_size(
            prod(m.allocated(self.tensor.axes) for m in (self.space.lane, self.space.element))
        )

    @property
    def dm(self) -> int:
        return self.per_slice * self.slices if self.memory == MemorySpace.DM else 0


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
        factors = tuple(mp.Factor(a, 1, n) for a, n in axes.items())
        one = mp.Broadcast(size=1)
        chip = self.machine.chip
        for count in (chip.slices, chip.cluster.pe.slices * chip.cluster.pes, 1):
            clusters = min(chip.clusters, count)
            if (split := mp.split_factor(factors[0], count)) is None:
                continue
            outer, inner = split
            if (parts := mp.split_factor(inner, count // clusters)) is None:
                continue
            yield Layout(
                chip=one,
                cluster=mp.factor_to_mapping(parts[0], axes),
                slice=mp.factor_to_mapping(parts[1], axes),
                lane=one,
                element=mp.factors_to_mapping((outer, *factors[1:]), axes),
            )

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
            if factors is None:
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
        if (
            g.chip.allocated(t.axes) > self.machine.chips
            or g.cluster.allocated(t.axes) > chip.clusters
            or g.slice.allocated(t.axes) > chip.slices // chip.clusters
        ):
            return False
        match p.memory:
            case MemorySpace.HBM:
                return True
            case MemorySpace.DM:
                return (
                    p.per_slice % 8 == 0
                    and p.per_slice <= self.compiler.slice_dm_limit(self.machine)
                    and self.fits(p.dm)
                )
            case MemorySpace.TRF:
                return p.per_slice <= sram.trf // 2 and p.per_slice % 8 == 0
            case MemorySpace.VRF:
                return g.element.allocated(t.axes) % 4 == 0 and p.per_slice <= sram.vrf
            case MemorySpace.SPM:
                return False

    def places(self, t: Tensor[Undecided]) -> tuple[Placement, ...]:
        spaces = (t.space,) if t.space else tuple(self.layouts(t))
        memories = (t.memory,) if t.memory else (MemorySpace.HBM, MemorySpace.DM)
        legal = tuple(p for g in spaces for m in memories if self.is_legal(p := Placement(t, m, g)))
        if not legal:
            raise PlanError(f"{t.id}: no legal storage or mapping")
        return legal
