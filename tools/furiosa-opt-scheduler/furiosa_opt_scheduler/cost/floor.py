"""Schedule-independent physical lower bounds derived from machine ceilings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import reduce

from ..ir import work
from ..ir.mapping import DpePrecision
from ..ir.schedule import Branch, Each, Run, ScheduleIr, Step
from ..ir.visa import VisaIr
from ..machine import Duration, Machine
from .timeline import Shape

__all__ = ["Floor", "FloorScope", "Resource", "ScaleFold", "WorkTotals", "floor"]


class FloorScope(StrEnum):
    """Workload abstraction level bounded by a `Floor`."""

    REALIZED = "realized"
    LOGICAL = "logical"


class Resource(StrEnum):
    """Physical hardware resource binding a roofline or capacity lower bound."""

    HBM = "hbm"
    DPE = "dpe"
    VE = "ve"
    SRAM_CAPACITY = "sram_capacity"
    LINK = "link"


@dataclass(frozen=True, slots=True)
class Floor:
    """Physical lower bound and binding resource derived from `Machine` ceilings only."""

    duration: Duration
    bottleneck: Resource
    scope: FloorScope = FloorScope.REALIZED


@dataclass(frozen=True, slots=True)
class WorkTotals:
    """`Monoid` aggregating physical work volumes across indivisible `work.Item`s."""

    hbm: float = 0.0
    dpe: float = 0.0
    max_dpe: float = 0.0
    ve: float = 0.0
    max_ve: float = 0.0
    link: float = 0.0

    def combine(self, other: WorkTotals) -> WorkTotals:
        """Associative `Monoid` combination across work items."""
        return WorkTotals(
            hbm=self.hbm + other.hbm,
            dpe=self.dpe + other.dpe,
            max_dpe=max(self.max_dpe, other.max_dpe),
            ve=self.ve + other.ve,
            max_ve=max(self.max_ve, other.max_ve),
            link=self.link + other.link,
        )

    def __add__(self, other: WorkTotals) -> WorkTotals:
        return self.combine(other)

    @classmethod
    def of(
        cls,
        item: work.Item,
        machine: Machine,
        count: float = 1.0,
        scale: float = 1.0,
    ) -> WorkTotals:
        """Projects one hardware item separating single-execution work from multiplicity `count`."""
        if count <= 0.0:
            return cls()
        effective = count * scale
        unit_scale = min(1.0, count) * scale
        match item:
            case work.Hbm():
                return cls(hbm=item.bytes_count * effective)
            case work.Dpe():
                dpe = machine.chip.cluster.pe.tu.dpe
                peak = (
                    dpe.peak_fp8 if item.dtype.dpe_precision == DpePrecision.FP8 else dpe.peak_bf16
                )
                single_time = (item.macs * unit_scale / peak) * 1e6
                return cls(dpe=(item.macs * effective / peak) * 1e6, max_dpe=single_time)
            case work.Ve():
                single_ops = item.ops * unit_scale
                return cls(ve=item.ops * effective, max_ve=single_ops)
            case work.Link():
                return cls(link=item.bytes_count * effective)
            case work.Te() | work.Sram() | work.Switch():
                return cls()


@dataclass(frozen=True, slots=True)
class ScaleFold:
    """Immutable fold projecting sub-tile narrow-row scale factors from a `ScheduleIr`."""

    extents: Mapping[str, int]
    narrow: int
    solo_tiled: bool
    solo_ext: int
    scales: Mapping[str, float]

    @staticmethod
    def tiled(steps: tuple[Step, ...]) -> int:
        return sum(
            int(s.tile is not None) + ScaleFold.tiled(s.body)
            if isinstance(s, Each)
            else max(ScaleFold.tiled(s.then_body), ScaleFold.tiled(s.else_body))
            if isinstance(s, Branch)
            else 0
            for s in steps
        )

    @classmethod
    def build(cls, schedule: ScheduleIr, extents: Mapping[str, int], narrow: int) -> ScaleFold:
        solo_tiled = cls.tiled(schedule.body) == 1 and len(extents) == 1
        solo_ext = next(iter(extents.values())) if solo_tiled else 0
        seed = cls(extents, narrow, solo_tiled, solo_ext, {})
        if not extents:
            return seed
        pairs = seed.collect(schedule.body, ())
        merged: dict[str, float] = {}
        for key, fac in pairs:
            merged[key] = min(merged.get(key, 1.0), fac)
        return replace(seed, scales=merged)

    def collect(
        self, body: tuple[Step, ...], active: tuple[tuple[str, float], ...]
    ) -> tuple[tuple[str, float], ...]:
        out: list[tuple[str, float]] = []
        for step in body:
            match step:
                case Run():
                    r_axes = {ax for ax, _ in step.axes}
                    fac = math.prod(f for ax, f in active if ax in r_axes)
                    out.extend(((step.named, fac), (step.bind, fac)))
                case Each():
                    nxt = self.advance(step, active)
                    out.extend(self.collect(step.body, nxt))
                case Branch():
                    take = self.extents.get(step.axis, 0) <= step.threshold
                    out.extend(self.collect(step.then_body if take else step.else_body, active))
        return tuple(out)

    def advance(
        self, step: Each, active: tuple[tuple[str, float], ...]
    ) -> tuple[tuple[str, float], ...]:
        if step.tile is None or step.tile <= self.narrow:
            return active
        has_ext = step.axis in self.extents or step.count in self.extents or self.solo_tiled
        ext = self.extents.get(step.axis, self.extents.get(step.count, self.solo_ext))
        if not (has_ext and ext > 0):
            return active
        trips = (ext + step.tile - 1) // step.tile
        grps = (ext + self.narrow - 1) // self.narrow
        t_grps = (step.tile + self.narrow - 1) // self.narrow
        if grps < trips * t_grps:
            return (*active, (step.axis, grps / (trips * t_grps)))
        return active

    def factor(self, origin: str) -> float:
        return self.scales.get(origin, 1.0)


def floor(schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine) -> Floor:
    """Computes the realized VISA lower bound (`FloorScope.REALIZED`) across physical ceilings."""
    extents = dict(shape.axes)
    counts = schedule.trip_counts(extents)
    fold = ScaleFold.build(schedule, extents, machine.chip.cluster.pe.tu.te.narrow_rows)

    def known_origins(steps: tuple[Step, ...]) -> frozenset[str]:
        found: set[str] = set()
        for s in steps:
            if isinstance(s, Run):
                found.update((s.named, s.bind))
            elif isinstance(s, Each):
                found.update(known_origins(s.body))
            else:
                found.update(known_origins((*s.then_body, *s.else_body)))
        return frozenset(found)

    known = known_origins(schedule.body)
    totals = reduce(
        WorkTotals.combine,
        (
            WorkTotals.of(item, machine, count, fold.factor(item.origin))
            for item in visa.graph.items
            if (count := counts.get(item.origin, 0 if item.origin in known else 1)) > 0
        ),
        WorkTotals(),
    )

    hbm_peak = machine.chip.hbm.peak
    ve_peak = machine.chip.slices * machine.chip.cluster.pe.tu.ve.ops_per_cycle * machine.chip.clock
    dm_live = max(
        (a.live for a in visa.graph.allocations if a.memory is work.MemorySpace.DM), default=0
    )
    excess_dm = max(0, dm_live - machine.chip.dm)
    dpe_bound = max(totals.max_dpe, totals.dpe * 0.5)
    ve_bound = (max(totals.max_ve, totals.ve * 0.5) / ve_peak) * 1e6

    candidates: tuple[tuple[float, Resource], ...] = (
        ((totals.hbm / hbm_peak) * 1e6, Resource.HBM),
        (dpe_bound, Resource.DPE),
        (ve_bound, Resource.VE),
        ((excess_dm / hbm_peak) * 1e6, Resource.SRAM_CAPACITY),
        ((totals.link / machine.interconnect.peak) * 1e6, Resource.LINK),
    )
    best_cost, best_res = max(candidates, key=lambda pair: pair[0])
    return Floor(duration=Duration(best_cost), bottleneck=best_res, scope=FloorScope.REALIZED)
