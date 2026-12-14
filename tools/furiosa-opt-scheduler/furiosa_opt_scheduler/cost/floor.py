"""Schedule-independent physical lower bounds derived from machine ceilings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum

from ..ir import work
from ..ir.mapping import DpePrecision
from ..ir.schedule import ScheduleIr
from ..ir.visa import VisaIr
from ..machine import Duration, Machine
from .timeline import Shape

__all__ = ["Floor", "Resource", "floor"]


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


@dataclass(frozen=True, slots=True)
class WorkTotals:
    """Monoid aggregating physical work volumes across origins at a concrete shape."""

    hbm: int = 0
    dpe: float = 0.0
    max_dpe: float = 0.0
    ve: int = 0
    max_ve: int = 0
    link: int = 0

    def __add__(self, other: WorkTotals) -> WorkTotals:
        return WorkTotals(
            hbm=self.hbm + other.hbm,
            dpe=self.dpe + other.dpe,
            max_dpe=max(self.max_dpe, other.max_dpe),
            ve=self.ve + other.ve,
            max_ve=max(self.max_ve, other.max_ve),
            link=self.link + other.link,
        )

    def as_origin(self) -> WorkTotals:
        """Records this origin's total DPE/VE work as its single-origin maximum."""
        return replace(self, max_dpe=self.dpe, max_ve=self.ve)

    @classmethod
    def of(cls, item: work.Item, machine: Machine, mult: int = 1) -> WorkTotals:
        """Projects one hardware work item scaled by execution count `mult`."""
        match item:
            case work.Hbm():
                return cls(hbm=item.bytes_count * mult)
            case work.Dpe():
                dpe = machine.chip.cluster.pe.tu.dpe
                peak = (
                    dpe.peak_fp8 if item.dtype.dpe_precision == DpePrecision.FP8 else dpe.peak_bf16
                )
                return cls(dpe=(item.macs * mult / peak) * 1e6)
            case work.Ve():
                return cls(ve=item.ops * mult)
            case work.Link():
                return cls(link=item.bytes_count * mult)
            case work.Te() | work.Sram() | work.Switch():
                return cls()


def floor(schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine) -> Floor:
    """Computes the physical lower bound across HBM, DPE, VE, DM capacity, and link ceilings."""
    counts = schedule.trip_counts(dict(shape.axes))
    grouped: dict[str, list[work.Item]] = defaultdict(list)
    for item in visa.graph.items:
        grouped[item.origin].append(item)

    totals = sum(
        (
            sum((WorkTotals.of(it, machine, mult) for it in items), WorkTotals()).as_origin()
            for orig, items in grouped.items()
            if (mult := counts.get(orig, 1)) > 0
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
    return Floor(duration=Duration(best_cost), bottleneck=best_res)
