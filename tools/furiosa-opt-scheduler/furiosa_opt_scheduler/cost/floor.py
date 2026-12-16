"""Schedule-independent physical lower bounds derived from machine ceilings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import reduce

from ..ir import work
from ..ir.mapping import DpePrecision
from ..ir.schedule import Branch, CountLe, Each, OpRole, Run, ScheduleIr, Step, is_dma_method
from ..ir.schedule import layout as ly
from ..ir.visa import VisaIr
from ..machine import Duration, Machine
from .events import Shape
from .scale import item_tile_factor, tile_scales

__all__ = ["Floor", "FloorScope", "Resource", "ScaleFold", "WorkTotals", "floor"]


class FloorScope(StrEnum):
    """Workload abstraction level bounded by a `Floor`."""

    REALIZED, LOGICAL = "realized", "logical"


class Resource(StrEnum):
    """Physical hardware resource binding a roofline or capacity lower bound."""

    HBM, DPE, VE, SRAM_CAPACITY, LINK = "hbm", "dpe", "ve", "sram_capacity", "link"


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
            self.hbm + other.hbm, self.dpe + other.dpe, max(self.max_dpe, other.max_dpe),
            self.ve + other.ve, max(self.max_ve, other.max_ve), self.link + other.link,
        )  # fmt: skip

    def __add__(self, other: WorkTotals) -> WorkTotals:
        return self.combine(other)

    @classmethod
    def of(
        cls, item: work.Item, machine: Machine, count: float = 1.0, scale: float = 1.0
    ) -> WorkTotals:
        """Projects one hardware item separating single-execution work from multiplicity `count`."""
        if count <= 0.0:
            return cls()
        eff, unit_s = count * scale, min(1.0, count) * scale
        match item:
            case work.Hbm():
                return cls(hbm=item.bytes_count * eff)
            case work.Dpe():
                dpe = machine.chip.cluster.pe.tu.dpe
                pk = dpe.peak_fp8 if item.dtype.dpe_precision == DpePrecision.FP8 else dpe.peak_bf16
                base = (item.macs / pk) * 1e6
                return cls(dpe=base * eff, max_dpe=base * unit_s)
            case work.Ve():
                ve = machine.chip.cluster.pe.tu.ve
                pk = machine.chip.slices * ve.ways_for(item.dtype.bits) * machine.chip.tcp_clock
                base = (item.ops / pk) * 1e6
                return cls(ve=base * eff, max_ve=base * unit_s)
            case work.Link():
                return cls(link=item.bytes_count * eff)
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
            int(s.tile is not None) + ScaleFold.tiled(s.body) if isinstance(s, Each)
            else max(ScaleFold.tiled(s.then_body), ScaleFold.tiled(s.else_body))
            if isinstance(s, Branch) else 0
            for s in steps
        )  # fmt: skip

    @classmethod
    def build(cls, schedule: ScheduleIr, extents: Mapping[str, int], narrow: int) -> ScaleFold:
        ax_cnts: dict[str, set[str]] = {}
        for a, n, _ in schedule.counts:
            ax_cnts.setdefault(a, set()).add(n)
        eff_ext = {**extents}
        for a, n, _ in schedule.counts:
            if a not in eff_ext and n in extents and len(ax_cnts[a]) == 1:
                eff_ext[a] = extents[n]
        solo = cls.tiled(schedule.body) == 1 and len(eff_ext) == 1
        seed = cls(eff_ext, narrow, solo, next(iter(eff_ext.values())) if solo else 0, {})
        if not eff_ext:
            return seed
        pairs, ly_map = list(seed.collect(schedule.body, ())), {t.name: t for t in schedule.tensors}
        cb = {k: max(1, b) for ax, nm, b in schedule.counts if b is not None for k in (ax, nm)}

        def carry_pair(each: Each) -> tuple[Run, Run] | None:
            cin, cout, cy, res = None, None, each.carry, each.result
            for s in each.body:
                if not isinstance(s, Run):
                    continue
                ops, dm = s.operands, is_dma_method(s.method)
                o0, out_t = ly_map.get(ops[0].name) if ops else None, ly_map.get(s.output)
                is_ld = s.role == OpRole.LOAD or (
                    s.role == OpRole.COMPUTE and dm and len(ops) == 1
                    and isinstance(o0, ly.HbmTensor) and isinstance(out_t, ly.DmTensor)
                )  # fmt: skip
                is_st = s.role == OpRole.STORE or (
                    s.role == OpRole.COMPUTE and dm and bool(ops)
                    and isinstance(o0, ly.DmTensor) and isinstance(out_t, ly.HbmTensor)
                )  # fmt: skip
                if is_ld and len(ops) == 1 and ops[0].name == cy:
                    cin = cin or s
                elif is_st and s.bind == res and len(ops) == 2 and ops[1].name == cy:
                    cout = cout or s
            return (cin, cout) if cin is not None and cout is not None else None

        for step in schedule.body:
            if not isinstance(step, Each) or step.tile is not None:
                continue
            fb = cb.get(step.count, cb.get(step.axis, 1))
            if (layers := max(1, extents.get(step.count, extents.get(step.axis, fb)))) <= 1:
                continue
            hit = carry_pair(step) or next(
                (
                    p for sub in step.body if isinstance(sub, Each) and sub.tile is not None
                    and (sub.init or sub.carry) == step.carry and step.result == sub.bind
                    and (p := carry_pair(sub)) is not None
                ), None,
            )  # fmt: skip
            if hit is not None:
                pairs.extend((k, 1.0 / layers) for r in hit for k in (r.named, r.bind))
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
                    out.extend(self.collect(step.body, self.advance(step, active)))
                case Branch():
                    g = step.effective_guard
                    if isinstance(g, CountLe):
                        val = self.extents.get(g.count or "", self.extents.get(g.axis, 0))
                        arm = step.then_body if g.holds(val) else step.else_body
                    else:
                        arm = (*step.then_body, *step.else_body)
                    out.extend(self.collect(arm, active))
        return tuple(out)

    def advance(
        self, step: Each, active: tuple[tuple[str, float], ...]
    ) -> tuple[tuple[str, float], ...]:
        if step.tile is None or step.tile <= self.narrow:
            return active
        has_ext = step.count in self.extents or step.axis in self.extents or self.solo_tiled
        ext = self.extents.get(step.count, self.extents.get(step.axis, self.solo_ext))
        if not (has_ext and ext > 0):
            return active
        trips, grps = (ext + step.tile - 1) // step.tile, (ext + self.narrow - 1) // self.narrow
        t_grps = (step.tile + self.narrow - 1) // self.narrow
        return (*active, (step.axis, grps / (trips * t_grps))) if grps < trips * t_grps else active

    def factor(self, origin: str) -> float:
        return self.scales.get(origin, 1.0)


def floor(
    schedule: ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine,
    *, single_period: bool = False,
) -> Floor:  # fmt: skip
    """Computes the realized VISA lower bound (`FloorScope.REALIZED`) across physical ceilings."""
    extents = dict(shape.axes)
    out_c, in_c = schedule.trip_counts_split(extents, single_period=single_period)
    fold = ScaleFold.build(schedule, extents, machine.chip.cluster.pe.tu.te.narrow_rows)
    dpe_sat, t_sc = machine.chip.cluster.pe.tu.dpe.fp8_cols, tile_scales(schedule, visa, extents)

    def origins(steps: tuple[Step, ...]) -> frozenset[str]:
        return frozenset(
            k for s in steps for k in (
                (s.named, s.bind) if isinstance(s, Run) else origins(s.body)
                if isinstance(s, Each) else origins((*s.then_body, *s.else_body))
            )
        )  # fmt: skip

    known = origins(schedule.body)

    def item_total(idx: int, item: work.Item) -> WorkTotals:
        orig, ts = item.origin, t_sc.get(item.origin)
        fac = fold.factor(orig) * (item_tile_factor(item, ts, dpe_sat) if ts is not None else 1.0)
        if orig not in known:
            return WorkTotals.of(item, machine, 1, fac)
        oc, ic = out_c.get(orig, 0), in_c.get(orig, 0)
        t = WorkTotals.of(item, machine, oc, fac) if oc > 0 else WorkTotals()
        return t + WorkTotals.of(item, machine, ic, fac / visa.outer_trips_of(idx)) if ic else t

    totals = reduce(
        WorkTotals.combine, (item_total(i, x) for i, x in enumerate(visa.graph.items)), WorkTotals()
    )  # fmt: skip
    hbm_peak, allocs = machine.chip.hbm.peak, visa.graph.allocations
    dm_live = max((a.live for a in allocs if a.memory is work.MemorySpace.DM), default=0)
    cands = (
        ((totals.hbm / hbm_peak) * 1e6, Resource.HBM),
        (max(totals.max_dpe, totals.dpe), Resource.DPE),
        (max(totals.max_ve, totals.ve), Resource.VE),
        ((max(0, dm_live - machine.chip.dm) / hbm_peak) * 1e6, Resource.SRAM_CAPACITY),
        ((totals.link / machine.interconnect.peak) * 1e6, Resource.LINK),
    )
    cost_us, res = max(cands, key=lambda p: p[0])
    return Floor(Duration(cost_us), res, FloorScope.REALIZED)
