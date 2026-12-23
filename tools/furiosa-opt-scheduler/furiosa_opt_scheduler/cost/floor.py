"""Physics-only realized lower bounds derived strictly from `Machine` ceilings (`alpha = 0`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from ..ir import work
from ..ir.mapping import DpePrecision
from ..ir.schedule import ir as sc
from ..ir.schedule.rewrite.axis_sem import axis_extent
from ..ir.visa.ir import VisaIr
from ..machine import Duration, Machine
from .events import Shape, TileScale, dm_bytes, fold_trips
from .transfer import resolve_op_items

__all__ = ["Floor", "FloorScope", "Resource", "WorkTotals", "floor"]


class FloorScope(StrEnum):
    """Workload abstraction level bounded by a `Floor`."""

    REALIZED, LOGICAL = "realized", "logical"


class Resource(StrEnum):
    """Physical hardware resource binding a roofline or capacity lower bound."""

    HBM, DPE, VE, TE, SRAM_CAPACITY, LINK = "hbm", "dpe", "ve", "te", "sram_capacity", "link"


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
    te: float = 0.0
    max_te: float = 0.0
    link: float = 0.0

    def combine(self, other: WorkTotals) -> WorkTotals:
        """Associative `Monoid` combination across work items."""
        return WorkTotals(
            self.hbm + other.hbm,
            self.dpe + other.dpe,
            max(self.max_dpe, other.max_dpe),
            self.ve + other.ve,
            max(self.max_ve, other.max_ve),
            self.te + other.te,
            max(self.max_te, other.max_te),
            self.link + other.link,
        )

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
        chip = machine.chip
        tu = chip.cluster.pe.tu
        match item:
            case work.Hbm():
                hbm_hw = chip.hbm
                r_sec = max(1, hbm_hw.read_sector // 2)
                sec = hbm_hw.write_sector if item.direction.is_write else r_sec
                burst = max(1, item.burst)
                amp = (((burst + sec - 1) // sec) * sec) / burst
                return cls(hbm=item.bytes_count * amp * eff)
            case work.Dpe():
                pk = (
                    tu.dpe.peak_fp8
                    if item.dtype.dpe_precision == DpePrecision.FP8
                    else tu.dpe.peak_bf16
                )
                base = (item.macs / pk) * 1e6
                return cls(dpe=base * eff, max_dpe=base * unit_s)
            case work.Ve():
                pk = chip.slices * tu.ve.ways_for(item.dtype.bits) * chip.tcp_clock
                base = (item.ops / pk) * 1e6
                return cls(ve=base * eff, max_ve=base * unit_s)
            case work.Te():
                pk = chip.slices * tu.te.bytes_per_cycle * chip.tcp_clock
                base = (item.bytes_count / pk) * 1e6
                return cls(te=base * eff, max_te=base * unit_s)
            case work.Link():
                return cls(link=item.bytes_count * eff)
            case work.Sram() | work.Switch():
                return cls()


def floor(
    schedule: sc.ScheduleIr,
    visa: VisaIr,
    shape: Shape,
    machine: Machine,
    *,
    single_period: bool = False,
) -> Floor:
    """Computes realized `F0` (Roofline DPE/VE/TE + SRAM/HBM I/O + Link) using `Machine` only."""
    extents = dict(shape.axes)
    tu = machine.chip.cluster.pe.tu
    narrow, dpe_sat = tu.te.narrow_rows, tu.dpe.mac_rows
    roots: dict[sc.ValId, sc.ValId] = {vid: vid for vid in schedule.values}
    totals = WorkTotals()
    peak_dm = visa.static.dm

    def op_matches_axis(op: sc.Op, item: work.Item, ax: str) -> bool:
        low = ax.lower()
        if any(a.lower() == low or low in a.lower() for a in item.axes):
            return True
        for vid in (*(a.val for a in op.args if isinstance(a, sc.Val)), *op.outs):
            if any(s == ax or low in s.lower() for s in schedule.values[vid].axis_sizes()):
                return True
        return False

    def walk(
        stmts: tuple[sc.Stmt, ...], mult: int, in_loop: bool,
        active: tuple[str, int] | None, narrow_facs: tuple[tuple[str, float], ...],
    ) -> None:  # fmt: skip
        nonlocal totals, peak_dm
        for st in stmts:
            match st:
                case sc.Empty():
                    pass
                case sc.Op(id=oid, args=args, outs=outs, aliases=aliases):
                    for ai, oi in aliases:
                        if isinstance(a := args[ai], sc.Val):
                            roots[outs[oi]] = roots[a.val]
                    ow = visa.work_for(oid, st.origin)
                    arg_vals = tuple(a.val for a in args if isinstance(a, sc.Val))
                    live_roots = {roots[v] for v in (*arg_vals, *outs)}
                    io_dm = sum(dm_bytes(schedule.values[r]) for r in live_roots)
                    scratch_dm = ow.scratch.dm if ow is not None else 0
                    peak_dm = max(peak_dm, visa.static.dm + scratch_dm + io_dm)
                    items = resolve_op_items(st, visa, schedule, extents, machine)
                    if not items:
                        continue
                    ts = TileScale.for_op(
                        st,
                        schedule,
                        active,
                        extents,
                        ow.axes if (active is None and ow is not None) else None,
                    )
                    for item in items:
                        nf = math.prod(f for ax, f in narrow_facs if op_matches_axis(st, item, ax))
                        tf = ts.factor(item, dpe_sat) if ts is not None else 1.0
                        totals = totals.combine(WorkTotals.of(item, machine, mult, nf * tf))
                case sc.Fold(axis=ax, tile=t, carries=carries, body=body):
                    trips = fold_trips(st, extents, {}, schedule)
                    if single_period and not in_loop and t is None and trips > 0:
                        trips = 1
                    if trips <= 0:
                        continue
                    for c in carries:
                        roots[c.param] = roots[c.init]
                    nxt_nf = narrow_facs
                    if t is not None and t > narrow:
                        ext = extents.get(ax, axis_extent(schedule, ax) or 1)
                        if ext > 0:
                            grps = (ext + narrow - 1) // narrow
                            t_grps = (t + narrow - 1) // narrow
                            if grps < trips * t_grps:
                                nxt_nf = (*narrow_facs, (ax, grps / (trips * t_grps)))
                    nxt_t = (ax, t) if t is not None else active
                    walk(body, mult * trips, True, nxt_t, nxt_nf)
                    for c in carries:
                        roots[c.out] = roots[c.result]
                case sc.Branch(axis=ax, threshold=th, merges=merges, then_body=tb, else_body=eb):
                    taken = extents.get(ax, 0) <= th
                    walk(tb if taken else eb, mult, in_loop, active, narrow_facs)
                    for m in merges:
                        roots[m.out] = roots[m.then_val if taken else m.else_val]

    walk(schedule.body, 1, False, None, ())
    hbm_peak = machine.chip.hbm.peak
    cands = (
        ((totals.hbm / hbm_peak) * 1e6, Resource.HBM),
        (max(totals.max_dpe, totals.dpe), Resource.DPE),
        (max(totals.max_ve, totals.ve), Resource.VE),
        (max(totals.max_te, totals.te), Resource.TE),
        ((max(0, peak_dm - machine.chip.dm) / hbm_peak) * 1e6, Resource.SRAM_CAPACITY),
        ((totals.link / machine.interconnect.peak) * 1e6, Resource.LINK),
    )
    cost_us, res = max(cands, key=lambda p: p[0])
    return Floor(Duration(cost_us), res, FloorScope.REALIZED)
