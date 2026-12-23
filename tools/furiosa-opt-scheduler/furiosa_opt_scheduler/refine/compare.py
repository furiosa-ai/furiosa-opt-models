"""Emitted-scope `OpId` and disjoint `(scope, engine)` comparison against silicon `Trace`."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from ..cost.events import Coord
from ..cost.timeline import Timeline
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.trace import Trace
from ..ir.visa.ir import VisaIr
from ..ir.work import Engine
from ..machine import Interval
from ..result import Err, Ok, Result
from ..structures.interval import union_length

__all__ = [
    "CompareError",
    "Comparison",
    "DisjointResidual",
    "OpResidual",
    "compare",
    "emitted_scope_map",
]

ShareKey = tuple[sc.OpId | None, str]


@dataclass(frozen=True, slots=True)
class CompareError:
    """Validation failure when joining a predicted `Timeline` with a silicon `Trace`."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class OpResidual:
    """Predicted vs measured microsecond residual for one emitted `OpId`."""

    op_id: sc.OpId
    predicted_us: float
    measured_us: float
    delta_us: float
    rel_error: float


@dataclass(frozen=True, slots=True)
class DisjointResidual:
    """Disjoint wall-share residual for one `(emitted_op_id, engine)` bucket."""

    op_id: sc.OpId | None
    engine: str
    predicted_us: float
    measured_us: float
    delta_us: float


@dataclass(frozen=True, slots=True)
class Comparison:
    """Joined timeline-vs-trace comparison with exact disjoint share accounting and L1 metrics."""

    total_predicted: Interval
    total_measured_us: float
    ops: tuple[OpResidual, ...]
    unattributed_us: float
    shares: tuple[DisjointResidual, ...] = ()
    l1_error_us: float = 0.0
    cancellation_us: float = 0.0


def emitted_scope_map(schedule: sc.ScheduleIr) -> dict[sc.OpId, sc.OpId]:
    """Maps JSON `Op.id` to sequential Rust emitted `Device::scope("op:{i}")` order."""
    ordered: list[sc.OpId] = []

    def walk(stmts: tuple[sc.Stmt, ...]) -> None:
        for st in stmts:
            match st:
                case sc.Op():
                    ordered.append(st.id)
                case sc.Fold(body=body):
                    walk(body)
                case sc.Branch(then_body=tb, else_body=eb):
                    walk(tb)
                    walk(eb)
                case sc.Empty():
                    pass

    walk(schedule.body)
    return {oid: sc.OpId(i) for i, oid in enumerate(ordered)}


def partition_shares(
    intervals: list[tuple[float, float, ShareKey]], width: float
) -> dict[ShareKey, float]:
    """Partitions `[0, width)` into exact disjoint equal shares summing to `width`."""
    if width <= 0.0:
        return {}
    edges: dict[float, list[tuple[ShareKey, int]]] = defaultdict(list)
    edges[0.0], edges[width] = [], []
    for start, end, key in intervals:
        lo, hi = max(0.0, start), min(width, end)
        if lo < hi:
            edges[lo].append((key, 1))
            edges[hi].append((key, -1))
    active: Counter[ShareKey] = Counter()
    share: dict[ShareKey, float] = defaultdict(float)
    prev = 0.0
    for t in sorted(edges):
        if (dt := t - prev) > 0.0:
            owners = [k for k in active if k[1] != "sync"] or list(active) or [(None, "gap")]
            per = dt / len(owners)
            for key in owners:
                share[key] += per
        for key, delta in edges[t]:
            active[key] += delta
            if active[key] == 0:
                del active[key]
        prev = t
    return dict(share)


def compare(
    timeline: Timeline[sc.ScheduleIr] | Timeline[VisaIr] | Timeline[RlIr],
    trace: Trace,
    schedule: sc.ScheduleIr | None = None,
) -> Result[Comparison, CompareError]:
    """Joins `timeline` spans and `trace` by emitted `OpId` with exact disjoint share accounting."""
    if not math.isfinite(trace.clock_hz) or trace.clock_hz <= 0.0:
        return Err(CompareError(f"invalid trace clock_hz: {trace.clock_hz!r}", "clock_hz"))
    if trace.tasks < 1:
        return Err(CompareError(f"invalid trace tasks count: {trace.tasks!r}", "tasks"))

    scope_map = emitted_scope_map(schedule) if schedule is not None else {}

    def map_op(oid: sc.OpId | None) -> sc.OpId | None:
        return scope_map.get(oid, oid) if oid is not None else None

    grouped: dict[tuple[sc.OpId, Coord], list[tuple[Interval, Interval]]] = defaultdict(list)
    pred_ivs: list[tuple[float, float, ShareKey]] = []
    for span in timeline.spans:
        mapped = map_op(span.op_id)
        st_us, en_us = span.start.midpoint.microseconds, span.end.midpoint.microseconds
        eng = "dma" if span.engine in (Engine.TDMA, Engine.PDMA) else span.engine.value.lower()
        pred_ivs.append((st_us, en_us, (mapped, eng)))
        if mapped is not None:
            grouped[(mapped, span.coord)].append((span.start, span.end))

    pred_by_op: dict[sc.OpId, float] = defaultdict(float)
    for (oid, _), pairs in grouped.items():
        min_start = min(st.midpoint.microseconds for st, _ in pairs)
        max_end = max(en.midpoint.microseconds for _, en in pairs)
        pred_by_op[oid] += max(0.0, max_end - min_start)

    pred_total_us = timeline.total.midpoint.microseconds
    pred_end = max((e for _, e, _ in pred_ivs), default=0.0)
    pred_sh = partition_shares(pred_ivs, pred_end)
    if (outside := pred_total_us - pred_end) != 0.0:
        pred_sh[(None, "outside")] = pred_sh.get((None, "outside"), 0.0) + outside

    total_measured_us = trace.total.microseconds
    if not trace.spans:
        meas_sh: dict[ShareKey, float] = {
            (w.op, "window"): w.elapsed.microseconds for w in trace.windows
        }
    else:
        by_cl: dict[int, list[tuple[int, int, ShareKey]]] = defaultdict(list)
        for sp in trace.spans:
            if sp.kind != "trip" and sp.end_cycle > sp.begin_cycle:
                by_cl[sp.cluster].append((sp.begin_cycle, sp.end_cycle, (sp.op, sp.kind)))
        if not by_cl:
            meas_sh = {(None, "gap"): total_measured_us}
        else:
            best_cl = max(
                by_cl,
                key=lambda c: max(e for _, e, _ in by_cl[c]) - min(s for s, _, _ in by_cl[c]),
            )
            cl_spans = by_cl[best_cl]
            origin_cyc, us_per_cyc = min(s for s, _, _ in cl_spans), 1e6 / trace.clock_hz
            ivs = [
                ((s - origin_cyc) * us_per_cyc, (e - origin_cyc) * us_per_cyc, k)
                for s, e, k in cl_spans
            ]
            meas_sh = partition_shares(ivs, total_measured_us)
    shares = tuple(
        sorted(
            (
                DisjointResidual(
                    k[0],
                    k[1],
                    pred_sh.get(k, 0.0),
                    meas_sh.get(k, 0.0),
                    meas_sh.get(k, 0.0) - pred_sh.get(k, 0.0),
                )
                for k in pred_sh.keys() | meas_sh.keys()
            ),
            key=lambda r: (-abs(r.delta_us), -1 if r.op_id is None else int(r.op_id), r.engine),
        )
    )
    l1_us = sum(abs(r.delta_us) for r in shares)
    total_measured_us = trace.total.microseconds
    cancel_us = max(0.0, l1_us - abs(total_measured_us - pred_total_us))

    meas_by_op: dict[sc.OpId, float] = {w.op: w.elapsed.microseconds for w in trace.windows}
    attributed_by_cl: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for sp in trace.spans:
        if sp.op is not None and sp.end_cycle > sp.begin_cycle:
            attributed_by_cl[sp.cluster].append((sp.begin_cycle, sp.end_cycle))
    attributed_us = (
        max(union_length(ivs) for ivs in attributed_by_cl.values()) * (1e6 / trace.clock_hz)
        if attributed_by_cl
        else sum(meas_by_op.values())
    )
    unattributed_us = max(0.0, total_measured_us - attributed_us)

    residuals: list[OpResidual] = []
    if meas_by_op:
        for oid in pred_by_op.keys() | meas_by_op.keys():
            pred_us, meas_us = pred_by_op.get(oid, 0.0), meas_by_op.get(oid, 0.0)
            delta_us = meas_us - pred_us
            rel = (
                abs(delta_us) / meas_us
                if meas_us > 0.0
                else (0.0 if delta_us == 0.0 else float("inf"))
            )
            residuals.append(OpResidual(oid, pred_us, meas_us, delta_us, rel))
        residuals.sort(key=lambda r: (-abs(r.delta_us), r.op_id))

    return Ok(
        Comparison(
            total_predicted=timeline.total,
            total_measured_us=total_measured_us,
            ops=tuple(residuals),
            unattributed_us=unattributed_us,
            shares=shares,
            l1_error_us=l1_us,
            cancellation_us=cancel_us,
        )
    )
