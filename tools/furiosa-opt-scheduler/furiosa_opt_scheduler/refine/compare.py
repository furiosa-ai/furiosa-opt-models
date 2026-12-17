"""`OpId`-keyed comparison joining predicted `Timeline` spans against silicon `Trace` windows."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from ..cost.clean_events import Coord
from ..cost.clean_timeline import Timeline
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.trace import Trace
from ..ir.visa.ir import VisaIr
from ..machine import Interval
from ..result import Err, Ok, Result

__all__ = ["CompareError", "Comparison", "OpResidual", "compare"]


@dataclass(frozen=True, slots=True)
class CompareError:
    """Validation failure when joining a predicted `Timeline` with a silicon `Trace`."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class OpResidual:
    """Predicted vs measured microsecond residual for one canonical `OpId`."""

    op_id: sc.OpId
    predicted_us: float
    measured_us: float
    delta_us: float
    rel_error: float


@dataclass(frozen=True, slots=True)
class Comparison:
    """Joined timeline-vs-trace comparison ranking largest `OpId` modeling residuals first."""

    total_predicted: Interval
    total_measured_us: float
    ops: tuple[OpResidual, ...]
    unattributed_us: float


def compare(
    timeline: Timeline[sc.ScheduleIr] | Timeline[VisaIr] | Timeline[RlIr],
    trace: Trace,
) -> Result[Comparison, CompareError]:
    """Joins `timeline` spans and `trace` windows directly by `OpId`, ranked by `abs(delta_us)`."""
    if not math.isfinite(trace.clock_hz) or trace.clock_hz <= 0.0:
        return Err(CompareError(f"invalid trace clock_hz: {trace.clock_hz!r}", "clock_hz"))
    if trace.tasks < 1:
        return Err(CompareError(f"invalid trace tasks count: {trace.tasks!r}", "tasks"))

    grouped: dict[tuple[sc.OpId, Coord], list[tuple[Interval, Interval]]] = defaultdict(list)
    for span in timeline.spans:
        if span.op_id is not None:
            grouped[(span.op_id, span.coord)].append((span.start, span.end))

    pred_by_op: dict[sc.OpId, float] = defaultdict(float)
    for (oid, _), pairs in grouped.items():
        min_start = min(st.midpoint.microseconds for st, _ in pairs)
        max_end = max(en.midpoint.microseconds for _, en in pairs)
        pred_by_op[oid] += max(0.0, max_end - min_start)

    meas_by_op: dict[sc.OpId, float] = {w.op: w.elapsed.microseconds for w in trace.windows}

    def union_cycles(spans_by_cl: dict[int, list[tuple[int, int]]]) -> int:
        best = 0
        for intervals in spans_by_cl.values():
            ordered = sorted(intervals)
            lo, hi = ordered[0]
            covered = 0
            for cur_lo, cur_hi in ordered[1:]:
                if cur_lo <= hi:
                    hi = max(hi, cur_hi)
                else:
                    covered += hi - lo
                    lo, hi = cur_lo, cur_hi
            best = max(best, covered + (hi - lo))
        return best

    attributed_by_cl: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for sp in trace.spans:
        if sp.op is not None and sp.end_cycle > sp.begin_cycle:
            attributed_by_cl[sp.cluster].append((sp.begin_cycle, sp.end_cycle))
    if attributed_by_cl:
        attributed_us = union_cycles(attributed_by_cl) * (1e6 / trace.clock_hz)
    else:
        attributed_us = sum(meas_by_op.values())

    total_measured_us = trace.total.microseconds
    unattributed_us = max(0.0, total_measured_us - attributed_us)

    if not meas_by_op:
        return Ok(
            Comparison(
                total_predicted=timeline.total,
                total_measured_us=total_measured_us,
                ops=(),
                unattributed_us=unattributed_us,
            )
        )

    residuals: list[OpResidual] = []
    for oid in pred_by_op.keys() | meas_by_op.keys():
        pred_us = pred_by_op.get(oid, 0.0)
        meas_us = meas_by_op.get(oid, 0.0)
        delta_us = meas_us - pred_us
        rel = (
            abs(delta_us) / meas_us if meas_us > 0.0 else (0.0 if delta_us == 0.0 else float("inf"))
        )
        residuals.append(OpResidual(oid, pred_us, meas_us, delta_us, rel))
    residuals.sort(key=lambda r: (-abs(r.delta_us), r.op_id))
    return Ok(
        Comparison(
            total_predicted=timeline.total,
            total_measured_us=total_measured_us,
            ops=tuple(residuals),
            unattributed_us=unattributed_us,
        )
    )
