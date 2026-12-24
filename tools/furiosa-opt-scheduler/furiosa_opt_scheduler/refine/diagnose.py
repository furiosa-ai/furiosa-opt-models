"""Compile-error critical-path diagnostics (`E00..E06`), `solo_gain`, and overlap witnesses."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum

from ..cost.events import Event, EventGraph, Shape, expand
from ..cost.floor import floor as compute_floor
from ..cost.timeline import estimate, simulate
from ..ir import work
from ..ir.schedule import ir as sc
from ..ir.trace.parse import Span, Trace
from ..ir.visa.ir import VisaIr
from ..ir.work import Engine
from ..machine import Compiler, Machine
from ..result import Ok
from ..search.certificate import Target, resolve_target
from .compare import compare

__all__ = [
    "BlameLayer",
    "Diagnostic",
    "Diagnosis",
    "ErrorCode",
    "OverlapWitness",
    "diagnose_schedule",
    "diagnose_trace",
    "find_lockstep_witnesses",
    "solo_gain_for_op",
]


class ErrorCode(StrEnum):
    """Disjoint compile-error diagnostic codes explaining `total - floor`."""

    E00_MODEL_MISMATCH = "E00:model-mismatch"
    E01_SWITCH_BLOCKED = "E01:switch-blocked"
    E02_DM_CONTENTION = "E02:dm-port-contention"
    E03_HBM_RW = "E03:hbm-rw-contention"
    E04_EXPOSED_SUB = "E04:exposed-sub"
    E05_EXPOSED_DMA = "E05:exposed-dma"
    E06_LEAF_EXCESS = "E06:leaf-excess"


class BlameLayer(StrEnum):
    """Owning layer responsible for resolving a diagnostic."""

    SCHEDULE = "schedule"
    LEAF = "leaf"
    MODEL = "model"


@dataclass(frozen=True, slots=True)
class OverlapWitness:
    """Lock-step completion witness proving concurrent hardware resource contention."""

    victim_op: sc.OpId | None
    blocker_op: sc.OpId | None
    victim_engine: str
    blocker_engine: str
    gap_cycles: int
    dur_us: float


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """One ranked optimization error with critical-path share and counterfactual `solo_gain`."""

    code: ErrorCode
    layer: BlameLayer
    op_id: sc.OpId | None
    engine: str
    crit_us: float
    solo_gain_us: float | None
    capped_by: sc.OpId | None
    summary: str


@dataclass(frozen=True, slots=True)
class Diagnosis:
    """100%-conserved engine partition, lock-step overlap witnesses, and ranked error list."""

    total_us: float
    floor_us: float
    gap_us: float
    main_us: float
    sub_only_us: float
    dma_only_us: float
    sync_only_us: float
    idle_us: float
    diagnostics: tuple[Diagnostic, ...]
    witnesses: tuple[OverlapWitness, ...] = ()


def disjoint_partition(
    intervals: list[tuple[float, float, str, sc.OpId | None]],
    t_start: float,
    t_end: float,
) -> tuple[dict[str, float], dict[tuple[str, sc.OpId | None], float]]:
    """Sweeps `[t_start, t_end)` into 100%-conserved `main / sub / dma / sync / idle` shares."""
    if t_end <= t_start:
        return {"main": 0.0, "sub": 0.0, "dma": 0.0, "sync": 0.0, "idle": 0.0}, {}
    pts: set[float] = {t_start, t_end}
    clipped: list[tuple[float, float, str, sc.OpId | None]] = []
    for b, e, kind, oid in intervals:
        cb, ce = max(t_start, b), min(t_end, e)
        if ce > cb:
            clipped.append((cb, ce, kind, oid))
            pts.add(cb)
            pts.add(ce)
    clipped.sort(key=lambda x: x[0])
    spts = sorted(pts)
    totals = {"main": 0.0, "sub": 0.0, "dma": 0.0, "sync": 0.0, "idle": 0.0}
    by_op: defaultdict[tuple[str, sc.OpId | None], float] = defaultdict(float)
    active: list[tuple[float, float, str, sc.OpId | None]] = []
    idx = 0
    for a, b in zip(spts, spts[1:], strict=False):
        while idx < len(clipped) and clipped[idx][0] <= a:
            active.append(clipped[idx])
            idx += 1
        active = [x for x in active if x[1] > a]
        dt = b - a
        for bucket in ("main", "sub", "dma", "sync"):
            hits = [x for x in active if x[2] == bucket]
            if hits:
                totals[bucket] += dt
                share = dt / len(hits)
                for h in hits:
                    by_op[(bucket, h[3])] += share
                break
        else:
            totals["idle"] += dt
    return totals, dict(by_op)


def find_lockstep_witnesses(
    spans: tuple[Span, ...],
    clock_hz: float,
    cluster: int = 0,
    max_gap_cycles: int = 200,
    min_dur_us: float = 12.0,
) -> tuple[OverlapWitness, ...]:
    """Detects cross-engine spans ending within `max_gap_cycles` while overlapping."""
    us_scale = 1e6 / clock_hz
    filtered = [sp for sp in spans if sp.cluster == cluster and sp.kind in ("main", "sub", "dma")]
    filtered.sort(key=lambda s: s.end_cycle)
    out: list[OverlapWitness] = []
    seen: set[tuple[sc.OpId | None, sc.OpId | None, str, str]] = set()
    for i, a in enumerate(filtered):
        if a.dur_cycles * us_scale < min_dur_us:
            continue
        for j in range(i + 1, len(filtered)):
            b = filtered[j]
            gap = b.end_cycle - a.end_cycle
            if gap > max_gap_cycles:
                break
            if a.kind == b.kind or b.begin_cycle >= a.end_cycle or a.begin_cycle >= b.end_cycle:
                continue
            key = (b.op, a.op, b.kind, a.kind)
            if key in seen:
                continue
            seen.add(key)
            out.append(OverlapWitness(b.op, a.op, b.kind, a.kind, gap, b.dur_cycles * us_scale))
    out.sort(key=lambda w: -w.dur_us)
    return tuple(out[:12])


def diagnose_trace(trace: Trace, floor_us: float = 0.0, cluster: int = 0) -> Diagnosis:
    """Builds a 100%-conserved diagnosis directly from a measured silicon `Trace`."""
    us_scale = 1e6 / trace.clock_hz
    cl_spans = [
        sp
        for sp in trace.spans
        if sp.cluster == cluster and sp.kind in ("main", "sub", "dma", "sync")
    ]
    if not cl_spans:
        tot = trace.total.microseconds
        return Diagnosis(tot, floor_us, max(0.0, tot - floor_us), 0.0, 0.0, 0.0, 0.0, tot, ())
    t0 = min(sp.begin_cycle for sp in cl_spans) * us_scale
    t1 = max(sp.end_cycle for sp in cl_spans) * us_scale
    ivs = [(sp.begin_cycle * us_scale, sp.end_cycle * us_scale, sp.kind, sp.op) for sp in cl_spans]
    tots, by_op = disjoint_partition(ivs, t0, t1)
    diags: list[Diagnostic] = []
    for (eng, oid), us in sorted(by_op.items(), key=lambda x: -x[1])[:12]:
        if eng == "sub" and us > 1.0:
            diags.append(
                Diagnostic(
                    ErrorCode.E04_EXPOSED_SUB,
                    BlameLayer.SCHEDULE,
                    oid,
                    eng,
                    us,
                    None,
                    None,
                    "Sub transfer exposed past Main",
                )
            )
        elif eng == "dma" and us > 1.0:
            diags.append(
                Diagnostic(
                    ErrorCode.E05_EXPOSED_DMA,
                    BlameLayer.SCHEDULE,
                    oid,
                    eng,
                    us,
                    None,
                    None,
                    "DMA tail exposed past compute",
                )
            )
    wits = find_lockstep_witnesses(trace.spans, trace.clock_hz, cluster=cluster)
    for w in wits[:4]:
        code = (
            ErrorCode.E02_DM_CONTENTION
            if "dma" in (w.victim_engine, w.blocker_engine)
            else ErrorCode.E01_SWITCH_BLOCKED
        )
        diags.append(
            Diagnostic(
                code,
                BlameLayer.SCHEDULE,
                w.victim_op,
                w.victim_engine,
                w.dur_us,
                None,
                w.blocker_op,
                f"lock-step end (+{w.gap_cycles} cy) with {w.blocker_engine}",
            )
        )
    diags.sort(key=lambda d: -d.crit_us)
    tot_us = t1 - t0
    return Diagnosis(
        tot_us,
        floor_us,
        max(0.0, tot_us - floor_us),
        tots["main"],
        tots["sub"],
        tots["dma"],
        tots["sync"],
        tots["idle"],
        tuple(diags[:12]),
        wits,
    )


def solo_gain_for_op(
    graph: EventGraph, op_id: sc.OpId, base_us: float, machine: Machine, comp: Compiler
) -> float:
    """Computes counterfactual `base_us - total_us` when `op_id`'s work is zeroed."""
    zeroed: list[Event] = []
    for ev in graph.events:
        if ev.op_id == op_id:
            zeroed.append(Event(ev.op_id, ev.coord, work.Sram(ev.item.origin, 0, 1, False, 1)))
        else:
            zeroed.append(ev)
    _, new_tot, _ = simulate(
        replace(graph, events=tuple(zeroed)), machine, comp.extra_sync.interval, comp
    )
    return max(0.0, base_us - new_tot.midpoint.microseconds)


def diagnose_schedule(
    schedule: sc.ScheduleIr,
    visa: VisaIr,
    shape: Shape,
    target: Machine | Target,
    *,
    trace: Trace | None = None,
) -> Diagnosis:
    """Diagnoses `schedule` against `F0` with counterfactual `solo_gain` and optional `E00` diff."""
    resolved = resolve_target(target)
    machine, comp = resolved.machine, resolved.compiler
    tl = estimate(schedule, shape, machine, visa=visa, compiler=comp)
    fl = compute_floor(schedule, visa, shape, machine, single_period=False)
    graph = expand(schedule, visa, shape, machine=machine)
    ivs = [
        (
            sp.start.midpoint.microseconds,
            sp.end.midpoint.microseconds,
            "dma" if sp.engine in (Engine.TDMA, Engine.PDMA) else sp.engine.value.lower(),
            sp.op_id,
        )
        for sp in tl.spans
    ]
    base_us = tl.total.midpoint.microseconds
    tots, by_op = disjoint_partition(ivs, 0.0, base_us)
    diags: list[Diagnostic] = []
    if trace is not None and isinstance(cmp_res := compare(tl, trace, schedule), Ok):
        for res in cmp_res.value.ops[:5]:
            if abs(res.rel_error) > 0.15 and abs(res.delta_us) > 5.0:
                diags.append(
                    Diagnostic(
                        ErrorCode.E00_MODEL_MISMATCH,
                        BlameLayer.MODEL,
                        res.op_id,
                        "all",
                        abs(res.delta_us),
                        None,
                        None,
                        f"pred={res.predicted_us:.1f}us vs silicon={res.measured_us:.1f}us",
                    )
                )
    for (eng, oid), us in sorted(by_op.items(), key=lambda x: -x[1])[:8]:
        if oid is None or us <= 1.0 or eng == "main":
            continue
        gain = solo_gain_for_op(graph, oid, base_us, machine, comp)
        code = ErrorCode.E04_EXPOSED_SUB if eng == "sub" else ErrorCode.E05_EXPOSED_DMA
        diags.append(
            Diagnostic(code, BlameLayer.SCHEDULE, oid, eng, us, gain, None, f"exposed {eng} share")
        )
    diags.sort(key=lambda d: -(d.solo_gain_us if d.solo_gain_us is not None else d.crit_us))
    return Diagnosis(
        base_us,
        fl.duration.microseconds,
        max(0.0, base_us - fl.duration.microseconds),
        tots["main"],
        tots["sub"],
        tots["dma"],
        tots["sync"],
        tots["idle"],
        tuple(diags[:12]),
    )
