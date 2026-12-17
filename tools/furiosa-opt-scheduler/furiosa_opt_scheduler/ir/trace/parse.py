"""Silicon `FURIOSA_OPT_PROFILE=trace` TSV parser joining `scope=op:{id}` onto `OpId`."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...machine import Duration
from ...result import Err, Ok, Result
from ..schedule.ir import OpId

__all__ = ["Span", "Trace", "TraceError", "WindowSample", "parse_trace"]


@dataclass(frozen=True, slots=True)
class TraceError:
    """Boundary parse or observability failure in a silicon trace TSV."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class Span:
    """One timed silicon trace span with optional `OpId` scope attribution."""

    op: OpId | None
    kind: str
    name: str
    cluster: int
    begin_cycle: int
    end_cycle: int
    dur_cycles: int


@dataclass(frozen=True, slots=True)
class WindowSample:
    """Aggregated elapsed silicon duration for one `OpId` scope."""

    op: OpId
    elapsed: Duration


@dataclass(frozen=True, slots=True)
class Trace:
    """Validated silicon trace parsed from `FURIOSA_OPT_PROFILE=trace` TSV."""

    kernel: str
    clock_hz: float
    total: Duration
    spans: tuple[Span, ...]
    windows: tuple[WindowSample, ...]
    tasks: int


def parse_trace(text: str, clock_hz: float = 2.0e9) -> Result[Trace, TraceError]:
    """Parses `FURIOSA_OPT_PROFILE=trace` TSV, mapping `scope=op:{id}` -> `OpId`."""
    if not math.isfinite(clock_hz) or clock_hz <= 0.0:
        return Err(TraceError(f"invalid clock_hz: {clock_hz!r}", "clock_hz"))
    if not text.strip():
        return Err(TraceError("empty trace input", "root"))

    def parse_nat(raw: str | None) -> int | None:
        return int(raw) if raw is not None and raw.isdigit() else None

    def extract_op(fields: dict[str, str]) -> OpId | None:
        tokens = (
            part.strip()
            for entry in (fields.get("scope"), fields.get("scopes"))
            if entry
            for chunk in reversed(entry.split(","))
            for part in reversed(chunk.split("/"))
        )
        hit = next((tok for tok in tokens if tok.startswith("op:") and tok[3:].isdigit()), None)
        return OpId(int(hit[3:])) if hit is not None else None

    task_durs: list[int] = []
    span_bounds: dict[int, list[int]] = {}
    scoped_ivs: dict[tuple[OpId, int], list[tuple[int, int]]] = {}
    scoped_dur: dict[tuple[OpId, int], int] = {}
    clusters: set[int] = set()
    spans: list[Span] = []
    kernel = ""

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not (line := raw_line.strip()):
            continue
        fields = {
            k: v for tok in line.split("\t") if tok for k, sep, v in (tok.partition("="),) if sep
        }
        if not fields:
            return Err(TraceError("malformed trace TSV row", f"line.{line_no}"))
        if (raw_lost := fields.get("lost_hits")) is not None and parse_nat(raw_lost) != 0:
            return Err(TraceError(f"lost_hits={raw_lost!r} > 0", "lost_hits"))
        if "attempted" in fields and "recorded" in fields:
            att, rec = parse_nat(fields.get("attempted")), parse_nat(fields.get("recorded"))
            if att is None or rec is None:
                return Err(TraceError("invalid attempted/recorded counters", f"line.{line_no}"))
            if att > rec:
                return Err(TraceError(f"lost_hits={att - rec} > 0", "lost_hits"))

        cluster = parse_nat(fields.get("cluster")) or 0
        clusters.add(cluster)
        kernel = kernel or fields.get("kernel", "")
        begin = parse_nat(fields.get("begin_cycle"))
        end = parse_nat(fields.get("end_cycle"))
        dur = parse_nat(fields.get("dur"))
        has_span = begin is not None and end is not None and end >= begin
        if dur is None and has_span and begin is not None and end is not None:
            dur = end - begin

        kind = fields.get("kind", "")
        if kind == "task":
            if dur is not None:
                task_durs.append(dur)
            continue

        op_id = extract_op(fields)
        if has_span and begin is not None and end is not None:
            bounds = span_bounds.setdefault(cluster, [begin, end])
            bounds[0], bounds[1] = min(bounds[0], begin), max(bounds[1], end)
        elif dur is not None:
            span_bounds.setdefault(cluster, [0, 0])[1] += dur

        if dur is not None:
            spans.append(
                Span(
                    op=op_id,
                    kind=kind,
                    name=fields.get("name", ""),
                    cluster=cluster,
                    begin_cycle=begin if begin is not None else 0,
                    end_cycle=end if end is not None else dur,
                    dur_cycles=dur,
                )
            )
        if op_id is not None and kind != "sync":
            if has_span and begin is not None and end is not None:
                scoped_ivs.setdefault((op_id, cluster), []).append((begin, end))
            elif dur is not None:
                scoped_dur[(op_id, cluster)] = scoped_dur.get((op_id, cluster), 0) + dur

    total_cycles = (
        max(task_durs)
        if task_durs
        else max((hi - lo for lo, hi in span_bounds.values()), default=-1)
    )
    if total_cycles < 0:
        return Err(TraceError("trace TSV contained no timing spans", "root"))

    def union_len(ivs: list[tuple[int, int]]) -> int:
        ordered = sorted(ivs)
        lo, hi = ordered[0]
        total = 0
        for b, e in ordered[1:]:
            if b <= hi:
                hi = max(hi, e)
            else:
                total += hi - lo
                lo, hi = b, e
        return total + (hi - lo)

    us_per_cycle = 1e6 / clock_hz
    by_op: dict[OpId, int] = {}
    for key in scoped_ivs.keys() | scoped_dur.keys():
        op_id = key[0]
        ivs = scoped_ivs.get(key)
        elapsed = union_len(ivs) if ivs else scoped_dur[key]
        by_op[op_id] = max(by_op.get(op_id, 0), elapsed)
    windows = tuple(
        WindowSample(op=op_id, elapsed=Duration(by_op[op_id] * us_per_cycle))
        for op_id in sorted(by_op)
    )
    tasks = max(1, len(task_durs) // max(1, len(clusters))) if task_durs else 1
    return Ok(
        Trace(
            kernel=kernel or "trace",
            clock_hz=clock_hz,
            total=Duration(total_cycles * us_per_cycle),
            spans=tuple(spans),
            windows=windows,
            tasks=tasks,
        )
    )
