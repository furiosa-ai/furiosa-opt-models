"""Profiler trust boundary validating device timings and refusing dropped hits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from ..cost import Shape
from ..ir.schema import StrictModel
from ..machine import Duration
from ..result import Err, Ok, Result

__all__ = [
    "Condition", "ConditionPayload", "Measurement", "MeasurementPayload",
    "Refutation", "WindowSample", "parse", "parse_trace",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class WindowSample:
    """Measured elapsed duration of one barrier-delimited profiler window."""

    name: str
    elapsed: Duration


@dataclass(frozen=True, slots=True)
class Condition:
    """Hardware and execution conditions recorded alongside a device measurement."""

    clock: float
    chips: int
    warmup: int
    iters: int
    tasks: int
    binary_sha: str


@dataclass(frozen=True, slots=True)
class Measurement:
    """Validated uninstrumented device measurement paired with observability bounds and windows."""

    shape: Shape
    device: Duration
    noise: Duration
    probe_overhead: Duration
    blind_spot: Duration
    condition: Condition
    windows: tuple[WindowSample, ...] = ()


@dataclass(frozen=True, slots=True)
class Refutation:
    """Structured boundary or residual failure naming the failing site and reason."""

    reason: str
    site: str


def parse(text: str) -> Result[Measurement, Refutation]:
    """Parses profiler JSON or `FURIOSA_OPT_PROFILE=trace` TSV, refusing `lost_hits > 0`."""
    stripped = text.lstrip()
    if not stripped:
        return Err(Refutation("empty measurement input", "root"))
    if not stripped.startswith("{"):
        return parse_trace(stripped)
    try:
        payload = MeasurementPayload.model_validate_json(text)
    except ValidationError as exc:
        first_err = exc.errors()[0]
        site = ".".join(str(part) for part in first_err["loc"]) or "root"
        return Err(Refutation(first_err["msg"], site))

    raw_windows = payload.windows
    if raw_windows is None:
        windows: tuple[WindowSample, ...] = ()
    elif isinstance(raw_windows, dict):
        windows = tuple(WindowSample(name, Duration(us)) for name, us in raw_windows.items())
    else:
        windows = tuple(WindowSample(name, Duration(us)) for name, us in raw_windows)

    cond = payload.condition
    return Ok(
        Measurement(
            shape=Shape(tuple(payload.shape.items())),
            device=Duration(payload.device),
            noise=Duration(payload.noise),
            probe_overhead=Duration(payload.probe_overhead),
            blind_spot=Duration(payload.blind_spot),
            condition=Condition(
                clock=cond.clock,
                chips=cond.chips,
                warmup=cond.warmup,
                iters=cond.iters,
                tasks=cond.tasks,
                binary_sha=cond.binary_sha,
            ),
            windows=windows,
        )
    )


def parse_trace(
    text: str,
    *,
    shape: Shape | None = None,
    clock_hz: float = 2.0e9,
    chips: int = 1,
    noise: Duration = Duration.ZERO,
) -> Result[Measurement, Refutation]:
    """Parses `FURIOSA_OPT_PROFILE=trace` TSV spans, grouping optional `scope=op:{id}` windows."""
    resolved_shape = shape if shape is not None else Shape((("Step", 1),))
    if not math.isfinite(clock_hz) or clock_hz <= 0.0:
        return Err(Refutation(f"invalid clock_hz: {clock_hz!r}", "condition.clock_hz"))
    if chips < 1:
        return Err(Refutation(f"invalid chips: {chips!r}", "condition.chips"))

    def parse_nat(val: str) -> int | None:
        return int(val) if val.isdigit() else None

    def extract_scope(fields: dict[str, str]) -> str | None:
        tokens = (
            part.strip()
            for entry in (fields.get("scope"), fields.get("scopes"))
            if entry
            for chunk in reversed(entry.split(","))
            for part in reversed(chunk.split("/"))
        )
        return next((tok for tok in tokens if tok.startswith("op:") and tok[3:].isdigit()), None)

    task_durs: list[int] = []
    span_bounds: dict[str, list[int]] = {}
    scoped: dict[tuple[str, str], list[int]] = {}
    clusters: set[str] = set()
    kernel_name = ""

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not (line := raw_line.strip()):
            continue
        fields = {
            k: v for tok in line.split("\t") if tok for k, sep, v in (tok.partition("="),) if sep
        }
        if not fields:
            return Err(Refutation("malformed trace TSV row", f"line.{line_no}"))
        if (raw_lost := fields.get("lost_hits")) is not None and parse_nat(raw_lost) != 0:
            return Err(Refutation(f"lost_hits={raw_lost!r} > 0", "lost_hits"))
        if "attempted" in fields and "recorded" in fields:
            att, rec = parse_nat(fields["attempted"]), parse_nat(fields["recorded"])
            if att is None or rec is None:
                return Err(Refutation("invalid attempted/recorded counters", f"line.{line_no}"))
            if att > rec:
                return Err(Refutation(f"lost_hits={att - rec} > 0", "lost_hits"))

        cluster = fields.get("cluster", "0")
        clusters.add(cluster)
        kernel_name = kernel_name or fields.get("kernel", "")
        begin = parse_nat(fields["begin_cycle"]) if "begin_cycle" in fields else None
        end = parse_nat(fields["end_cycle"]) if "end_cycle" in fields else None
        dur = parse_nat(fields["dur"]) if "dur" in fields else None
        has_span = begin is not None and end is not None and end >= begin
        if dur is None and has_span and begin is not None and end is not None:
            dur = end - begin
        if fields.get("kind") == "task":
            if dur is not None:
                task_durs.append(dur)
            continue
        if has_span and begin is not None and end is not None:
            bounds = span_bounds.setdefault(cluster, [begin, end])
            bounds[0], bounds[1] = min(bounds[0], begin), max(bounds[1], end)
        elif dur is not None:
            span_bounds.setdefault(cluster, [0, 0])[1] += dur
        if (origin := extract_scope(fields)) is not None:
            if has_span and begin is not None and end is not None:
                acc = scoped.setdefault((origin, cluster), [begin, end, 0])
                acc[0], acc[1] = min(acc[0], begin), max(acc[1], end)
            elif dur is not None:
                scoped.setdefault((origin, cluster), [-1, -1, 0])[2] += dur

    total_cycles = (
        max(task_durs)
        if task_durs
        else max((hi - lo for lo, hi in span_bounds.values()), default=-1)
    )
    if total_cycles < 0:
        return Err(Refutation("trace TSV contained no timing spans", "root"))

    us_per_cycle = 1e6 / clock_hz
    by_origin: dict[str, int] = {}
    for (origin, _), (lo, hi, acc_dur) in scoped.items():
        by_origin[origin] = max(by_origin.get(origin, 0), (hi - lo) if lo >= 0 else acc_dur)
    windows = tuple(
        WindowSample(orig, Duration(by_origin[orig] * us_per_cycle))
        for orig in sorted(by_origin, key=lambda s: int(s[3:]))
    )
    tasks = max(1, len(task_durs) // max(1, len(clusters))) if task_durs else 1
    cond = Condition(clock_hz, chips, 0, 1, tasks, kernel_name or "trace")
    return Ok(
        Measurement(
            resolved_shape,
            Duration(total_cycles * us_per_cycle),
            noise,
            Duration.ZERO,
            Duration.ZERO,
            cond,
            windows,
        )
    )


NonEmptyStr = Annotated[str, Field(min_length=1)]
NonNegFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
PositiveInt = Annotated[int, Field(ge=1)]
NonNegInt = Annotated[int, Field(ge=0)]


class ConditionPayload(StrictModel):
    """Wire schema for profiler hardware and iteration metadata."""

    clock: PositiveFloat = Field(alias="clock_hz")
    chips: PositiveInt
    warmup: NonNegInt
    iters: PositiveInt
    tasks: PositiveInt
    binary_sha: NonEmptyStr


class MeasurementPayload(StrictModel):
    """Strict wire schema enforcing `lost_hits == 0` and finite nonnegative timings."""

    lost_hits: Literal[0]
    shape: dict[NonEmptyStr, PositiveInt] = Field(min_length=1)
    device: NonNegFloat
    noise: NonNegFloat
    probe_overhead: NonNegFloat
    blind_spot: NonNegFloat
    condition: ConditionPayload
    windows: dict[NonEmptyStr, NonNegFloat] | tuple[tuple[NonEmptyStr, NonNegFloat], ...] | None = (
        None
    )
