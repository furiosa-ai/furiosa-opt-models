"""Profiler trust boundary validating device timings and refusing dropped hits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from ..cost import Shape
from ..ir.schema import StrictModel
from ..machine import Duration
from ..result import Err, Ok, Result

__all__ = [
    "Condition",
    "ConditionPayload",
    "Measurement",
    "MeasurementPayload",
    "Refutation",
    "WindowSample",
    "parse",
]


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
    """Parses profiler JSON at the trust boundary, refusing `lost_hits > 0` or invalid times."""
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
