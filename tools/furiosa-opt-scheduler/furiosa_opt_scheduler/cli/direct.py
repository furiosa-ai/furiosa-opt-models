from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, TypeVar

from cyclopts import Parameter
from pydantic import JsonValue, TypeAdapter, ValidationError

from ..cost.visa_events import build_event_graph
from ..ir.schema import InputModel
from ..ir.visa.program import VisaProgram, parse_visa_program
from ..machine import Machine
from ..result import Err, Ok, Result
from .analysis import Point, Report, Runtime
from .io import CliError, CliResult, ExitCode

__all__ = ["DirectOpts", "price", "verify"]

T = TypeVar("T")
Bindings = Annotated[tuple[str, ...], Parameter(consume_multiple=True, negative=())]


class LaunchDocument(InputModel):
    """The launch list of a VISA dump, with every other field carried through."""

    functions: dict[str, JsonValue]
    launches: tuple[tuple[str, dict[str, JsonValue]], ...] = ()

    def on_chips(self, chips: int) -> str:
        """Serializes the dump with its first launch moved to `chips`."""
        launches = self.launches or ((next(iter(self.functions), ""), {}),)
        name, config = launches[0]
        launches = ((name, {**config, "chip": chips}), *launches[1:])
        return self.model_copy(update={"launches": launches}).model_dump_json()


def input_error(message: str) -> CliError:
    return CliError(ExitCode.INPUT_ERROR, message)


def parse_bindings(
    flag: str, specs: tuple[str, ...], parse: Callable[[str], T]
) -> Result[dict[int, T], CliError]:
    """Parses `VAR=value` entries keyed by numeric VISA variable."""
    out: dict[int, T] = {}
    for spec in specs:
        var, _, value = spec.partition("=")
        try:
            if int(var) in out:
                return Err(input_error(f"duplicate --{flag} binding for {var}"))
            out[int(var)] = parse(value)
        except (KeyError, ValueError):
            return Err(input_error(f"invalid --{flag} {spec!r}"))
    return Ok(out)


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class DirectOpts:
    """Bind gather requests per invocation after clipping and summing the live prefixes.
    Use --param lengths_tensor=count or --scalar valid_length=count; omit for capacity.
    """

    chips: int | None = None
    trip: Bindings = ()
    runtime: Bindings = ()
    scalar: Bindings = ()
    param: Bindings = ()
    check_hazards: bool = False

    def load(self, visa: Path) -> Result[tuple[VisaProgram, dict[int, bool]], CliError]:
        """Parses the dump, lowered for `chips` when given, and the runtime branch values."""
        if isinstance(trips := parse_bindings("trip", self.trip, int), Err):
            return trips
        arms = {"true": True, "false": False}
        if isinstance(runtime := parse_bindings("runtime", self.runtime, arms.__getitem__), Err):
            return runtime
        if isinstance(scalars := parse_bindings("scalar", self.scalar, int), Err):
            return scalars
        if isinstance(params := parse_bindings("param", self.param, int), Err):
            return params
        if self.chips is not None and self.chips < 1:
            return Err(input_error("chips must be positive"))
        try:
            raw = visa.read_text(encoding="utf-8")
            if self.chips is not None:
                raw = LaunchDocument.model_validate_json(raw).on_chips(self.chips)
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            return Err(input_error(f"visa error ({visa}): {exc}"))
        prog = parse_visa_program(
            raw, trips.value, scalars={**scalars.value, **runtime.value}, params=params.value
        )
        if isinstance(prog, Err):
            return Err(input_error(f"visa error ({visa}): {prog.error}"))
        return Ok((prog.value, runtime.value))


DEFAULT_DIRECT = DirectOpts()


def price(
    *,
    dump_visa: Path,
    opts: DirectOpts = DEFAULT_DIRECT,
    arm: str = "",
    points: Path | None = None,
    out: Path | None = None,
) -> Result[CliResult, CliError]:
    """Replay one fixed arm, optionally at several runtime bindings."""
    try:
        curve = (
            TypeAdapter(list[Runtime]).validate_json(points.read_bytes()) if points else [Runtime()]
        )
        if not curve:
            return Err(input_error("expected at least one runtime point"))
        costs: list[Point] = []
        bindings: dict[str, bool] = {}
        chips = 0
        for point in curve:
            launch = replace(
                opts,
                trip=opts.trip + point.trip,
                param=opts.param + point.param,
                scalar=opts.scalar + point.scalar,
                runtime=opts.runtime + point.runtime,
            )
            if isinstance(loaded := launch.load(dump_visa), Err):
                return loaded
            prog, runtime = loaded.value
            chips = prog.chips
            if len(arm) != len(prog.choices) or set(arm) - {"0", "1"}:
                return Err(input_error(f"expected one --arm bit per choice: {prog.choices}"))
            bindings = dict(zip(prog.choices, (bit == "1" for bit in arm), strict=True))
            if isinstance(graph := build_event_graph(prog, bindings, runtime), Err):
                return Err(input_error(graph.error))
            sample = Point.replay(point, graph.value, Machine(chips=chips))
            if isinstance(sample, Err):
                return Err(input_error(sample.error))
            if opts.check_hazards and sample.value.hazards:
                return Err(
                    CliError(
                        ExitCode.VERIFICATION_FAILED, sample.value.hazards[0].model_dump_json()
                    )
                )
            costs.append(sample.value)
        report = Report(chips=chips, bindings=bindings, points=tuple(costs))
        text = report.model_dump_json(indent=2) + "\n"
        if out:
            out.write_text(text)
        return Ok(CliResult(text))
    except (OSError, ValidationError) as exc:
        return Err(input_error(str(exc)))


def verify(
    *, report: Path, measured_us: Annotated[tuple[float, ...], Parameter(consume_multiple=True)]
) -> Result[CliResult, CliError]:
    """Check one observed duration per point in report order, including both endpoints."""
    try:
        points = Report.model_validate_json(report.read_bytes()).points
    except (OSError, ValidationError) as exc:
        return Err(input_error(str(exc)))
    for point in points:
        if point.hazards:
            return Err(CliError(ExitCode.VERIFICATION_FAILED, point.hazards[0].model_dump_json()))
    if len(points) != len(measured_us) or not all(math.isfinite(t) and t >= 0 for t in measured_us):
        return Err(input_error(f"expected {len(points)} finite nonnegative measurements in us"))
    misses = [
        f"point {i}: {t} outside [{p.lower_us}, {p.upper_us}] us"
        for i, (p, t) in enumerate(zip(points, measured_us, strict=True))
        if not p.lower_us <= t <= p.upper_us
    ]
    if misses:
        return Err(CliError(ExitCode.VERIFICATION_FAILED, "\n".join(misses)))
    return Ok(CliResult(f"{len(points)}/{len(points)} contained\n"))
