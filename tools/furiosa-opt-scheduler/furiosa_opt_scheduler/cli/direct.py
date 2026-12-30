from __future__ import annotations

import math
import multiprocessing
import subprocess
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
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
from .analysis import Attribution, Comparison, Delta, Point, Report, Runtime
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


@dataclass(frozen=True, slots=True)
class Replay:
    report: Report
    times: list[Attribution]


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
    diff_trip: Bindings = ()
    diff_runtime: Bindings = ()
    diff_scalar: Bindings = ()
    diff_param: Bindings = ()
    check_hazards: bool = False
    diff: tuple[Path, Path] | None = None
    bg_pcie_gbps: float = 0.0
    host_us: Annotated[float, Parameter(name="--inter-step-host-us")] = 0.0

    def has_diff_bindings(self) -> bool:
        return bool(self.diff_trip or self.diff_runtime or self.diff_scalar or self.diff_param)

    def for_diff(self) -> DirectOpts:
        return replace(
            self,
            trip=self.diff_trip or self.trip,
            runtime=self.diff_runtime or self.runtime,
            scalar=self.diff_scalar or self.scalar,
            param=self.diff_param or self.param,
        )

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
            raw: bytes | str | bytearray
            if visa.suffix == ".zst":
                raw = bytearray()
                with subprocess.Popen(["zstd", "-dc", "--", visa], stdout=subprocess.PIPE) as proc:
                    assert proc.stdout is not None
                    while block := proc.stdout.read(1 << 20):
                        raw.extend(block)
                if proc.returncode:
                    return Err(input_error(f"zstd failed to decompress {visa}"))
            else:
                raw = visa.read_bytes()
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

    def replay(self, path: Path, arm: str, curve: list[Runtime]) -> Result[Replay, CliError]:
        costs: list[Point] = []
        times: list[Attribution] = []
        bindings: dict[str, bool] = {}
        chips = 0
        for point in curve:
            launch = replace(
                self,
                trip=self.trip + point.trip,
                param=self.param + point.param,
                scalar=self.scalar + point.scalar,
                runtime=self.runtime + point.runtime,
            )
            if isinstance(loaded := launch.load(path), Err):
                return loaded
            prog, runtime = loaded.value
            if len(arm) != len(prog.choices) or set(arm) - {"0", "1"}:
                return Err(input_error(f"expected one --arm bit per choice: {prog.choices}"))
            chips = prog.chips
            bindings = dict(zip(prog.choices, (bit == "1" for bit in arm), strict=True))
            if isinstance(graph := build_event_graph(prog, bindings, runtime), Err):
                return Err(input_error(graph.error))
            times.append(Attribution())
            try:
                machine = Machine(chips=chips, background=self.bg_pcie_gbps * 1e9)
            except ValueError as exc:
                return Err(input_error(str(exc)))
            sample = Point.replay(
                point, graph.value, machine, times[-1] if self.diff else None, self.host_us
            )
            if isinstance(sample, Err):
                return Err(input_error(sample.error))
            if self.check_hazards and sample.value.hazards:
                issue = sample.value.hazards[0]
                return Err(CliError(ExitCode.VERIFICATION_FAILED, issue.model_dump_json()))
            costs.append(sample.value)
        return Ok(Replay(Report(chips=chips, bindings=bindings, points=tuple(costs)), times))


DEFAULT_DIRECT = DirectOpts()


def price(
    *,
    dump_visa: Path | None = None,
    opts: DirectOpts = DEFAULT_DIRECT,
    arm: str = "",
    points: Path | None = None,
    out: Path | None = None,
) -> Result[CliResult, CliError]:
    """Replay --dump-visa or compare --diff BEFORE AFTER. Span deltas include overlapping work.
    --bg-pcie-gbps reserves decimal GB/s per chip."""
    if (dump_visa is None) == (opts.diff is None):
        return Err(input_error("specify exactly one of --dump-visa and --diff"))
    if opts.diff is None and opts.has_diff_bindings():
        return Err(input_error("--diff-* bindings require --diff"))
    if not math.isfinite(opts.host_us) or opts.host_us < 0:
        return Err(input_error("--inter-step-host-us must be finite and nonnegative"))
    try:
        curve = (
            TypeAdapter(list[Runtime]).validate_json(points.read_bytes()) if points else [Runtime()]
        )
        if not curve:
            return Err(input_error("expected at least one runtime point"))
        if dump_visa is not None:
            if isinstance(single := opts.replay(dump_visa, arm, curve), Err):
                return single
            report = single.value.report
        else:
            assert opts.diff is not None
            after_opts = opts.for_diff()
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                future = pool.submit(opts.replay, opts.diff[0], arm, curve)
                after = after_opts.replay(opts.diff[1], arm, curve)
                before = future.result()
            if isinstance(before, Err):
                return before
            if isinstance(after, Err):
                return after
            left, right = before.value.report, after.value.report
            if left.chips != right.chips or left.bindings != right.bindings:
                return Err(input_error("incompatible chip counts or choice bindings"))
            pairs = zip(
                before.value.times, after.value.times, left.points, right.points, strict=True
            )
            report = Comparison(points=tuple(Delta.between(*pair) for pair in pairs))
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
