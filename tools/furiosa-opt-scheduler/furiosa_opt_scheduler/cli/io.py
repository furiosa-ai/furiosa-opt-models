"""CLI boundary parsers, exit codes, and typed IR stage loaders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from pydantic import Field, ValidationError

from ..ir.rl import RlIr
from ..ir.rl import load as load_rl
from ..ir.schedule.ir import ScheduleIr
from ..ir.schema import InputModel, StrictModel
from ..ir.visa.ir import VisaIr, load_visa_ir
from ..machine import Compiler, Duration, Machine
from ..refine.compare import Comparison
from ..refine.diff import StructuralDiff
from ..result import Err, Ok, Result
from ..search.certificate import Target
from ..search.space.proof import AxisRange, Envelope
from .schemas import CompareReport, DiffReport, render_model

__all__ = [
    "CliError",
    "ExitCode",
    "RunContext",
    "StageProbe",
    "format_comparison",
    "format_diff",
    "load_run_context",
    "load_schedule",
    "load_stage",
    "load_visa",
    "parse_budget",
    "parse_envelope",
    "parse_target",
    "render_json",
]


class ExitCode(IntEnum):
    """Process exit codes returned by the CLI."""

    OK, INPUT_ERROR, INFEASIBLE, VERIFICATION_FAILED = 0, 1, 2, 3
    DRIFT_DETECTED, UNKNOWN, MODEL_INVALID = 4, 5, 6


@dataclass(frozen=True, slots=True)
class CliError:
    """Typed CLI error pairing an `ExitCode` with a human-readable message."""

    code: ExitCode
    message: str


@dataclass(frozen=True, slots=True)
class RunContext:
    """Parsed inputs common to `optimize`, `certify`, `analyze`, and `compare`."""

    schedule: ScheduleIr
    visa: VisaIr
    envelope: Envelope
    target: Target
    budget: Duration


class StageProbe(InputModel):
    """Typed boundary probe distinguishing `ScheduleIr`, `VisaIr`, and `RlIr` JSON roots."""

    schema_version: int | None = None
    body: tuple[InputModel, ...] | None = None
    functions: dict[str, InputModel] | None = None
    schema_id: str | None = Field(default=None, alias="schema")
    commands: tuple[InputModel, ...] | None = None
    blocks: tuple[InputModel, ...] | dict[str, InputModel] | None = None


def render_json(model: StrictModel) -> str:
    """Serializes a `StrictModel` payload to indented JSON with trailing newline."""
    return render_model(model)


def parse_budget(raw: str) -> Result[Duration, CliError]:
    """Parses a duration literal (`5s`, `500ms`, `250us`, `100ns`) into `Duration`."""
    text = raw.strip().lower()
    for suffix, mult in (("ms", 1_000.0), ("us", 1.0), ("ns", 1e-3), ("s", 1_000_000.0)):
        if text.endswith(suffix):
            try:
                val = float(text[: -len(suffix)].strip())
            except ValueError:
                return Err(CliError(ExitCode.INPUT_ERROR, f"invalid budget {raw!r}"))
            if not math.isfinite(val) or val <= 0.0:
                return Err(CliError(ExitCode.INPUT_ERROR, f"non-positive budget {raw!r}"))
            return Ok(Duration(val * mult))
    return Err(CliError(ExitCode.INPUT_ERROR, f"invalid budget unit in {raw!r}"))


def parse_envelope(specs: tuple[str, ...]) -> Result[Envelope, CliError]:
    """Parses `--axis Name=lo..hi` or `--axis Name=N` entries into an `Envelope`."""
    axes: list[AxisRange] = []
    for raw in specs:
        if "=" not in raw:
            return Err(CliError(ExitCode.INPUT_ERROR, f"expected Name=lo..hi, got {raw!r}"))
        name, rhs = raw.split("=", 1)
        ax = name.strip()
        if not ax:
            return Err(CliError(ExitCode.INPUT_ERROR, f"empty axis name in {raw!r}"))
        if ".." in rhs:
            lo_s, hi_s = rhs.split("..", 1)
            try:
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
            except ValueError:
                return Err(CliError(ExitCode.INPUT_ERROR, f"invalid axis bounds in {raw!r}"))
            if lo < 1 or hi < lo:
                return Err(CliError(ExitCode.INPUT_ERROR, f"invalid range {lo}..{hi} in {raw!r}"))
            axes.append(AxisRange(ax, range(lo, hi + 1)))
        else:
            try:
                val = int(rhs.strip())
            except ValueError:
                return Err(CliError(ExitCode.INPUT_ERROR, f"invalid axis value in {raw!r}"))
            if val < 1:
                return Err(CliError(ExitCode.INPUT_ERROR, f"non-positive axis value in {raw!r}"))
            axes.append(AxisRange(ax, range(val, val + 1)))
    return Ok(Envelope(axes))


def parse_target(chips: int, sram_reserve: float) -> Result[Target, CliError]:
    """Validates chip count and `sram_reserve` in `[0, 1)` into `Target`."""
    if chips < 1:
        return Err(CliError(ExitCode.INPUT_ERROR, f"chips must be >= 1, got {chips}"))
    if not math.isfinite(sram_reserve) or not (0.0 <= sram_reserve < 1.0):
        return Err(CliError(ExitCode.INPUT_ERROR, f"invalid sram_reserve {sram_reserve!r}"))
    return Ok(Target(Machine(chips=chips), Compiler(sram_reserve=sram_reserve)))


def load_schedule(path: Path) -> Result[ScheduleIr, CliError]:
    """Loads and validates a canonical v1 `ScheduleIr` JSON file."""
    try:
        ir = ScheduleIr.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        return Err(CliError(ExitCode.INPUT_ERROR, f"schedule error ({path}): {exc}"))
    return ir.check().map_err(
        lambda v: CliError(ExitCode.INPUT_ERROR, f"invalid schedule ({v.rule}): {v.reason}")
    )


def load_visa(path: Path) -> Result[VisaIr, CliError]:
    """Loads an `OpId`-keyed `VisaIr` JSON file."""
    return load_visa_ir(path).map_err(
        lambda e: CliError(ExitCode.INPUT_ERROR, f"visa error ({e.path}): {e.reason}")
    )


def load_run_context(
    schedule: Path, visa: Path, axis: tuple[str, ...], budget: str, sram_reserve: float
) -> Result[RunContext, CliError]:
    """Loads and validates `(ScheduleIr, VisaIr, Envelope, Target, Duration)` in one call."""
    return load_schedule(schedule).bind(
        lambda sched: load_visa(visa).bind(
            lambda vis: parse_envelope(axis).bind(
                lambda env: parse_budget(budget).bind(
                    lambda bdg: parse_target(sched.chips, sram_reserve).map(
                        lambda tgt: RunContext(sched, vis, env, tgt, bdg)
                    )
                )
            )
        )
    )


def load_stage(path: Path) -> Result[ScheduleIr | VisaIr | RlIr, CliError]:
    """Loads a `ScheduleIr`, `VisaIr`, or `RlIr` JSON file via typed `StageProbe`."""
    try:
        probe = StageProbe.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        return Err(CliError(ExitCode.INPUT_ERROR, f"stage read error ({path}): {exc}"))
    if probe.schema_version is not None and probe.body is not None:
        return load_schedule(path)
    if probe.functions is not None:
        return load_visa(path)
    if probe.schema_id is not None or probe.commands is not None or probe.blocks is not None:
        return load_rl(path).map_err(
            lambda e: CliError(ExitCode.INPUT_ERROR, f"rlir error ({e.path}): {e.reason}")
        )
    return Err(CliError(ExitCode.INPUT_ERROR, f"unrecognized IR JSON format ({path})"))


def format_comparison(comp: Comparison) -> str:
    """Serializes `refine.compare.Comparison` through `CompareReport`."""
    return render_model(CompareReport.of(comp))


def format_diff(sd: StructuralDiff) -> str:
    """Serializes `refine.diff.StructuralDiff` through `DiffReport`."""
    return render_model(DiffReport.of(sd))
