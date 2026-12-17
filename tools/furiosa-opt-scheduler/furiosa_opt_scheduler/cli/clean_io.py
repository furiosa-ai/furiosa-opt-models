"""Clean CLI parsers, exit codes, and JSON serialization with zero legacy imports."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from pydantic import ValidationError

from ..ir.rl import RlIr
from ..ir.rl import load as load_rl
from ..ir.schedule.ir import ScheduleIr
from ..ir.visa.ir import VisaIr, load_visa_ir
from ..machine import Compiler, Duration, Machine
from ..refine.clean_diff import StructuralDiff
from ..refine.compare import Comparison
from ..result import Err, Ok, Result
from ..search.clean.certificate import Target
from ..search.clean.space.proof import AxisRange, Envelope

__all__ = [
    "CliError", "ExitCode", "RunContext", "dump_json", "format_comparison",
    "format_diff", "load_run_context", "load_schedule", "load_stage",
    "load_visa", "parse_budget", "parse_envelope", "parse_target",
]  # fmt: skip


class ExitCode(IntEnum):
    """Process exit codes returned by the clean CLI."""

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


def dump_json(payload: object) -> str:
    """Formats a JSON-compatible payload with deterministic indentation and trailing newline."""
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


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
    match ir.check():
        case Err(viol):
            return Err(
                CliError(ExitCode.INPUT_ERROR, f"invalid schedule ({viol.rule}): {viol.reason}")
            )
        case Ok(valid):
            return Ok(valid)


def load_visa(path: Path) -> Result[VisaIr, CliError]:
    """Loads an `OpId`-keyed `VisaIr` JSON file."""
    match load_visa_ir(path):
        case Err(err):
            return Err(CliError(ExitCode.INPUT_ERROR, f"visa error ({err.path}): {err.reason}"))
        case Ok(v):
            return Ok(v)


def load_run_context(
    schedule: Path, visa: Path, axis: tuple[str, ...], budget: str, sram_reserve: float
) -> Result[RunContext, CliError]:
    """Loads and validates `(ScheduleIr, VisaIr, Envelope, Target, Duration)` in one call."""
    if isinstance(s_res := load_schedule(schedule), Err):
        return s_res
    if isinstance(v_res := load_visa(visa), Err):
        return v_res
    if isinstance(e_res := parse_envelope(axis), Err):
        return e_res
    if isinstance(b_res := parse_budget(budget), Err):
        return b_res
    if isinstance(t_res := parse_target(s_res.value.chips, sram_reserve), Err):
        return t_res
    return Ok(RunContext(s_res.value, v_res.value, e_res.value, t_res.value, b_res.value))


def load_stage(path: Path) -> Result[ScheduleIr | VisaIr | RlIr, CliError]:
    """Loads a `ScheduleIr`, `VisaIr`, or `RlIr` JSON file by inspecting its top-level keys."""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return Err(CliError(ExitCode.INPUT_ERROR, f"stage read error ({path}): {exc}"))
    if not isinstance(obj, dict):
        return Err(CliError(ExitCode.INPUT_ERROR, f"stage root must be JSON object ({path})"))
    if "schema_version" in obj and "body" in obj:
        match load_schedule(path):
            case Ok(sched):
                return Ok(sched)
            case Err(err):
                return Err(err)
    if "functions" in obj:
        match load_visa(path):
            case Ok(v):
                return Ok(v)
            case Err(err):
                return Err(err)
    if "schema" in obj or "commands" in obj or "blocks" in obj:
        match load_rl(path):
            case Err(err):
                return Err(CliError(ExitCode.INPUT_ERROR, f"rlir error ({err.path}): {err.reason}"))
            case Ok(rl_ir):
                return Ok(rl_ir)
    return Err(CliError(ExitCode.INPUT_ERROR, f"unrecognized IR JSON format ({path})"))


def format_comparison(comp: Comparison) -> str:
    """Serializes `refine.compare.Comparison` to clean indented JSON."""
    return dump_json(
        {
            "total_predicted_lower_us": comp.total_predicted.lower.microseconds,
            "total_predicted_upper_us": comp.total_predicted.upper.microseconds,
            "total_measured_us": comp.total_measured_us,
            "unattributed_us": comp.unattributed_us,
            "ops": [
                {
                    "op_id": int(r.op_id),
                    "predicted_us": r.predicted_us,
                    "measured_us": r.measured_us,
                    "delta_us": r.delta_us,
                    "rel_error": r.rel_error,
                }
                for r in comp.ops
            ],
        }
    )


def format_diff(sd: StructuralDiff) -> str:
    """Serializes `refine.clean_diff.StructuralDiff` to clean indented JSON."""
    return dump_json(
        {
            "has_drift": sd.has_drift,
            "extra_hbm": [{"op_id": int(x.op_id), "bytes": x.bytes} for x in sd.extra_hbm],
            "extra_barriers": [{"op_id": int(x.op_id), "kind": x.kind} for x in sd.extra_barriers],
            "transfer_changes": [
                {"op_id": int(x.op_id), "upper": x.upper, "lower": x.lower}
                for x in sd.transfer_changes
            ],
            "overflow_pes": [
                {"pe": x.pe, "actual": x.actual, "limit": x.limit} for x in sd.overflow_pes
            ],
        }
    )
