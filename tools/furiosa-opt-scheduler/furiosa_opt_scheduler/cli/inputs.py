"""CLI exit codes, outcome containers, direct JSON serialization, and input converters."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Annotated, TypeVar

from cyclopts import Parameter, Token
from pydantic import Field, TypeAdapter, ValidationError

from ..cost import FloorScope
from ..ir import rl, visa
from ..ir.rl.schema import RL_SCHEMA_PREFIX, RlSchema
from ..ir.schedule import ScheduleIr
from ..ir.schema import InputModel
from ..machine import Duration
from ..refine import diff as refine_diff
from ..refine import fit as refine_fit
from ..refine import measure
from ..result import Err, Ok, Result
from ..search import AxisRange, Counterfactual, FloorHierarchy

__all__ = [
    "AnalysisOutcome", "AxisSpec", "Budget", "CliError", "CliJson", "CliOutput", "DEFAULT_SCOPE",
    "ExitCode", "IrDocument", "IrInput", "ProfileInput", "RenderedSchedule", "RlInput", "RunScope",
    "ScheduleInput", "VisaInput", "resolve_schedule", "serialize_json",
]  # fmt: skip


class ExitCode(IntEnum):
    """Process exit codes returned by the CLI."""

    OK, INPUT_ERROR, INFEASIBLE, VERIFICATION_FAILED = 0, 1, 2, 3
    DRIFT_DETECTED, UNKNOWN, MODEL_INVALID = 4, 5, 6


@dataclass(frozen=True, slots=True)
class CliError:
    """Typed CLI failure pairing an exit code with a diagnostic message."""

    code: ExitCode
    message: str


@dataclass(frozen=True, slots=True)
class RenderedSchedule:
    """Rendered Rust `forward<S: Sequencer>` schedule text with certified floor provenance."""

    text: str
    floor_scope: FloorScope = FloorScope.REALIZED
    floor_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class AnalysisOutcome:
    """Floor hierarchy paired with an optional counterfactual relaxation result."""

    hierarchy: FloorHierarchy | None
    counterfactual: Counterfactual | None


CliJson = AnalysisOutcome | refine_diff.StructuralDiff | refine_fit.FitResult | refine_fit.Verdict
CliOutput = RenderedSchedule | CliJson
IrDocument = ScheduleIr | visa.VisaIr | rl.RlIr


def serialize_json(value: CliJson) -> str:
    """Serializes a domain outcome directly to indented JSON with a trailing newline."""
    return TypeAdapter(type(value)).dump_json(value, indent=2).decode("utf-8") + "\n"


def resolve_schedule(source: ScheduleIr | None) -> Result[ScheduleIr, CliError]:
    """Returns `source` when provided or parses `ScheduleIr` JSON from stdin."""
    if source is not None:
        return Ok(source)
    try:
        return Ok(ScheduleIr.model_validate_json(sys.stdin.read()))
    except ValidationError as exc:
        return Err(CliError(ExitCode.INPUT_ERROR, f"schedule error (stdin): {exc}"))


class IrHeader(InputModel):
    """Top-level discriminator keys identifying `ScheduleIr`, `VisaIr`, or `RlIr` JSON."""

    schema_id: Annotated[RlSchema | str | None, Field(union_mode="left_to_right")] = Field(
        default=None, alias="schema"
    )
    family: str | None = None
    functions: dict[str, InputModel] | None = None


T = TypeVar("T")


class InputParsers:
    """Namespace of Cyclopts CLI input converters and file-reading parsers."""

    @staticmethod
    def token_param(fn: Callable[[str], T]) -> Parameter:
        def convert(target: object, tokens: Sequence[Token]) -> T:
            return fn(tokens[0].value)

        return Parameter(converter=convert, n_tokens=1, accepts_keys=False)

    @staticmethod
    def read_text(path: Path, label: str) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"{label} error ({path}): {exc}") from exc

    @classmethod
    def schedule(cls, raw: str) -> ScheduleIr:
        path = Path(raw)
        try:
            return ScheduleIr.model_validate_json(cls.read_text(path, "schedule"))
        except ValidationError as exc:
            raise ValueError(f"schedule error ({path}): {exc}") from exc

    @staticmethod
    def visa(raw: str) -> visa.VisaIr:
        if isinstance(res := visa.load(Path(raw)), Err):
            raise ValueError(f"visa error ({res.error.path}): {res.error.reason}")
        return res.value

    @staticmethod
    def rl(raw: str) -> rl.RlIr:
        if isinstance(res := rl.load(Path(raw)), Err):
            raise ValueError(f"rlir error ({res.error.path}): {res.error.reason}")
        return res.value

    @classmethod
    def profile(cls, raw: str) -> measure.Measurement:
        if isinstance(res := measure.parse(cls.read_text(Path(raw), "profile")), Err):
            raise ValueError(f"profile error ({res.error.site}): {res.error.reason}")
        return res.value

    @classmethod
    def ir(cls, raw: str) -> IrDocument:
        path = Path(raw)
        try:
            hdr = IrHeader.model_validate_json(cls.read_text(path, "ir"))
        except ValidationError as exc:
            raise ValueError(f"ir header error ({path}): {exc}") from exc
        if isinstance(hdr.schema_id, RlSchema) or (
            hdr.schema_id is not None and hdr.schema_id.startswith(RL_SCHEMA_PREFIX)
        ):
            return cls.rl(raw)
        if hdr.functions is not None:
            return cls.visa(raw)
        if hdr.family is not None:
            return cls.schedule(raw)
        raise ValueError(f"unrecognized IR schema in {path}")

    @staticmethod
    def axis(target: object, tokens: Sequence[Token]) -> tuple[AxisRange, ...]:
        out: list[AxisRange] = []
        for tok in tokens:
            if "=" not in tok.value:
                raise ValueError(f"invalid axis spec {tok.value!r}; expected NAME=LO..HI or NAME=N")
            name, bounds = tok.value.split("=", 1)
            if not name:
                raise ValueError(f"empty axis name in {tok.value!r}")
            lo_s, hi_s = bounds.split("..", 1) if ".." in bounds else (bounds, bounds)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"axis {name!r} lower bound {lo} > upper bound {hi}")
            out.append(AxisRange(name, range(lo, hi + 1)))
        return tuple(out)


ScheduleInput = Annotated[ScheduleIr, InputParsers.token_param(InputParsers.schedule)]
VisaInput = Annotated[visa.VisaIr, InputParsers.token_param(InputParsers.visa)]
RlInput = Annotated[rl.RlIr, InputParsers.token_param(InputParsers.rl)]
ProfileInput = Annotated[measure.Measurement, InputParsers.token_param(InputParsers.profile)]
IrInput = Annotated[IrDocument, InputParsers.token_param(InputParsers.ir)]
Budget = Annotated[Duration, InputParsers.token_param(Duration.parse)]
AxisSpec = Annotated[
    tuple[AxisRange, ...],
    Parameter(name="--axis", converter=InputParsers.axis, n_tokens=1, accepts_keys=False),
]


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class RunScope:
    """Axis envelope and compiler SRAM headroom reserve for CLI commands."""

    axis: AxisSpec = ()
    sram_reserve: float = 0.0


DEFAULT_SCOPE = RunScope()
