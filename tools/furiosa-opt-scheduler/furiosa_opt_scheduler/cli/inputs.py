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

from .. import refine
from ..cost import FloorScope
from ..ir import rl, visa
from ..ir.rl.schema import RL_SCHEMA_PREFIX, RlSchema
from ..ir.schedule import ScheduleIr, SsaSchedule, to_schedule_ir
from ..ir.schema import InputModel
from ..machine import Duration
from ..result import Err, Ok, Result
from ..search import AxisRange, Counterfactual, FloorHierarchy

__all__ = [
    "AnalysisOutcome", "AxisSpec", "Budget", "CertifiedOutcome", "CliError", "CliJson",
    "CliOutput", "DEFAULT_SCOPE", "ExitCode", "IrDocument", "IrInput", "LoadedSchedule",
    "ProfileInput", "RefineOutcome", "RenderedSchedule", "RlInput", "RunScope", "ScheduleArg",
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
class LoadedSchedule:
    """Normalized `ScheduleIr` paired with optional canonical v1 `SsaSchedule`."""

    schedule: ScheduleIr
    ssa: SsaSchedule | None = None


@dataclass(frozen=True, slots=True)
class RenderedSchedule:
    """Rendered Rust `Sequencer` text with floor provenance and optional v1 SSA JSON."""

    text: str
    floor_scope: FloorScope = FloorScope.REALIZED
    floor_ratio: float | None = None
    ssa_json: str | None = None


@dataclass(frozen=True, slots=True)
class CertifiedOutcome:
    """Independent TCB certification summary returned by `scheduler certify`."""

    optimal: bool
    floor_scope: FloorScope
    floor_ratio: float
    dual_lower: float
    primal_upper: float


@dataclass(frozen=True, slots=True)
class AnalysisOutcome:
    """Floor hierarchy paired with an optional counterfactual relaxation result."""

    hierarchy: FloorHierarchy | None
    counterfactual: Counterfactual | None


@dataclass(frozen=True, slots=True)
class RefineOutcome:
    """Stages 2-4 conservation diff, residuals, bounded fit, and optional re-solve."""

    diff: refine.diff.StructuralDiff
    fit: refine.fit.FitResult
    stage2_residual: refine.error.SignedInterval
    stage3_residual: refine.error.SignedInterval
    stage4_residual: refine.error.SignedInterval
    suboptimality: Duration
    re_solved: bool = False
    floor_ratio: float | None = None


CliJson = (
    AnalysisOutcome | CertifiedOutcome | RefineOutcome
    | refine.diff.StructuralDiff | refine.fit.FitResult | refine.fit.Verdict
)  # fmt: skip
CliOutput = RenderedSchedule | CliJson
IrDocument = ScheduleIr | visa.VisaIr | rl.RlIr
ScheduleArg = LoadedSchedule | ScheduleIr | SsaSchedule


def serialize_json(value: CliJson) -> str:
    """Serializes a domain outcome directly to indented JSON with a trailing newline."""
    return TypeAdapter(type(value)).dump_json(value, indent=2).decode("utf-8") + "\n"


def resolve_schedule(source: ScheduleArg | None) -> Result[LoadedSchedule, CliError]:
    """Normalizes `LoadedSchedule`/`ScheduleIr`/`SsaSchedule` or parses JSON from stdin."""
    match source:
        case LoadedSchedule():
            return Ok(source)
        case SsaSchedule():
            return Ok(LoadedSchedule(to_schedule_ir(source), source))
        case ScheduleIr():
            return Ok(LoadedSchedule(source, None))
        case None:
            try:
                return Ok(InputParsers.parse_schedule_text(sys.stdin.read(), "stdin"))
            except ValueError as exc:
                return Err(CliError(ExitCode.INPUT_ERROR, str(exc)))


class IrHeader(InputModel):
    """Top-level discriminator keys identifying v1 `SsaSchedule`, `ScheduleIr`, `VisaIr`, `RlIr`."""

    schema_version: int | None = None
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
            del target
            return fn(tokens[0].value)

        return Parameter(converter=convert, n_tokens=1, accepts_keys=False)

    @staticmethod
    def read_text(path: Path, label: str) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"{label} error ({path}): {exc}") from exc

    @staticmethod
    def parse_schedule_text(text: str, label: str) -> LoadedSchedule:
        try:
            if IrHeader.model_validate_json(text).schema_version == 1:
                ssa_doc = SsaSchedule.model_validate_json(text)
                return LoadedSchedule(to_schedule_ir(ssa_doc), ssa_doc)
            return LoadedSchedule(ScheduleIr.model_validate_json(text), None)
        except ValidationError as exc:
            raise ValueError(f"schedule error ({label}): {exc}") from exc

    @classmethod
    def schedule(cls, raw: str) -> LoadedSchedule:
        return cls.parse_schedule_text(cls.read_text(Path(raw), "schedule"), raw)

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
    def profile(cls, raw: str) -> refine.measure.Measurement:
        if isinstance(res := refine.measure.parse(cls.read_text(Path(raw), "profile")), Err):
            raise ValueError(f"profile error ({res.error.site}): {res.error.reason}")
        return res.value

    @classmethod
    def ir(cls, raw: str) -> IrDocument:
        try:
            hdr = IrHeader.model_validate_json(cls.read_text(Path(raw), "ir"))
        except ValidationError as exc:
            raise ValueError(f"ir header error ({raw}): {exc}") from exc
        sid = hdr.schema_id
        if isinstance(sid, RlSchema) or (sid is not None and sid.startswith(RL_SCHEMA_PREFIX)):
            return cls.rl(raw)
        if hdr.functions is not None:
            return cls.visa(raw)
        if hdr.schema_version == 1 or hdr.family is not None:
            return cls.schedule(raw).schedule
        raise ValueError(f"unrecognized IR schema in {raw}")

    @staticmethod
    def axis(target: object, tokens: Sequence[Token]) -> tuple[AxisRange, ...]:
        del target
        out: list[AxisRange] = []
        for tok in tokens:
            name, sep, bounds = tok.value.partition("=")
            if not sep or not name:
                raise ValueError(f"invalid axis spec {tok.value!r}; expected NAME=LO..HI or NAME=N")
            lo_s, hi_s = bounds.split("..", 1) if ".." in bounds else (bounds, bounds)
            if (lo := int(lo_s)) > (hi := int(hi_s)):
                raise ValueError(f"axis {name!r} lower bound {lo} > upper bound {hi}")
            out.append(AxisRange(name, range(lo, hi + 1)))
        return tuple(out)


ScheduleInput = Annotated[ScheduleArg, InputParsers.token_param(InputParsers.schedule)]
VisaInput = Annotated[visa.VisaIr, InputParsers.token_param(InputParsers.visa)]
RlInput = Annotated[rl.RlIr, InputParsers.token_param(InputParsers.rl)]
ProfileInput = Annotated[refine.measure.Measurement, InputParsers.token_param(InputParsers.profile)]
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
