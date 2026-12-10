"""Pydantic v2 ScheduleIr schema matching furiosa-opt-core ScheduleSpec and CLI bridge."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from ...ir.program import Program, SsaError
from ..space.cuts import CutCandidate

STRICT_CFG = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ScheduleContext = Literal["Main", "Sub", "Tdma", "Pdma"]
ScheduleTransfer = Literal["Noop", "Switch", "Tdma", "Pdma", "Hbm"]
ScheduleQuant = Literal["Bf16", "Fp8", "Nvfp4"]


def valid_ident(value: str) -> str:
    if not IDENT_RE.match(value):
        raise ValueError(f"invalid Rust identifier: {value!r}")
    return value


def valid_binding(value: str) -> str:
    valid_ident(value.removeprefix("mut "))
    return value


def valid_nonempty(value: str) -> str:
    if not value.strip() or "\n" in value:
        raise ValueError(f"must be non-empty single line, got {value!r}")
    return value


def sanitize_ident(raw: str, prefix: str = "v") -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    if not clean or clean[0].isdigit():
        return f"{prefix}_{clean}" if clean else prefix
    return clean


RustIdent = Annotated[str, AfterValidator(valid_ident)]
RustBinding = Annotated[str, AfterValidator(valid_binding)]
NonEmptyStr = Annotated[str, AfterValidator(valid_nonempty)]


class ScheduleParam(BaseModel):
    model_config = STRICT_CFG
    name: RustIdent
    ty: NonEmptyStr


class ScheduleMapping(BaseModel):
    model_config = STRICT_CFG
    name: RustIdent
    sequence: NonEmptyStr
    chip: NonEmptyStr
    cluster: NonEmptyStr
    slice: NonEmptyStr
    in_slice: NonEmptyStr


class RunStmt(BaseModel):
    model_config = STRICT_CFG
    kind: Literal["Run"] = "Run"
    bind: RustBinding
    path: NonEmptyStr
    context: ScheduleContext
    transfer: ScheduleTransfer
    quantization: ScheduleQuant | None = None
    state_expr: NonEmptyStr
    args: list[str]


class ConvertStmt(BaseModel):
    model_config = STRICT_CFG
    kind: Literal["Convert"] = "Convert"
    bind: RustBinding
    from_map: NonEmptyStr
    to_map: NonEmptyStr
    transfer: ScheduleTransfer
    arg: NonEmptyStr


class BeginStmt(BaseModel):
    model_config = STRICT_CFG
    kind: Literal["Begin"] = "Begin"
    bind: RustBinding
    state_bind: RustBinding
    path: NonEmptyStr
    context: ScheduleContext
    args: list[str]


class ForStmt(BaseModel):
    model_config = STRICT_CFG
    kind: Literal["For"] = "For"
    var: RustIdent
    bound: NonEmptyStr
    body: list[ScheduleStmt]


class BranchStmt(BaseModel):
    model_config = STRICT_CFG
    kind: Literal["Branch"] = "Branch"
    cond: NonEmptyStr
    then_body: list[ScheduleStmt]
    else_body: list[ScheduleStmt] = Field(default_factory=list)


ScheduleStmt = Annotated[
    RunStmt | ConvertStmt | BeginStmt | ForStmt | BranchStmt, Field(discriminator="kind")
]
ForStmt.model_rebuild()
BranchStmt.model_rebuild()


class ScheduleIr(BaseModel):
    model_config = STRICT_CFG
    fn_name: RustIdent
    model_type: NonEmptyStr
    state_type: NonEmptyStr
    result_type: str | None = None
    params: list[ScheduleParam] = Field(default_factory=list)
    mappings: list[ScheduleMapping] = Field(default_factory=list)
    stmts: list[ScheduleStmt]
    result: str


def parse_schedule_json(text: str) -> ScheduleIr:
    try:
        return ScheduleIr.model_validate_json(text)
    except ValidationError as exc:
        raise SsaError(f"invalid schedule IR JSON: {exc}") from exc


def emit_rust_via_core_cli(ir: ScheduleIr, *, core_cli: str | Path | None = None) -> str:
    exe = (
        str(core_cli)
        if core_cli is not None
        else (os.environ.get("FURIOSA_OPT_CORE_BIN") or shutil.which("furiosa-opt-core"))
    )
    if not exe:
        raise SsaError(
            "furiosa-opt-core CLI not found; set FURIOSA_OPT_CORE_BIN, PATH, or core_cli"
        )
    proc = subprocess.run(
        [exe],
        input=ir.model_dump_json(exclude_none=True),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SsaError(f"furiosa-opt-core failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def build_schedule_ir(
    program: Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
) -> ScheduleIr:
    from .schedule_lower import lower_program_to_schedule_ir

    return lower_program_to_schedule_ir(
        program, chosen, domains, op_order=op_order, edge_bridges=edge_bridges
    )


def emit_schedule_json(
    program: Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
) -> str:
    return build_schedule_ir(
        program, chosen, domains, op_order=op_order, edge_bridges=edge_bridges
    ).model_dump_json(indent=2, exclude_none=True)


from .schedule_lower import collect_level_cuts as collect_level_cuts  # noqa: E402
