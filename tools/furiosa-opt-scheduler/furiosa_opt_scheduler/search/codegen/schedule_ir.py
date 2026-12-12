"""Pydantic v2 ScheduleIr schema matching furiosa-opt-core ScheduleSpec and CLI bridge."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...ir import program as ir
from ..space.cuts import CutCandidate
from .mapping_expr import (
    SPACE_PREFIX as SPACE_PREFIX,
    collect_level_cuts as collect_level_cuts,
    format_mapping_fields,
    same_grid,
)

STRICT_CFG = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
ScheduleContext = Literal["Main", "Sub", "Tdma", "Pdma"]
ScheduleTransfer = Literal["Noop", "Switch", "Tdma", "Pdma", "Hbm"]
ScheduleQuant = Literal["Bf16", "Fp8", "Nvfp4"]
RustIdent = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
RustBinding = Annotated[str, Field(pattern=r"^(?:mut )?[A-Za-z_][A-Za-z0-9_]*$")]
NonEmptyStr = Annotated[str, Field(min_length=1, pattern=r"^[^\n]*\S[^\n]*$")]
RUST_RESERVED = frozenset(
    "device model state as async await break const continue crate dyn else enum extern false "
    "fn for if impl in let loop match mod move mut pub ref return self Self static struct "
    "super trait true type unsafe use where while".split()
)
BRIDGE_TO_TRANSFER: dict[str, ScheduleTransfer] = {
    **dict.fromkeys(("noop",), "Noop"),
    **dict.fromkeys(
        ("switch", "switchmain", "switchsub", "directtu", "packedp2", "twostepswitch"), "Switch"
    ),
    **dict.fromkeys(("tdma", "sramtdma", "dmagather", "dmastore", "switchregroupstore"), "Tdma"),
    **dict.fromkeys(("pdma", "collective"), "Pdma"),
    **dict.fromkeys(("hbm", "hbmrepack"), "Hbm"),
}


class OpMethod(NamedTuple):
    context: ScheduleContext
    quantization: ScheduleQuant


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
    assign: Literal[True] | None = None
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
    assign: Literal[True] | None = None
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
    transfer: ScheduleTransfer | None = None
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


class ScheduleIr(BaseModel):
    model_config = STRICT_CFG
    fn_name: RustIdent
    model_type: NonEmptyStr
    state_type: NonEmptyStr
    result_type: NonEmptyStr | None = None
    params: list[ScheduleParam] = Field(default_factory=list)
    mappings: list[ScheduleMapping] = Field(default_factory=list)
    stmts: list[ScheduleStmt]
    result: str


ForStmt.model_rebuild()
BranchStmt.model_rebuild()
ScheduleIr.model_rebuild()


def sanitize_ident(raw: str, prefix: str = "v") -> str:
    snaked = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw).lower()
    clean = re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]+", "_", snaked).strip("_")) or prefix
    return f"{prefix}_{clean}" if (clean[0].isdigit() or clean in RUST_RESERVED) else clean


def sanitize_path(raw: str) -> str:
    return ".".join(sanitize_ident(seg, "op") for seg in raw.split(".") if seg) or "op"


def mapping_spec(
    tpl: ir.ShapeTemplate,
    tile_rows: int,
    ts: ir.TensorSpec | None = None,
    *,
    chips: int = 1,
) -> ScheduleMapping:
    return ScheduleMapping(**format_mapping_fields(tpl, tile_rows, ts, chips=chips)._asdict())


def resolve_transfer(
    raw: str | None, src: ScheduleMapping, dst: ScheduleMapping, *, pdma: bool = False
) -> ScheduleTransfer:
    if pdma or src.chip != dst.chip:
        return "Pdma"
    s_h, d_h = src.cluster == "1" == src.slice, dst.cluster == "1" == dst.slice
    sw = (
        not s_h
        and not d_h
        and same_grid(src.cluster, src.slice, src.name, dst.cluster, dst.slice, dst.name)
    )
    if raw is not None:
        key = raw.strip().lower().replace("_", "").replace("-", "")
        if key in BRIDGE_TO_TRANSFER and (x := BRIDGE_TO_TRANSFER[key]) != "Noop":
            if (x == "Switch" and not sw) or (x == "Hbm" and not (s_h and d_h)):
                return "Hbm" if (s_h and d_h) else "Tdma"
            return x
    if src == dst:
        return "Noop"
    return "Tdma" if s_h != d_h else ("Hbm" if s_h else ("Switch" if sw else "Tdma"))


def collect_referenced_mappings(
    stmts: Sequence[ScheduleStmt],
    params: Sequence[ScheduleParam],
    result_type: str | None = None,
) -> set[str]:
    used: set[str] = set()
    stack = list(stmts)
    while stack:
        st = stack.pop()
        if isinstance(st, ConvertStmt):
            used.add(st.from_map)
            used.add(st.to_map)
        elif isinstance(st, ForStmt):
            stack.extend(st.body)
        elif isinstance(st, BranchStmt):
            stack.extend(st.then_body)
            stack.extend(st.else_body)
    texts = [p.ty for p in params]
    if result_type:
        texts.append(result_type)
    for txt in texts:
        used.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", txt))
    return used


def prune_unused_mappings(spec: ScheduleIr) -> ScheduleIr:
    used = collect_referenced_mappings(spec.stmts, spec.params, spec.result_type)
    kept = [m for m in spec.mappings if m.name in used]
    return spec if len(kept) == len(spec.mappings) else spec.model_copy(update={"mappings": kept})


def collect_used_vids(program: ir.Program) -> set[int]:
    used = {v for o in program.active_ops() for v in o.inputs} | set(program.outputs)
    stack = list(program.nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, ir.Fold):
            used.update(node.init)
        elif isinstance(node, ir.Branch):
            for arm in node.arms:
                if arm.active:
                    used.update(arm.outputs)
        for blk in ir.child_blocks(node, active_only=True):
            stack.extend(blk)
    return used


def parse_schedule_json(text: str) -> ScheduleIr:
    try:
        return ScheduleIr.model_validate_json(text)
    except ValidationError as exc:
        raise ir.SsaError(f"invalid schedule IR JSON: {exc}") from exc


def emit_rust_via_core_cli(spec: ScheduleIr, *, core_cli: str | Path | None = None) -> str:
    exe = (
        str(core_cli)
        if core_cli is not None
        else (os.environ.get("FURIOSA_OPT_CORE_BIN") or shutil.which("furiosa-opt-core"))
    )
    if not exe:
        raise ir.SsaError(
            "furiosa-opt-core CLI not found; set FURIOSA_OPT_CORE_BIN, PATH, or core_cli"
        )
    proc = subprocess.run(
        [exe],
        input=spec.model_dump_json(exclude_none=True),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ir.SsaError(
            f"furiosa-opt-core failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def build_schedule_ir(
    program: ir.Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
    chips: int | None = None,
    opts: object | None = None,
) -> ScheduleIr:
    from .module_groups import extract_weight_fields
    from .module_lift import EmitOptions
    from .schedule_lower import SpecLowerer
    from .schedule_verify import verify_schedule_ir

    eo = opts if isinstance(opts, EmitOptions) else EmitOptions()
    spec = SpecLowerer(
        program, chosen, domains, op_order=op_order, edge_bridges=edge_bridges, chips=chips, opts=eo
    ).build()
    forbid_raw = eo.module_lift and bool(extract_weight_fields(program))
    if errs := verify_schedule_ir(spec, forbid_raw_visa_paths=forbid_raw):
        msg = "; ".join(errs[:4])
        raise ir.SsaError(f"invalid generated ScheduleIr for {program.name!r}: {msg}")
    return spec


def emit_schedule_json(
    program: ir.Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
    chips: int | None = None,
) -> str:
    return build_schedule_ir(
        program, chosen, domains, op_order=op_order, edge_bridges=edge_bridges, chips=chips
    ).model_dump_json(indent=2, exclude_none=True)
