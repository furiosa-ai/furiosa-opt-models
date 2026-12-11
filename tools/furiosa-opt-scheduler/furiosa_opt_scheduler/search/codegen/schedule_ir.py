"""Pydantic v2 ScheduleIr schema matching furiosa-opt-core ScheduleSpec and CLI bridge."""

from __future__ import annotations

import math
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
SPACE_PREFIX: dict[ir.Space, str] = {
    ir.Space.HBM: "Hbm",
    ir.Space.DM: "Dm",
    ir.Space.UNKNOWN: "Dm",
    ir.Space.TRF: "Trf",
    ir.Space.VRF: "Vrf",
}
BRIDGE_TO_TRANSFER: dict[str, ScheduleTransfer] = {
    **dict.fromkeys(("noop",), "Noop"),
    **dict.fromkeys(
        ("switch", "switchmain", "switchsub", "directtu", "packedp2", "twostepswitch"), "Switch"
    ),
    **dict.fromkeys(("tdma", "sramtdma", "dmagather", "dmastore"), "Tdma"),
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


def collect_level_cuts(templates: Sequence[ir.ShapeTemplate], level: str) -> list[ir.AxisCut]:
    by_axis: dict[str, ir.AxisCut] = {}
    for tpl in templates:
        for cut in tpl.cuts:
            prev = by_axis.get(cut.axis)
            if cut.level == level and (prev is None or cut.factor > prev.factor):
                by_axis[cut.axis] = cut
    return list(by_axis.values())


def mapping_spec(
    tpl: ir.ShapeTemplate,
    tile_rows: int,
    ts: ir.TensorSpec | None = None,
    *,
    chips: int = 1,
) -> ScheduleMapping:
    seq = max(1, math.prod((c.factor for c in collect_level_cuts((tpl,), "time")), start=1))
    chip_cuts = collect_level_cuts((tpl,), "chip")
    chip = max(1, math.prod((c.factor for c in chip_cuts), start=1)) if chip_cuts else max(1, chips)
    if tpl.space == ir.Space.HBM:
        cluster, sl, pfx = 1, 1, "Hbm"
    else:
        act = max(1, min(512, tpl.active_slices))
        cl_p = math.prod((c.factor for c in collect_level_cuts((tpl,), "cluster")), start=1)
        pe_p = max(
            1, min(4, math.prod((c.factor for c in collect_level_cuts((tpl,), "pe")), start=1))
        )
        sl_p = pe_p * math.prod((c.factor for c in collect_level_cuts((tpl,), "slice")), start=1)
        cluster = 2 if (cl_p >= 2 or act > 256 or sl_p > 256) else 1
        sl = min(
            256,
            max(1, math.ceil(sl_p / cluster))
            if sl_p > 256
            else (sl_p if sl_p > 1 else max(1, act // cluster)),
        )
        pfx = SPACE_PREFIX[tpl.space]
    dims = tpl.dims or (tuple(ts.axes.items()) if ts is not None else ())
    nb = tpl.nbytes or (ts.nbytes if ts is not None else 0)
    total = (
        math.prod((max(1, s) for _, s in dims), start=1)
        if dims
        else (max(1, int(nb / ir.dtype_bytes(tpl.dtype))) if nb > 0 else max(1, tile_rows))
    )
    if (
        tpl.space != ir.Space.HBM
        and (rows := next((s for ax, s in dims if ax in ("Rows", "M", "B", "D0")), 0)) > 0
    ):
        total = math.ceil(total * min(rows, tile_rows) / rows)
    in_sl = max(1, math.ceil(total / (seq * chip * cluster * sl)))
    return ScheduleMapping(
        name=f"{pfx}S{seq}C{chip}K{cluster}P{sl}I{in_sl}",
        sequence=str(seq),
        chip=str(chip),
        cluster=str(cluster),
        slice=str(sl),
        in_slice=str(in_sl),
    )


def resolve_transfer(
    raw: str | None, src: ScheduleMapping, dst: ScheduleMapping, *, pdma: bool = False
) -> ScheduleTransfer:
    if pdma or src.chip != dst.chip:
        return "Pdma"
    if raw is not None:
        key = raw.strip().lower().replace("_", "").replace("-", "")
        if key in BRIDGE_TO_TRANSFER and BRIDGE_TO_TRANSFER[key] != "Noop":
            return BRIDGE_TO_TRANSFER[key]
    if src == dst:
        return "Noop"
    src_hbm = src.cluster == "1" and src.slice == "1"
    dst_hbm = dst.cluster == "1" and dst.slice == "1"
    return "Tdma" if src_hbm != dst_hbm else ("Hbm" if src_hbm else "Switch")


def collect_used_vids(program: ir.Program) -> set[int]:
    used = {v for o in program.active_ops() for v in o.inputs}
    stack = list(program.nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, ir.Fold):
            used.update(node.init)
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
    from .module_lift import EmitOptions
    from .schedule_lower import SpecLowerer

    eo = opts if isinstance(opts, EmitOptions) else EmitOptions()
    return SpecLowerer(
        program, chosen, domains, op_order=op_order, edge_bridges=edge_bridges, chips=chips, opts=eo
    ).build()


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
