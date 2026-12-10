"""Pydantic v2 ScheduleIr JSON schema, solver lowering, and furiosa-opt-core CLI bridge."""

from __future__ import annotations

import math
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ...ir.program import (
    AxisCut,
    Engine as IrEngine,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
)
from ..space.cuts import CutCandidate, infer_rows

STRICT_CFG = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
ScheduleContext = Literal["Main", "Sub", "Tdma", "Pdma"]
ScheduleTransfer = Literal["Noop", "Switch", "Tdma", "Pdma", "Hbm"]
ScheduleQuant = Literal["Bf16", "Fp8", "Nvfp4"]
ScheduleMemory = Literal["Hbm", "Dm", "Trf", "Vrf"]

SPACE_TO_MEM: dict[Space, ScheduleMemory] = {
    Space.HBM: "Hbm",
    Space.DM: "Dm",
    Space.UNKNOWN: "Dm",
    Space.TRF: "Trf",
    Space.VRF: "Vrf",
}
BRIDGE_TO_TRANSFER: dict[str, ScheduleTransfer] = {
    "noop": "Noop",
    "switch": "Switch",
    "switchmain": "Switch",
    "switchsub": "Switch",
    "directtu": "Switch",
    "packedp2": "Switch",
    "twostepswitch": "Switch",
    "tdma": "Tdma",
    "sramtdma": "Tdma",
    "dmagather": "Tdma",
    "dmastore": "Tdma",
    "pdma": "Pdma",
    "collective": "Pdma",
    "hbm": "Hbm",
    "hbmrepack": "Hbm",
}


class ScheduleMapping(BaseModel):
    model_config = STRICT_CFG
    memory: ScheduleMemory
    chip: int = Field(ge=1)
    cluster: int = Field(ge=1, le=2)
    pe: int = Field(ge=1, le=4)
    slice_factor: int = Field(ge=1, le=64)
    tile_rows: int = Field(ge=1)
    depth: int = Field(ge=1, le=3)
    sram_pages: int = Field(ge=0, le=16)

    @model_validator(mode="after")
    def check_slice_product(self) -> ScheduleMapping:
        if self.cluster * self.pe * self.slice_factor > 512:
            raise ValueError("cluster * pe * slice_factor exceeds 512")
        return self


class ScheduleParam(BaseModel):
    model_config = STRICT_CFG
    name: str
    mapping: ScheduleMapping


class ScheduleOp(BaseModel):
    model_config = STRICT_CFG
    op: str
    context: ScheduleContext
    transfer: ScheduleTransfer
    quantization: ScheduleQuant
    mapping: ScheduleMapping
    args: list[str]
    order: int = Field(ge=0)


class ScheduleIr(BaseModel):
    model_config = STRICT_CFG
    program: str
    params: list[ScheduleParam]
    ops: list[ScheduleOp]


def collect_level_cuts(templates: Sequence[ShapeTemplate], level: str) -> list[AxisCut]:
    by_axis: dict[str, AxisCut] = {}
    for tpl in templates:
        for cut in tpl.cuts:
            prev = by_axis.get(cut.axis)
            if cut.level == level and (prev is None or cut.factor > prev.factor):
                by_axis[cut.axis] = cut
    return list(by_axis.values())


def mapping_from_template(tpl: ShapeTemplate, tile_rows: int, depth: int) -> ScheduleMapping:
    active = max(1, min(512, tpl.active_slices))
    chip = max(1, math.prod((c.factor for c in collect_level_cuts((tpl,), "chip")), start=1))
    cl_p = math.prod((c.factor for c in collect_level_cuts((tpl,), "cluster")), start=1)
    pe = max(1, min(4, math.prod((c.factor for c in collect_level_cuts((tpl,), "pe")), start=1)))
    sl = max(1, math.prod((c.factor for c in collect_level_cuts((tpl,), "slice")), start=1))
    cluster = 2 if (cl_p >= 2 or active > 256) else 1
    while sl > 64 and pe * 2 <= 4:
        sl, pe = max(1, math.ceil(sl / 2)), pe * 2
    pages = 0
    if tpl.space == Space.DM and tpl.nbytes > 0:
        rows = next((s for ax, s in tpl.dims if ax in ("Rows", "M", "B", "D0")), 0)
        tb = math.ceil(tpl.nbytes * min(rows, tile_rows) / rows) if rows > 0 else tpl.nbytes
        per_sl = math.ceil(tb / max(1, min(tpl.active_slices, 512)))
        pages = min(16, max(1, math.ceil((per_sl * depth) / 32_768)))
    return ScheduleMapping(
        memory=SPACE_TO_MEM[tpl.space],
        chip=chip,
        cluster=cluster,
        pe=pe,
        slice_factor=min(64, sl),
        tile_rows=max(1, tile_rows),
        depth=min(3, max(1, depth)),
        sram_pages=pages,
    )


def op_context_and_quant(op: Op, cand: CutCandidate) -> tuple[ScheduleContext, ScheduleQuant]:
    engs = {s.engine for s in cand.steps}
    if IrEngine.MAIN in engs:
        ctx: ScheduleContext = "Main"
    elif IrEngine.SUB in engs:
        ctx = "Sub"
    elif IrEngine.COLLECTIVE in engs or op.role == OpRole.PCIE:
        ctx = "Pdma"
    else:
        ctx = "Tdma" if IrEngine.DMA in engs else "Main"
    ref = cand.in_cuts[1] if len(cand.in_cuts) >= 2 else (cand.in_cuts[0] if cand.in_cuts else None)
    dt, sh = ref.dtype.lower().strip() if ref else "bf16", op.shape
    if (sh and sh.fp4) or dt in ("fp4", "f4", "e2m1"):
        quant: ScheduleQuant = "Nvfp4"
    elif (sh and sh.fp8) or dt in ("fp8", "f8", "e4m3", "e5m2"):
        quant = "Fp8"
    else:
        quant = "Bf16"
    return ctx, quant


def edge_transfer(
    op_name: str,
    n_inputs: int,
    edge_bridges: Mapping[str, str],
    in_maps: Sequence[ScheduleMapping],
    out_map: ScheduleMapping,
) -> ScheduleTransfer:
    for port in range(n_inputs):
        raw = edge_bridges.get(f"{op_name}:{port}")
        if raw is not None:
            key = raw.strip().lower().replace("_", "").replace("-", "")
            if key in BRIDGE_TO_TRANSFER and BRIDGE_TO_TRANSFER[key] != "Noop":
                return BRIDGE_TO_TRANSFER[key]
    for src in in_maps:
        if src == out_map:
            continue
        if src.chip != out_map.chip:
            return "Pdma"
        if "Hbm" in (src.memory, out_map.memory):
            return "Hbm" if src.memory != out_map.memory else "Tdma"
        return "Switch" if src.memory == out_map.memory == "Dm" else "Tdma"
    return "Noop"


def build_schedule_ir(
    program: Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
) -> ScheduleIr:
    by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
    bridges = edge_bridges or {}
    act_ops = list(program.active_ops())
    rank = {nm: i for i, nm in enumerate(op_order or ())}
    ordered = sorted(act_ops, key=lambda o: rank.get(o.name, len(rank)))
    env_name: dict[int, str] = {}
    env_map: dict[int, ScheduleMapping] = {}
    params: list[ScheduleParam] = []
    for vid in program.inputs:
        ts = program.tensors.get(vid)
        p_name = ts.name if ts is not None else f"in_{vid}"
        tpl = (
            ShapeTemplate(
                ts.space, ts.dtype, tuple(ts.axes.items()), (), 512, 256, False, ts.nbytes or None
            )
            if ts is not None
            else ShapeTemplate(Space.HBM)
        )
        pm = mapping_from_template(tpl, infer_rows(ts), 1)
        params.append(ScheduleParam(name=p_name, mapping=pm))
        env_name[vid], env_map[vid] = p_name, pm
    ops: list[ScheduleOp] = []
    for idx, op in enumerate(ordered):
        if (cand := by_op.get(op.name, {}).get(chosen.get(op.name, ""))) is None:
            raise SsaError(f"missing chosen candidate for op {op.name!r}")
        tr, dep = max(1, cand.tile_rows), min(3, max(1, cand.buffering))
        out_tpl = cand.out_cuts[0] if cand.out_cuts else ShapeTemplate(Space.DM)
        out_m = mapping_from_template(out_tpl, tr, dep)
        in_maps = [env_map[v] for v in op.inputs if v in env_map]
        args = [env_name.get(v, f"v{v}") for v in op.inputs]
        ctx, quant = op_context_and_quant(op, cand)
        xfer = edge_transfer(op.name, len(op.inputs), bridges, in_maps, out_m)
        ops.append(
            ScheduleOp(
                op=op.name,
                context=ctx,
                transfer=xfer,
                quantization=quant,
                mapping=out_m,
                args=args,
                order=idx,
            )
        )
        for port, vid in enumerate(op.outputs):
            pm = (
                mapping_from_template(cand.out_cuts[port], tr, dep)
                if port < len(cand.out_cuts)
                else out_m
            )
            env_name[vid], env_map[vid] = op.name, pm
    return ScheduleIr(program=program.name, params=params, ops=ops)


def parse_schedule_json(text: str) -> ScheduleIr:
    try:
        return ScheduleIr.model_validate_json(text)
    except ValidationError as exc:
        raise SsaError(f"invalid schedule IR JSON: {exc}") from exc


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
    ).model_dump_json(indent=2)


def emit_rust_via_core_cli(ir: ScheduleIr, *, cli_path: str | Path | None = None) -> str:
    exe = str(cli_path) if cli_path is not None else shutil.which("furiosa-opt-core")
    if not exe:
        raise SsaError("furiosa-opt-core CLI not found on PATH; emit JSON or pass cli_path")
    proc = subprocess.run(
        [exe, "schedule-rust"],
        input=ir.model_dump_json(),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SsaError(f"furiosa-opt-core failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout
