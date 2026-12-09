"""Tagless-final Schedule schema, 4-constructor AST, and Mapping/Method builders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields

from ...ir.program import (
    AxisCut,
    Engine as IrEngine,
    Op,
    OpRole,
    ShapeTemplate,
    Space,
    SsaError,
    StrEnum,
)
from ..space.cuts import CutCandidate


class MemoryLevel(StrEnum):
    Hbm, Dm, Trf, Vrf = "Hbm", "Dm", "Trf", "Vrf"


class Engine(StrEnum):
    Main, Sub, Tdma, Pdma = "Main", "Sub", "Tdma", "Pdma"


class Quantization(StrEnum):
    Bf16, Fp8, Nvfp4 = "Bf16", "Fp8", "Nvfp4"


class Transfer(StrEnum):
    Noop, Switch, Tdma, Pdma, Hbm = "Noop", "Switch", "Tdma", "Pdma", "Hbm"


@dataclass(frozen=True, slots=True)
class SequenceMapping:
    tile_rows: int
    depth: int


@dataclass(frozen=True, slots=True)
class Mapping:
    memory: MemoryLevel
    chip: int
    cluster: int
    pe: int
    slice_factor: int
    sequence: SequenceMapping
    sram_pages: int


@dataclass(frozen=True, slots=True)
class Method:
    engine: Engine
    quantization: Quantization


@dataclass(frozen=True, slots=True)
class ParamBinding:
    name: str
    mapping: Mapping


@dataclass(frozen=True, slots=True)
class RunStmt:
    bind: str
    op: str
    mapping: Mapping
    method: Method
    args: Sequence[str]


@dataclass(frozen=True, slots=True)
class ConvertStmt:
    bind: str
    to_mapping: Mapping
    transfer: Transfer
    arg: str


@dataclass(frozen=True, slots=True)
class EachStmt:
    bind: str
    axis: str
    count: int
    init: str
    index_var: str
    carry_var: str
    body: ScheduleBlock


@dataclass(frozen=True, slots=True)
class ScheduleBlock:
    fn_name: str
    params: Sequence[ParamBinding]
    stmts: Sequence[ScheduleStmt]
    result: str


ScheduleStmt = RunStmt | ConvertStmt | EachStmt
ScheduleExpr = RunStmt | ConvertStmt | EachStmt | ScheduleBlock

SPACE_TO_MEM: dict[Space, MemoryLevel] = {
    Space.HBM: MemoryLevel.Hbm,
    Space.DM: MemoryLevel.Dm,
    Space.UNKNOWN: MemoryLevel.Dm,
    Space.TRF: MemoryLevel.Trf,
    Space.VRF: MemoryLevel.Vrf,
}
BRIDGE_TO_TRANSFER: dict[str, Transfer] = {
    "noop": Transfer.Noop,
    "switch": Transfer.Switch,
    "switchmain": Transfer.Switch,
    "switchsub": Transfer.Switch,
    "directtu": Transfer.Switch,
    "packedp2": Transfer.Switch,
    "twostepswitch": Transfer.Switch,
    "tdma": Transfer.Tdma,
    "sramtdma": Transfer.Tdma,
    "dmagather": Transfer.Tdma,
    "dmastore": Transfer.Tdma,
    "pdma": Transfer.Pdma,
    "collective": Transfer.Pdma,
    "hbm": Transfer.Hbm,
    "hbmrepack": Transfer.Hbm,
}


def validate_sequence_mapping(sequence: SequenceMapping) -> SequenceMapping:
    if sequence.tile_rows <= 0 or not (1 <= sequence.depth <= 3):
        raise SsaError(f"invalid SequenceMapping: {sequence}")
    return sequence


def validate_mapping(mapping: Mapping) -> Mapping:
    validate_sequence_mapping(mapping.sequence)
    if mapping.chip < 1 or mapping.cluster not in (1, 2) or not (1 <= mapping.pe <= 4):
        raise SsaError(f"invalid Mapping chip/cluster/pe: {mapping}")
    if not (1 <= mapping.slice_factor <= 64):
        raise SsaError(f"Mapping.slice_factor out of range 1..=64: {mapping.slice_factor}")
    if mapping.cluster * mapping.pe * mapping.slice_factor > 512:
        raise SsaError(f"Mapping cluster*pe*slice_factor exceeds 512: {mapping}")
    if not (0 <= mapping.sram_pages <= 16):
        raise SsaError(f"Mapping.sram_pages out of range 0..=16: {mapping.sram_pages}")
    return mapping


def collect_level_cuts(templates: Sequence[ShapeTemplate], level: str) -> list[AxisCut]:
    by_axis: dict[str, AxisCut] = {}
    for tpl in templates:
        for cut in tpl.cuts:
            prev = by_axis.get(cut.axis)
            if cut.level == level and (prev is None or cut.factor > prev.factor):
                by_axis[cut.axis] = cut
    return list(by_axis.values())


def mapping_from_template(tpl: ShapeTemplate, seq: SequenceMapping) -> Mapping:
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
        tb = math.ceil(tpl.nbytes * min(rows, seq.tile_rows) / rows) if rows > 0 else tpl.nbytes
        per_sl = math.ceil(tb / max(1, min(tpl.active_slices, 512)))
        pages = min(16, max(1, math.ceil((per_sl * seq.depth) / 32_768)))
    return Mapping(SPACE_TO_MEM[tpl.space], chip, cluster, pe, min(64, sl), seq, pages)


def method_from_candidate(op: Op, cand: CutCandidate) -> Method:
    engs = {s.engine for s in cand.steps}
    if IrEngine.MAIN in engs:
        eng = Engine.Main
    elif IrEngine.SUB in engs:
        eng = Engine.Sub
    elif IrEngine.COLLECTIVE in engs or op.role == OpRole.PCIE:
        eng = Engine.Pdma
    else:
        eng = Engine.Tdma if IrEngine.DMA in engs else Engine.Main
    ref = cand.in_cuts[1] if len(cand.in_cuts) >= 2 else (cand.in_cuts[0] if cand.in_cuts else None)
    dt, sh = ref.dtype.lower().strip() if ref else "bf16", op.shape
    if (sh and sh.fp4) or dt in ("fp4", "f4", "e2m1"):
        quant = Quantization.Nvfp4
    elif (sh and sh.fp8) or dt in ("fp8", "f8", "e4m3", "e5m2"):
        quant = Quantization.Fp8
    else:
        quant = Quantization.Bf16
    return Method(eng, quant)


def transfer_for_edge(src: Mapping, dst: Mapping, raw_bridge: str | None) -> Transfer:
    if raw_bridge is not None:
        key = raw_bridge.replace("_", "").lower()
        if key not in BRIDGE_TO_TRANSFER:
            raise SsaError(f"unknown edge transfer mode: {raw_bridge!r}")
        if (tr := BRIDGE_TO_TRANSFER[key]) != Transfer.Noop:
            return tr
    if src.chip != dst.chip:
        return Transfer.Pdma
    return Transfer.Tdma if src.memory != dst.memory else Transfer.Switch


SCHEMA_MANIFEST: dict[str, Sequence[str]] = {
    "MemoryLevel": tuple(m.value for m in MemoryLevel),
    "Engine": tuple(e.value for e in Engine),
    "Quantization": tuple(q.value for q in Quantization),
    "Transfer": tuple(t.value for t in Transfer),
    "SequenceMapping": tuple(f.name for f in fields(SequenceMapping)),
    "Mapping": tuple(f.name for f in fields(Mapping)),
    "Method": tuple(f.name for f in fields(Method)),
}
