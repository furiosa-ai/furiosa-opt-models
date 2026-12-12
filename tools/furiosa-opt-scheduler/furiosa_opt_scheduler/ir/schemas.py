"""Pydantic v2 untrusted JSON boundary schemas for vISA, seq-ssa/1, and RLIR loaders."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from . import program as pr

SRC0_RE = re.compile(r"src0:\s*\[([^\]]+)\]")
DESC_TERM_RE = re.compile(r"=(\d+):(\d+)")
SRAM_CHIP0_RE = re.compile(r"Sram\(chip=0,")
SRAM_ANY_RE = re.compile(r"Sram\(")
LOOP_IDX_RE = re.compile(r"loop_index:\s*T(\d+)")
LOOP_GUARD_RE = re.compile(r"guard\s*=\s*T(\d+)")
LOOP_IN_RE = re.compile(r"inputs:\s*\[([^\]]*)\]")
LOOP_OUT_RE = re.compile(r"outputs:\s*\[([^\]]+)\]")
LOOP_TID_RE = re.compile(r"T(\d+)")


def is_runtime_loop_guard(by_path: dict[str, Any], path: str, loop_detail: str) -> bool:
    """True when a loop body guards execution on loop_index < runtime_bound."""
    imp, br = by_path.get(f"{path}/1"), by_path.get(f"{path}/2")
    if imp is None or br is None or imp.kind.lower() != "coreimpcmd" or br.kind.lower() != "branch":
        return False
    lm, gm = LOOP_IDX_RE.search(loop_detail), LOOP_GUARD_RE.search(br.detail)
    if lm is None or gm is None:
        return False
    im, om = LOOP_IN_RE.search(imp.detail), LOOP_OUT_RE.search(imp.detail)
    if im is None or om is None or ("op: Lt," not in imp.detail and "op: Le," not in imp.detail):
        return False
    return gm.group(1) in LOOP_TID_RE.findall(om.group(1)) and lm.group(1) in LOOP_TID_RE.findall(
        im.group(1)
    )


class StridedStoreGeom(NamedTuple):
    total_bytes: int
    burst_bytes: int
    active_slices: int


def strided_store_geom(detail: str) -> StridedStoreGeom | None:
    if "sram -> dram" not in detail.lower():
        return None
    m = SRC0_RE.search(detail)
    if not m or not (terms := DESC_TERM_RE.findall(m.group(1))):
        return None
    burst_b = int(terms[-1][1])
    if burst_b <= 0 or burst_b >= 64:
        return None
    per_pe = math.prod((int(cnt) for cnt, _ in terms), start=1)
    n_pe = max(1, len(SRAM_CHIP0_RE.findall(detail)) or len(SRAM_ANY_RE.findall(detail)))
    return StridedStoreGeom(per_pe * n_pe * burst_b, burst_b, min(512, n_pe * 64))


class VisaDeviceIn(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    chip: int = Field(ge=1)
    pe: int | None = Field(default=None, ge=1)


class VisaDocIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    functions: dict[str, dict[str, Any]] = Field(min_length=1)
    launches: list[tuple[str, VisaDeviceIn]]


class SsaTensorIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None
    space: str | None = None
    dtype: str = "bf16"
    axes: dict[str, int] = {}
    bytes: int | None = None
    weight_bytes: int = 0
    contraction: Any = None
    macs: int = 0
    restore_elems: int = 0
    fp8: bool = False
    fp4: bool = False
    comm_chips: int | None = None
    sharded: bool | None = None


class SsaInputIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int
    name: str | None = None
    ty: str = ""


class SsaDocIn(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    schema_id: Literal["seq-ssa/1"] = Field(alias="schema")
    name: str = "program"
    counts: dict[str, int] = {}
    tensor_specs: dict[str, SsaTensorIn] = {}
    inputs: list[SsaInputIn] = []
    outputs: list[int] = []
    nodes: list[dict[str, Any]] = []
    chips_hint: int | None = None


class RlirCmdIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str | None = None
    kind: str = ""
    context: str = ""
    name: str = ""
    begin: int = 0
    end: int = 0
    inputs: list[Any] | None = None
    outputs: list[Any] | None = None
    deps: list[Any] | None = None
    reads: list[dict[str, Any]] | None = None
    writes: list[dict[str, Any]] | None = None
    source: str | list[Any] | None = None
    detail: str = ""
    waiter: int | str | list[Any] | None = None
    trips: dict[str, Any] | None = None

    def normalized_source(self) -> tuple[str, ...]:
        rs = self.source or ()
        return (rs,) if isinstance(rs, str) else tuple(str(s) for s in rs)

    def normalized_waiter(self) -> tuple[str, ...]:
        rw = self.waiter if self.waiter is not None else ()
        return (str(rw),) if isinstance(rw, (int, str)) else tuple(str(x) for x in rw)

    def parsed_trips(self) -> float | None:
        if self.kind.lower() != "loop" or self.trips is None:
            return None
        lim = self.trips.get("limit")
        if self.trips.get("dynamic") is None and isinstance(lim, int) and lim > 0:
            return float(lim)
        return 1.0

    def to_fields(self, idx: int, extract_src: Callable[[str], tuple[str, ...]]) -> dict[str, Any]:
        return dict(
            index=idx,
            path=self.path if self.path is not None else f"root/{idx}",
            kind=self.kind,
            context=self.context,
            name=self.name,
            begin=self.begin,
            end=self.end,
            inputs=tuple(x for x in (self.inputs or ()) if type(x) is int),
            outputs=tuple(x for x in (self.outputs or ()) if type(x) is int),
            deps=tuple(str(x) for x in (self.deps or ())),
            reads=tuple(self.reads or ()),
            writes=tuple(self.writes or ()),
            source=self.normalized_source() or extract_src(self.detail),
            detail=self.detail,
            waiter=self.normalized_waiter(),
            static_trips=self.parsed_trips(),
        )


class RlirDocIn(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    schema_id: str = Field(default="rlir-structure/v2", alias="schema")
    commands: list[RlirCmdIn]


def serialize_node(n: pr.Node) -> dict[str, Any]:
    sn = serialize_node
    if isinstance(n, pr.Op):
        d: dict[str, Any] = dict(kind="op", op=n.op_type, module_path=n.name, role=str(n.role))
        d |= dict(inputs=list(n.inputs), outputs=list(n.outputs))
        ef = {"effectful": True} if n.effectful else {}
        d |= ef | ({"shape": asdict(n.shape)} if n.shape is not None else {})
        return d | ({"attrs": n.attrs.to_dict()} if n.attrs else {})
    if isinstance(n, pr.Fold):
        d = dict(kind="each", name=n.name, axis=n.axis, count=n.count, outputs=list(n.outputs))
        d |= dict(init=list(n.init), carry_in=list(n.carry_in), carry_out=list(n.carry_out))
        if n.max_back_edge_pages:
            d["max_back_edge_pages"] = n.max_back_edge_pages
        if n.dynamic_bound:
            d["dynamic_bound"] = True
        return d | {"body": [sn(x) for x in n.body]}
    if isinstance(n, pr.Branch):
        arms = [dict(name=a.name, active=a.active, outputs=list(a.outputs)) for a in n.arms]
        arms = [m | {"body": [sn(x) for x in a.body]} for m, a in zip(arms, n.arms, strict=True)]
        d = dict(kind="branch", name=n.name, outputs=list(n.outputs), active_arm=n.active_arm)
        return d | {"arms": arms}
    d = dict(kind="window", name=n.name, depth=n.depth, outputs=list(n.outputs))
    d |= dict(prologue=[sn(x) for x in n.prologue], body=[sn(x) for x in n.body])
    return d | {"epilogue": [sn(x) for x in n.epilogue]}


def dump_ssa_json(prog: pr.Program) -> dict[str, Any]:
    ts, sp = prog.tensors, {}
    for v, t in ts.items():
        sp[str(v)] = dict(space=str(t.space), dtype=t.dtype, axes=t.axes.to_dict(), bytes=t.nbytes)
    ins = [dict(id=v, name=ts[v].name) for v in prog.inputs if v in ts]
    d = dict(schema="seq-ssa/1", name=prog.name, counts=prog.counts.to_dict(), inputs=ins)
    d |= dict(outputs=list(prog.outputs), tensor_specs=sp)
    return d | {"nodes": [serialize_node(n) for n in prog.nodes]}
