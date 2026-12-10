"""Pydantic v2 untrusted JSON boundary schemas for vISA, seq-ssa/1, and RLIR loaders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import program as pr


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

    def normalized_source(self) -> tuple[str, ...]:
        rs = self.source or ()
        return (rs,) if isinstance(rs, str) else tuple(str(s) for s in rs)

    def normalized_waiter(self) -> tuple[str, ...]:
        rw = self.waiter if self.waiter is not None else ()
        return (str(rw),) if isinstance(rw, (int, str)) else tuple(str(x) for x in rw)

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
