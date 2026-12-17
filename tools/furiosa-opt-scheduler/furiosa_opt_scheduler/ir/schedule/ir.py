"""Canonical v1 Typed SSA `ScheduleIr` AST, `Result`-based validation, and JSON Schema SoT."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field

from ...result import Err, Ok, Result
from ..schema import StrictModel
from .values import (
    Arg,
    AxisParam,
    DeviceTensor,
    Dm,
    Dpe,
    End,
    Hbm,
    Idx,
    IntParam,
    Loop,
    LoopIndex,
    MappingParam,
    MethodField,
    NonNegOpId,
    NonNegValId,
    Opaque,
    OpId,
    Param,
    Scaled,
    Spm,
    Start,
    TensorParam,
    Trf,
    UnscaledTensor,
    Val,
    ValId,
    ValueType,
    Violation,
    Vrf,
    unwrap_tagged,
)

__all__ = [
    "Arg", "AxisParam", "Branch", "Carry", "DeviceTensor", "Dm", "Dpe", "Empty", "End", "Fold",
    "Hbm", "Idx", "IntParam", "Loop", "LoopIndex", "MappingParam", "Merge", "Op", "OpId", "Opaque",
    "Param", "Scaled", "ScheduleIr", "Spm", "Start", "Stmt", "TensorParam", "Trf",
    "UnscaledTensor", "Val", "ValId", "ValueType", "Violation", "Vrf", "export_schema",
]  # fmt: skip


class Carry(StrictModel):
    """Loop-carried SSA edge threading `init -> param -> result -> out`."""

    init: NonNegValId
    param: NonNegValId
    result: NonNegValId
    out: NonNegValId


class Merge(StrictModel):
    """Branch phi edge merging `then_val` and `else_val` into `out`."""

    then_val: NonNegValId
    else_val: NonNegValId
    out: NonNegValId


class Empty(StrictModel):
    """Unallocated storage handle declaration (`s.empty::<T>()`)."""

    kind: Literal["Empty"] = "Empty"
    out: NonNegValId


class Op(StrictModel):
    """Atomic leaf operation keyed by `OpId` with typed `params` and in-place `aliases`."""

    kind: Literal["Op"] = "Op"
    id: NonNegOpId
    op: str = Field(min_length=1)
    params: tuple[Param, ...] = ()
    method: MethodField
    args: tuple[Arg, ...] = ()
    outs: tuple[NonNegValId, ...] = ()
    aliases: tuple[tuple[int, int], ...] = ()
    origin: NonNegOpId | None = None


class Fold(StrictModel):
    """Structured loop over `axis` from `start` to `end` with typed SSA `carries`."""

    kind: Literal["Fold"] = "Fold"
    axis: str = Field(min_length=1)
    tile: Annotated[int, Field(ge=1)] | None = None
    start: LoopIndex
    end: LoopIndex
    var: str = Field(min_length=1)
    carries: tuple[Carry, ...] = ()
    body: tuple[Stmt, ...] = ()


class Branch(StrictModel):
    """Runtime threshold branch with typed `inputs` and SSA `merges`."""

    kind: Literal["Branch"] = "Branch"
    axis: str = Field(min_length=1)
    threshold: int = Field(ge=0)
    inputs: tuple[NonNegValId, ...] = ()
    merges: tuple[Merge, ...] = ()
    then_body: tuple[Stmt, ...] = ()
    else_body: tuple[Stmt, ...] = ()


Stmt = Annotated[
    Empty | Op | Fold | Branch,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]


class ScheduleIr(StrictModel):
    """Canonical v1 Typed SSA `ScheduleIr` document."""

    schema_version: Literal[1] = 1
    family: str = Field(min_length=1)
    chips: int = Field(ge=1)
    inputs: tuple[NonNegValId, ...] = ()
    outputs: tuple[NonNegValId, ...] = ()
    values: dict[ValId, ValueType]
    body: tuple[Stmt, ...]

    def check(self) -> Result[ScheduleIr, Violation]:
        """Validates SSA def-before-use, unique `OpId`/`ValId` defs, and `Op.aliases` bounds."""
        if any(vid < 0 for vid in self.values):
            return Err(Violation("ScheduleIr", "value ValId keys must be non-negative"))
        defined: set[ValId] = set()
        seen_ops: set[OpId] = set()

        def define(vid: ValId) -> Violation | None:
            if vid not in self.values:
                return Violation("ScheduleIr", f"undefined ValId {vid} not in values")
            if vid in defined:
                return Violation("ScheduleIr", f"duplicate SSA definition of ValId {vid}")
            defined.add(vid)
            return None

        def check_use(vid: ValId, scope: set[ValId]) -> Violation | None:
            if vid not in self.values:
                return Violation("ScheduleIr", f"undefined ValId {vid} not in values")
            if vid not in scope:
                return Violation("ScheduleIr", f"ValId {vid} used before definition")
            return None

        def walk(stmts: tuple[Stmt, ...], scope: set[ValId]) -> Violation | None:
            for st in stmts:
                match st:
                    case Empty(out=out):
                        if (err := define(out)) is not None:
                            return err
                        scope.add(out)
                    case Op(id=oid, args=args, outs=outs, aliases=aliases):
                        if oid in seen_ops:
                            return Violation("ScheduleIr", f"duplicate OpId {oid}")
                        seen_ops.add(oid)
                        for arg in args:
                            if isinstance(arg, Val) and (err := check_use(arg.val, scope)):
                                return err
                        seen_a, seen_o = set[int](), set[int]()
                        for ai, oi in aliases:
                            if ai < 0 or ai >= len(args) or not isinstance(args[ai], Val):
                                return Violation("ScheduleIr", f"op:{oid} invalid alias arg {ai}")
                            if oi < 0 or oi >= len(outs):
                                return Violation("ScheduleIr", f"op:{oid} invalid alias out {oi}")
                            if ai in seen_a or oi in seen_o:
                                return Violation("ScheduleIr", f"op:{oid} duplicate alias")
                            seen_a.add(ai)
                            seen_o.add(oi)
                        for out in outs:
                            if (err := define(out)) is not None:
                                return err
                            scope.add(out)
                    case Fold(carries=carries, body=body):
                        for c in carries:
                            if (err := check_use(c.init, scope)) is not None:
                                return err
                        inner = set(scope)
                        for c in carries:
                            if (err := define(c.param)) is not None:
                                return err
                            inner.add(c.param)
                        if (err := walk(body, inner)) is not None:
                            return err
                        for c in carries:
                            if (err := check_use(c.result, inner)) is not None:
                                return err
                            if (err := define(c.out)) is not None:
                                return err
                            scope.add(c.out)
                    case Branch(inputs=inps, merges=merges, then_body=tb, else_body=eb):
                        for v in inps:
                            if (err := check_use(v, scope)) is not None:
                                return err
                        t_sc, e_sc = set(scope), set(scope)
                        if (err := walk(tb, t_sc)) is not None:
                            return err
                        if (err := walk(eb, e_sc)) is not None:
                            return err
                        for m in merges:
                            if (err := check_use(m.then_val, t_sc)) is not None:
                                return err
                            if (err := check_use(m.else_val, e_sc)) is not None:
                                return err
                            if (err := define(m.out)) is not None:
                                return err
                            scope.add(m.out)
            return None

        root_scope: set[ValId] = set()
        for inp in self.inputs:
            if (err := define(inp)) is not None:
                return Err(err)
            root_scope.add(inp)
        if (err := walk(self.body, root_scope)) is not None:
            return Err(err)
        for out in self.outputs:
            if (err := check_use(out, root_scope)) is not None:
                return Err(err)
        return Ok(self)


def export_schema() -> str:
    """Exports the canonical Draft 2020-12 JSON Schema for `ScheduleIr`."""
    return json.dumps(ScheduleIr.model_json_schema(), indent=2, sort_keys=True) + "\n"


for model in (Carry, Merge, Empty, Op, Fold, Branch, ScheduleIr):
    model.model_rebuild()
