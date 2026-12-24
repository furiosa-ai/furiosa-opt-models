"""Canonical v1 Typed SSA `ScheduleIr` AST, `Result`-based validation, and JSON Schema SoT."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, JsonValue, TypeAdapter

from ...result import Err, Ok, Result
from ..scalar import Scalar
from ..schema import StrictModel
from .values import (  # fmt: skip
    OP_TAG_PREFIX,
    Arg,
    AxisParam,
    CeilDivProjection,
    Count,
    CountProjection,
    DeviceTensor,
    Dm,
    Dpe,
    ElementProjection,
    End,
    FormatParam,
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
    OpName,
    Param,
    ScalarArg,
    ScalarParam,
    Scaled,
    ScaleFormat,
    Spm,
    Start,
    TensorParam,
    Trf,
    TupleParam,
    UnscaledTensor,
    Val,
    ValId,
    ValueType,
    Violation,
    Vrf,
    count_range,
    extract_op_tag,
    op_tag,
    parse_op_id,
    unwrap_tagged,
)

__all__ = [
    "OP_TAG_PREFIX", "Arg", "AxisParam", "Branch", "Carry", "CeilDivProjection", "Count",
    "CountProjection", "DeviceTensor", "Dm", "Dpe", "ElementProjection", "Empty", "End", "Fold",
    "FormatParam", "Hbm", "Idx", "IntParam", "Loop", "LoopIndex", "MappingParam", "Merge", "Op",
    "OpId", "OpName", "Opaque", "Param", "ScalarArg", "ScalarParam", "ScaleFormat", "Scaled",
    "ScheduleIr", "Spm", "Start", "Stmt", "TensorParam", "Trf", "TupleParam", "UnscaledTensor",
    "Val", "ValId", "ValueType",
    "Violation", "Vrf", "count_range", "export_schema", "extract_op_tag",
    "migrate_legacy_schedule_json", "op_tag", "parse_op_id",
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

    @property
    def is_transfer(self) -> bool:
        return self.op == OpName.TRANSFER

    @property
    def is_contract(self) -> bool:
        return self.op == OpName.CONTRACT

    @property
    def tag(self) -> str:
        return op_tag(self.id)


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

        def define(vid: ValId, scope: set[ValId]) -> Violation | None:
            if vid not in self.values:
                return Violation("ScheduleIr", f"undefined ValId {vid} not in values")
            if vid in defined:
                return Violation("ScheduleIr", f"duplicate SSA definition of ValId {vid}")
            defined.add(vid)
            scope.add(vid)
            return None

        def check_use(vid: ValId, scope: set[ValId]) -> Violation | None:
            if vid not in self.values:
                return Violation("ScheduleIr", f"undefined ValId {vid} not in values")
            if vid not in scope:
                return Violation("ScheduleIr", f"ValId {vid} used before definition")
            return None

        def check_count(cnt: Count, scope: set[ValId]) -> Violation | None:
            if err := check_use(cnt.value, scope):
                return err
            vt = self.values[cnt.value]
            if isinstance(vt, Opaque) and "StagedCount" in vt.rust_type:
                return None
            if not isinstance(vt, Hbm) or vt.scalar is not Scalar.I32:
                return Violation(
                    "ScheduleIr",
                    f"Count ValId {cnt.value} requires staged/Hbm i32 carrier, got {vt.kind}",
                )
            ext = max(1, vt.element.allocated())
            if cnt.projection.index >= ext:
                return Violation(
                    "ScheduleIr",
                    f"Count index {cnt.projection.index} exceeds carrier extent {ext}",
                )
            return None

        def walk(stmts: tuple[Stmt, ...], scope: set[ValId]) -> Violation | None:
            for st in stmts:
                match st:
                    case Empty(out=out):
                        if err := define(out, scope):
                            return err
                    case Op(id=oid, args=args, outs=outs, aliases=aliases):
                        if oid in seen_ops:
                            return Violation("ScheduleIr", f"duplicate OpId {oid}")
                        seen_ops.add(oid)
                        for arg in args:
                            if isinstance(arg, Val):
                                if err := check_use(arg.val, scope):
                                    return err
                            elif (
                                isinstance(arg, Idx)
                                and isinstance(arg.index, Count)
                                and (err := check_count(arg.index, scope))
                            ):
                                return err
                        seen_a, seen_o, tag = set[int](), set[int](), op_tag(oid)
                        for ai, oi in aliases:
                            if ai < 0 or ai >= len(args) or not isinstance(args[ai], Val):
                                return Violation("ScheduleIr", f"{tag} invalid alias arg {ai}")
                            if oi < 0 or oi >= len(outs) or ai in seen_a or oi in seen_o:
                                return Violation("ScheduleIr", f"{tag} invalid/duplicate alias")
                            seen_a.add(ai)
                            seen_o.add(oi)
                        if err := next((e for o in outs if (e := define(o, scope))), None):
                            return err
                    case Fold(start=start, end=end, carries=carries, body=body):
                        if err := next(
                            (
                                e
                                for b in (start, end)
                                if isinstance(b, Count) and (e := check_count(b, scope))
                            ),
                            None,
                        ):
                            return err
                        if err := next(
                            (e for c in carries if (e := check_use(c.init, scope))), None
                        ):
                            return err
                        inner = set(scope)
                        if err := (
                            next((e for c in carries if (e := define(c.param, inner))), None)
                            or walk(body, inner)
                        ):
                            return err
                        if err := next(
                            (
                                e
                                for c in carries
                                if (e := check_use(c.result, inner) or define(c.out, scope))
                            ),
                            None,
                        ):
                            return err
                    case Branch(inputs=inps, merges=merges, then_body=tb, else_body=eb):
                        if err := next((e for v in inps if (e := check_use(v, scope))), None):
                            return err
                        t_sc, e_sc = set(scope), set(scope)
                        if err := (walk(tb, t_sc) or walk(eb, e_sc)):
                            return err
                        if err := next(
                            (
                                e
                                for m in merges
                                if (
                                    e := check_use(m.then_val, t_sc)
                                    or check_use(m.else_val, e_sc)
                                    or define(m.out, scope)
                                )
                            ),
                            None,
                        ):
                            return err
            return None

        root_scope: set[ValId] = set()
        if err := (
            next((e for i in self.inputs if (e := define(i, root_scope))), None)
            or walk(self.body, root_scope)
            or next((e for o in self.outputs if (e := check_use(o, root_scope))), None)
        ):
            return Err(err)
        return Ok(self)

    @classmethod
    def load_legacy(cls, raw: str | bytes) -> ScheduleIr:
        """Loads a pre-v1 `ScheduleIr` JSON payload by migrating omitted `Scaled.format`."""
        return cls.model_validate_json(migrate_legacy_schedule_json(raw))


JSON_ADAPTER: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


def migrate_legacy_schedule_json(raw: str | bytes) -> str:
    """Injects legacy default `Fp8Block` format on pre-v1 `Scaled` objects missing `format`."""
    payload = JSON_ADAPTER.validate_json(raw)

    def patch(node: JsonValue) -> None:
        if isinstance(node, dict):
            if node.get("kind") == "Scaled" and "format" not in node:
                node["format"] = ScaleFormat.FP8_BLOCK.value
            for val in node.values():
                patch(val)
        elif isinstance(node, list):
            for item in node:
                patch(item)

    patch(payload)
    return json.dumps(payload)


def export_schema() -> str:
    """Exports the canonical Draft 2020-12 JSON Schema for `ScheduleIr`."""
    return json.dumps(ScheduleIr.model_json_schema(), indent=2, sort_keys=True) + "\n"


for model in (Carry, Merge, Empty, Op, Fold, Branch, ScheduleIr):
    model.model_rebuild()
