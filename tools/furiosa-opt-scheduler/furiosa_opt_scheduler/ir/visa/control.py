"""Typed VISA scalar-control expressions, dynamic control bodies, and launch snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field, JsonValue

from .. import work
from ..mapping import Mapping
from ..schema import InputModel

__all__ = [
    "Binary",
    "BindingError",
    "Body",
    "Branch",
    "Code",
    "Const",
    "ControlNode",
    "Expr",
    "Input",
    "Launch",
    "Loop",
    "PrefixScale",
    "RawCast",
    "RawExpr",
    "RawGatherPrefix",
    "RawIntConst",
    "RawTernary",
    "RawTile",
    "Read",
    "Select",
    "Var",
    "Widen",
    "parse_expr",
    "scalar_vars",
]

Code = Literal["Add", "Sub", "Mul", "Div", "Rem", "Lt", "Le", "Gt", "Ge", "Eq", "Ne"]
CODE_MAP: dict[str, Code] = {
    "Add": "Add", "Sub": "Sub", "Mul": "Mul", "Div": "Div", "Rem": "Rem",
    "Lt": "Lt", "Le": "Le", "Gt": "Gt", "Ge": "Ge", "Eq": "Eq", "Ne": "Ne",
}  # fmt: skip


class RawIntConst(InputModel):
    int_val: dict[str, int] | None = Field(default=None, alias="Int")


class RawCast(InputModel):
    operand: RawExpr | int | None = None


class RawTernary(InputModel):
    cond: RawExpr | int | None = None
    then_expr: RawExpr | int | None = None
    else_expr: RawExpr | int | None = None


class RawExpr(InputModel):
    const: RawIntConst | int | None = Field(default=None, alias="Const")
    var: int | None = Field(default=None, alias="Var")
    widen: RawCast | None = Field(default=None, alias="Cast")
    binary_op: tuple[str, RawExpr | int, RawExpr | int] | None = Field(
        default=None, alias="BinaryOp"
    )
    ternary: RawTernary | None = Field(default=None, alias="Ternary")


class RawTile(InputModel):
    start: RawExpr | int | None = None
    len: int = 1


class RawPrefixShape(InputModel):
    mappings: dict[str, Mapping] = Field(default_factory=dict)


class RawGatherPrefix(InputModel):
    lengths: int | None = None
    sparse: Mapping | None = None
    offset: RawExpr | int | None = None
    lengths_shape: RawPrefixShape | None = None


for _m in (RawCast, RawTernary, RawExpr, RawTile, RawPrefixShape, RawGatherPrefix):
    _m.model_rebuild()


@dataclass(frozen=True, slots=True)
class Const:
    value: int


@dataclass(frozen=True, slots=True)
class Var:
    id: int


@dataclass(frozen=True, slots=True)
class Widen:
    value: Expr


@dataclass(frozen=True, slots=True)
class Binary:
    code: Code
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class Select:
    test: Expr
    yes: Expr
    no: Expr


Expr = Const | Var | Widen | Binary | Select


@dataclass(frozen=True, slots=True)
class Read:
    var: int
    tensor: int
    index: Expr
    limit: int


@dataclass(frozen=True, slots=True)
class Loop:
    var: int
    begin: int
    end: int
    extent: Expr | None
    body: Body


@dataclass(frozen=True, slots=True)
class Branch:
    test: Expr
    yes: Body
    no: Body


@dataclass(frozen=True, slots=True)
class PrefixScale:
    item: work.Hbm
    tensor: int
    row: Expr
    count: int
    sparse_cap: int
    offset: Expr


ControlNode = work.Item | Read | Loop | Branch | PrefixScale
Body = tuple[ControlNode, ...]


@dataclass(frozen=True, slots=True)
class Input:
    """One staged integer tensor snapshot bound by parameter tensor ID."""

    tensor: int
    words: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Launch:
    """Staged launch-time scalar/table inputs bound to a VISA dump digest."""

    inputs: tuple[Input, ...]
    digest: str = ""


@dataclass(frozen=True, slots=True)
class BindingError:
    """Typed failure when evaluating dynamic VISA control against a `Launch`."""

    site: int
    reason: str


def parse_expr(raw: RawExpr | int | None) -> Expr | None:
    """Parses a raw VISA scalar expression node into a typed `Expr` ADT."""
    if raw is None:
        return None
    if isinstance(raw, int):
        return Const(raw)
    if raw.const is not None:
        if isinstance(raw.const, int):
            return Const(raw.const)
        iv = raw.const.int_val
        return Const(next(iter(iv.values()))) if iv and len(iv) == 1 else None
    if raw.var is not None:
        return Var(raw.var)
    if raw.widen is not None:
        inner = parse_expr(raw.widen.operand)
        return Widen(inner) if inner is not None else None
    if raw.binary_op is not None:
        op, rl, rr = raw.binary_op
        if (code := CODE_MAP.get(op)) is None:
            return None
        left, right = parse_expr(rl), parse_expr(rr)
        return Binary(code, left, right) if left is not None and right is not None else None
    if raw.ternary is not None:
        c = parse_expr(raw.ternary.cond)
        y = parse_expr(raw.ternary.then_expr)
        n = parse_expr(raw.ternary.else_expr)
        return Select(c, y, n) if c is not None and y is not None and n is not None else None
    return None


def scalar_vars(node: JsonValue) -> frozenset[int]:
    """Collects every `{"Var": id}` leaf of a dumped scalar expression, whatever its operators."""
    match node:
        case {"Var": int(var)}:
            return frozenset((var,))
        case dict():
            return frozenset[int]().union(*map(scalar_vars, node.values()))
        case list():
            return frozenset[int]().union(*map(scalar_vars, node))
        case _:
            return frozenset()
