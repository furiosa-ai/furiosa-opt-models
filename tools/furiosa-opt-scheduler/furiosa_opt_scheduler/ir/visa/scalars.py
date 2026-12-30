"""Scalar statement and phi wire schemas for `--dump-visa` JSON."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..schema import InputModel
from .control import RawExpr

__all__ = [
    "RawBufferSource",
    "RawExtent",
    "RawOtherStmt",
    "RawParam",
    "RawPhi",
    "RawReturn",
    "RawScalarExpr",
    "RawScalarFromTensor",
    "RawScalarLoad",
    "RawScalarPhi",
]


class RawParamDecl(InputModel):
    var: int | None = None


class RawParamMeta(InputModel):
    name: str | None = None


class RawTensorParam(InputModel):
    decl: RawParamDecl | None = None
    metadata: RawParamMeta | None = None


class RawParam(InputModel):
    """Function parameter metadata carrying optional tensor variable id and source name."""

    tensor: RawTensorParam | None = Field(default=None, alias="Tensor")

    def named(self) -> tuple[int, str] | None:
        t = self.tensor
        if t and t.decl and t.decl.var is not None and t.metadata and t.metadata.name:
            return (t.decl.var, t.metadata.name)
        return None


class RawOtherStmt(InputModel):
    """Fallback wire model for unrecognized VISA statement tags."""

    kind: Literal["Other"] = "Other"
    tag: str = ""


class RawScalarLoad(InputModel):
    """Stages a scalar-shaped tensor's single logical value into a device scalar."""

    kind: Literal["ScalarLoad"] = "ScalarLoad"
    tag: str = "ScalarLoad"
    var: int | None = None
    src: int | None = None
    ty: str | None = None


class RawScalarFromTensor(InputModel):
    """Binds a one-element integer tensor's value, clamped to `0..=limit`, to a scalar."""

    kind: Literal["ScalarFromTensor"] = "ScalarFromTensor"
    var: int | None = None
    tensor: int | None = None
    limit: int | None = None


class RawScalarExpr(InputModel):
    """Evaluates a scalar expression and binds its result to a scalar variable."""

    kind: Literal["ScalarExpr"] = "ScalarExpr"
    var: int | None = None
    expr: RawExpr | int | None = None
    ty: str | None = None


class RawReturn(InputModel):
    """Return statement listing result tensor variables in output order."""

    kind: Literal["Return"] = "Return"
    values: tuple[int, ...] = ()


class RawPhi(InputModel):
    """Tensor phi node merging variables across structured control flow."""

    lhs: int | None = None
    rhs1: int | None = None
    rhs2: int | None = None


class RawScalarPhi(InputModel):
    """Scalar phi node merging scalar expressions across structured control flow."""

    lhs: int | None = None
    rhs1: RawExpr | int | None = None
    rhs2: RawExpr | int | None = None


class RawExtent(InputModel):
    """Runtime prefix count; only the per-cluster form names a tensor operand."""

    cluster: int | None = Field(default=None, alias="Cluster")


class RawBufferSource(InputModel):
    """Buffers a runtime selection may address: an array, or one slice or byte table."""

    array: tuple[int, ...] = Field(default=(), alias="Array")
    slice: int | None = Field(default=None, alias="Slice")
    bytes: int | None = Field(default=None, alias="Bytes")

    def tensors(self) -> tuple[int, ...]:
        return (*self.array, *(v for v in (self.slice, self.bytes) if v is not None))
