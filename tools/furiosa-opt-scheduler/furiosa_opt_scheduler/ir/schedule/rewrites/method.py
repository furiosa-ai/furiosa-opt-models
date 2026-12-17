"""Axis 3 (`Method`) pure monadic rewrite: `SetMethod`."""

from __future__ import annotations

from dataclasses import dataclass

from ....result import Err, Ok, Result
from ...work import ComputeUnit
from ..ir import Branch, Empty, Fold, Op, OpId, ScheduleIr, Stmt, Violation
from ..method import (
    ClusterSwapMethod,
    DirectMethod,
    ExecMethod,
    HbmMulticastMethod,
    PdmaMethod,
    SwitchMethod,
    TdmaMethod,
)

__all__ = ["MethodRewrite", "SetMethod", "apply_method"]


@dataclass(frozen=True, slots=True)
class SetMethod:
    """Assigns a typed `ExecMethod` onto `Op(id=op_id)`."""

    op_id: OpId
    method: ExecMethod


MethodRewrite = SetMethod


def apply_method(ir: ScheduleIr, rule: MethodRewrite) -> Result[ScheduleIr, Violation]:
    """Applies `SetMethod` onto `ir`, checking legal unit/method invariants with `Result`."""
    err: list[Violation] = []
    done = [False]

    def check_legal(op_name: str, method: ExecMethod) -> Violation | None:
        if op_name != "Contract":
            return None
        match method:
            case DirectMethod(tu=ComputeUnit.MAIN) | SwitchMethod(tu=ComputeUnit.MAIN):
                return None
            case DirectMethod() | SwitchMethod():
                return Violation("SetMethod", "Contract only supports Main tensor unit")
            case TdmaMethod() | PdmaMethod() | HbmMulticastMethod() | ClusterSwapMethod():
                return Violation("SetMethod", f"Contract does not support DMA method {method.kind}")

    def walk(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            match st:
                case Op(id=oid, op=op_name) if not done[0] and oid == rule.op_id:
                    if (bad := check_legal(op_name, rule.method)) is not None:
                        err.append(bad)
                        out.append(st)
                    else:
                        done[0] = True
                        out.append(st.model_copy(update={"method": rule.method}))
                case Fold(body=body):
                    out.append(st.model_copy(update={"body": walk(body)}))
                case Branch(then_body=tb, else_body=eb):
                    out.append(st.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)}))
                case Empty() | Op():
                    out.append(st)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("SetMethod", f"unknown OpId {rule.op_id}"))
    return Ok(ir.model_copy(update={"body": body}))
