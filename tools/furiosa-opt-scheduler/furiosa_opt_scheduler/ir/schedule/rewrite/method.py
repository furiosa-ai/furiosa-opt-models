"""Axis 3 (`Method`) pure monadic rewrite: `Route`."""

from __future__ import annotations

from dataclasses import dataclass

from ....result import Err, Ok, Result
from ...work import ComputeUnit
from ..algebra import rewrite_stmts_result
from ..ir import Op, OpId, ScheduleIr, Stmt, Violation
from ..method import (
    ClusterSwapMethod,
    DirectMethod,
    ExecMethod,
    HbmMulticastMethod,
    PdmaMethod,
    SwitchMethod,
    TdmaMethod,
)

__all__ = ["MethodRewrite", "Route", "apply_method"]


@dataclass(frozen=True, slots=True)
class Route:
    """Assigns a typed `ExecMethod` onto `Op(id=op_id)`."""

    op_id: OpId
    method: ExecMethod


MethodRewrite = Route


def apply_method(ir: ScheduleIr, rule: MethodRewrite) -> Result[ScheduleIr, Violation]:
    """Applies `Route` onto `ir`, checking legal unit/method invariants with `Result`."""
    done = False

    def check_legal(op: Op, method: ExecMethod) -> Violation | None:
        if not op.is_contract:
            return None
        match method:
            case DirectMethod(tu=ComputeUnit.MAIN) | SwitchMethod(tu=ComputeUnit.MAIN):
                return None
            case DirectMethod() | SwitchMethod():
                return Violation("Route", "Contract only supports Main tensor unit")
            case TdmaMethod() | PdmaMethod() | HbmMulticastMethod() | ClusterSwapMethod():
                return Violation("Route", f"Contract does not support DMA method {method.kind}")

    def step(st: Stmt) -> Result[tuple[Stmt, ...] | None, Violation]:
        nonlocal done
        if not done and isinstance(st, Op) and st.id == rule.op_id:
            if (bad := check_legal(st, rule.method)) is not None:
                return Err(bad)
            done = True
            return Ok((st.model_copy(update={"method": rule.method}),))
        return Ok(None)

    match rewrite_stmts_result(ir.body, step):
        case Err() as err:
            return err
        case Ok(body):
            if not done:
                return Err(Violation("Route", f"unknown OpId {rule.op_id}"))
            return Ok(ir.model_copy(update={"body": body}))
