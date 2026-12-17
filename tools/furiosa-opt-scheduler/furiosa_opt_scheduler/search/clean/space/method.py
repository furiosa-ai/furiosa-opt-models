"""Axis 3 (`Method`) monadic space: `legal_methods` for `(op, layout)` over `ExecMethod`."""

from __future__ import annotations

from ....ir import work
from ....ir.schedule.ir import Dm, Op, Scaled, Trf
from ....ir.schedule.method import (
    ClusterSwapMethod,
    DirectMethod,
    ExecMethod,
    HbmMulticastMethod,
    PdmaMethod,
    SwitchMethod,
    TdmaMethod,
)
from ....ir.visa.ir import VisaIr
from ....ir.work import ComputeUnit
from ....machine import Machine
from ....space import Space
from .layout_coal import LayoutChoice
from .proof import Proof, dedup_space, filter_space, of_space, pure_space

__all__ = ["legal_methods"]


def legal_methods(
    op: Op, layout: LayoutChoice, visa: VisaIr, machine: Machine
) -> Space[ExecMethod, Proof]:
    """Enumerates legal `ExecMethod` realizations for `(op, layout)` via `Space` monad."""
    del machine
    if layout.elided:
        return pure_space(op.method)
    ow = visa.ops.get(op.id)
    items = layout.work if layout.work is not None else (ow.items if ow is not None else ())
    has_dpe = op.op == "Contract" or any(isinstance(it, work.Dpe) for it in items)
    if has_dpe:
        pinned: ExecMethod = (
            SwitchMethod(tu=ComputeUnit.MAIN, switch=op.method.switch)
            if isinstance(op.method, SwitchMethod)
            else DirectMethod(tu=ComputeUnit.MAIN)
        )
        return pure_space(pinned)

    in_scaled = any(isinstance(vt, Scaled) for vt in layout.in_layouts.values())
    out_scaled = isinstance(layout.out_layout, Scaled)
    dual_ok = (
        op.op == "Transfer"
        and not in_scaled
        and not out_scaled
        and isinstance(layout.out_layout, Dm | Trf)
    )

    cands: list[ExecMethod] = [op.method]
    match op.method:
        case SwitchMethod(switch=sw):
            if dual_ok:
                cands = [
                    SwitchMethod(tu=ComputeUnit.MAIN, switch=sw),
                    SwitchMethod(tu=ComputeUnit.SUB, switch=sw),
                ]
        case DirectMethod():
            if dual_ok and not any(isinstance(it, work.Hbm | work.Link) for it in items):
                cands = [DirectMethod(tu=ComputeUnit.MAIN), DirectMethod(tu=ComputeUnit.SUB)]
        case ClusterSwapMethod():
            cands = [ClusterSwapMethod(), HbmMulticastMethod()]
        case HbmMulticastMethod():
            cands = [HbmMulticastMethod(), ClusterSwapMethod()]
        case TdmaMethod() | PdmaMethod():
            pass

    def valid(m: ExecMethod) -> bool:
        return not (
            has_dpe and isinstance(m, DirectMethod | SwitchMethod) and m.tu is not ComputeUnit.MAIN
        )

    return dedup_space(
        filter_space(of_space(cands), valid, lambda m: f"op:{op.id}:illegal_method:{m.kind}"),
        lambda m: m.model_dump_json(),
    )
