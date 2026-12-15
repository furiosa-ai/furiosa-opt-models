"""Normalized zero-invalid-combination execution method ADT for scheduled `Run` leaves."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from ..schema import StrictModel
from ..work import ComputeUnit
from .layout import SwitchConfig

__all__ = [
    "ClusterSwapMethod",
    "DirectMethod",
    "Dma",
    "ExecMethod",
    "HbmMulticastMethod",
    "PdmaMethod",
    "SwitchMethod",
    "TdmaMethod",
    "is_dma_method",
    "method_tu",
    "resolve_method",
]


class Dma(StrEnum):
    """Legacy wire DMA tag (`Tensor` or `Pcie`) normalized into `ExecMethod`."""

    TENSOR, PCIE = "Tensor", "Pcie"


class DirectMethod(StrictModel):
    """Compute execution on a tensor unit (`Main` or `Sub`) with direct operand reads."""

    kind: Literal["Direct"] = "Direct"
    tu: ComputeUnit


class SwitchMethod(StrictModel):
    """Compute execution on a tensor unit paired with an intra-cluster switch fabric config."""

    kind: Literal["Switch"] = "Switch"
    tu: ComputeUnit
    switch: SwitchConfig


class TdmaMethod(StrictModel):
    """Tensor DMA transfer (`HBM <-> DM` or `DM <-> DM`)."""

    kind: Literal["Tdma"] = "Tdma"


class PdmaMethod(StrictModel):
    """Inter-chip PCIe DMA transfer."""

    kind: Literal["Pdma"] = "Pdma"


class HbmMulticastMethod(StrictModel):
    """DM -> HBM -> replicated DM multicast via TDMA."""

    kind: Literal["HbmMulticast"] = "HbmMulticast"


class ClusterSwapMethod(StrictModel):
    """Cross-cluster exchange via cluster ring switch and TDMA."""

    kind: Literal["ClusterSwap"] = "ClusterSwap"


ExecMethod = Annotated[
    DirectMethod | SwitchMethod | TdmaMethod | PdmaMethod | HbmMulticastMethod | ClusterSwapMethod,
    Field(discriminator="kind"),
]


def method_tu(method: ExecMethod) -> ComputeUnit | None:
    """Returns the tensor unit owned by `method`, or `None` for DMA/exchange methods."""
    match method:
        case DirectMethod(tu=tu) | SwitchMethod(tu=tu):
            return tu
        case TdmaMethod() | PdmaMethod() | HbmMulticastMethod() | ClusterSwapMethod():
            return None


def is_dma_method(method: ExecMethod) -> bool:
    """Returns `True` iff `method` executes on a DMA/exchange queue rather than a tensor unit."""
    match method:
        case TdmaMethod() | PdmaMethod() | HbmMulticastMethod() | ClusterSwapMethod():
            return True
        case DirectMethod() | SwitchMethod():
            return False


def resolve_method(
    tu: ComputeUnit | None,
    dma: Dma | None,
    switch: SwitchConfig | None,
) -> ExecMethod | None:
    """Validates wire `(tu, dma, switch)` fields and normalizes them into `ExecMethod`."""
    if tu is not None and dma is not None:
        raise ValueError(f"invalid Run method: cannot combine tu={tu} with dma={dma}")
    if dma is not None and switch is not None:
        raise ValueError(f"invalid Run method: cannot combine dma={dma} with switch={switch.kind}")
    if switch is not None and tu is None:
        raise ValueError(f"invalid Run method: switch={switch.kind} requires tu")
    if dma is Dma.TENSOR:
        return TdmaMethod()
    if dma is Dma.PCIE:
        return PdmaMethod()
    if tu is not None and switch is not None:
        return SwitchMethod(tu=tu, switch=switch)
    if tu is not None:
        return DirectMethod(tu=tu)
    return None


for model in (DirectMethod, SwitchMethod):
    model.model_rebuild()
