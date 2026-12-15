"""Normalized zero-invalid-combination execution method ADT for scheduled `Run` leaves."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from ..schema import StrictModel
from ..work import ComputeUnit

__all__ = [
    "Broadcast01",
    "Broadcast1",
    "ClusterSwapMethod",
    "CustomBroadcast",
    "DirectMethod",
    "Dma",
    "ExecMethod",
    "Forwarding",
    "HbmMulticastMethod",
    "InterTranspose",
    "PdmaMethod",
    "SliceSwitch",
    "SwitchConfig",
    "SwitchMethod",
    "TdmaMethod",
    "Transpose",
    "TransposedBroadcast1",
    "is_dma_method",
    "method_tu",
    "resolve_method",
]


class Forwarding(StrictModel):
    kind: Literal["Forwarding"] = "Forwarding"


class SliceSwitch(StrictModel):
    slice1: int = Field(ge=1)
    slice0: int = Field(ge=1)


class Broadcast01(SliceSwitch):
    kind: Literal["Broadcast01"] = "Broadcast01"
    time0: int = Field(ge=1)


class Broadcast1(SliceSwitch):
    kind: Literal["Broadcast1"] = "Broadcast1"


class Transpose(SliceSwitch):
    kind: Literal["Transpose"] = "Transpose"


class InterTranspose(SliceSwitch):
    kind: Literal["InterTranspose"] = "InterTranspose"
    time0: int = Field(ge=1)


class CustomBroadcast(StrictModel):
    kind: Literal["CustomBroadcast"] = "CustomBroadcast"
    ring_size: int = Field(ge=2)


class TransposedBroadcast1(SliceSwitch):
    kind: Literal["TransposedBroadcast1"] = "TransposedBroadcast1"


SwitchConfig = (
    Forwarding | Broadcast01 | Broadcast1 | Transpose
    | InterTranspose | CustomBroadcast | TransposedBroadcast1
)  # fmt: skip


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
