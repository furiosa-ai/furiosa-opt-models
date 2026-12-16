"""Normalized zero-invalid-combination execution method ADT for scheduled `Run` leaves."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from ..schema import StrictModel
from ..work import ComputeUnit
from .terms import OpKind

__all__ = [
    "Broadcast01", "Broadcast1", "ClusterSwapMethod", "ContractDirect", "ContractMethod",
    "ContractSwitch", "CustomBroadcast", "DirectMethod", "Dma", "ExecMethod", "Forwarding",
    "HbmMulticastMethod", "InterTranspose", "PdmaMethod", "SliceSwitch", "SwitchConfig",
    "SwitchMethod", "TdmaMethod", "Transpose", "TransposedBroadcast1", "is_dma_method",
    "legal_op_units", "method_tu", "resolve_method", "to_contract_method",
]  # fmt: skip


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

    def format_rust(self) -> str:
        """Formats this method as a Rust `Direct<Main|Sub>` type argument."""
        return f"Direct<{self.tu.value}>"


class SwitchMethod(StrictModel):
    """Compute execution on a tensor unit paired with an intra-cluster switch fabric config."""

    kind: Literal["Switch"] = "Switch"
    tu: ComputeUnit
    switch: SwitchConfig

    def format_rust(self) -> str:
        """Formats this method as a Rust `Switch<Main|Sub>` type argument."""
        return f"Switch<{self.tu.value}>"


class TdmaMethod(StrictModel):
    """Tensor DMA transfer (`HBM <-> DM` or `DM <-> DM`)."""

    kind: Literal["Tdma"] = "Tdma"

    def format_rust(self) -> str:
        """Formats this method as a Rust `Tdma` type argument."""
        return "Tdma"


class PdmaMethod(StrictModel):
    """Inter-chip PCIe DMA transfer."""

    kind: Literal["Pdma"] = "Pdma"

    def format_rust(self) -> str:
        """Formats this method as a Rust `Pdma` type argument."""
        return "Pdma"


class HbmMulticastMethod(StrictModel):
    """DM -> HBM -> replicated DM multicast via TDMA."""

    kind: Literal["HbmMulticast"] = "HbmMulticast"

    def format_rust(self) -> str:
        """Formats this method as a Rust `Tdma` type argument."""
        return "Tdma"


class ClusterSwapMethod(StrictModel):
    """Cross-cluster exchange via cluster ring switch and TDMA."""

    kind: Literal["ClusterSwap"] = "ClusterSwap"

    def format_rust(self) -> str:
        """Formats this method as a Rust `ClusterSwap` type argument."""
        return "ClusterSwap"


class ContractDirect(StrictModel):
    """Contraction execution statically restricted to `ComputeUnit.MAIN` with direct reads."""

    kind: Literal["Direct"] = "Direct"
    tu: Literal[ComputeUnit.MAIN] = ComputeUnit.MAIN

    def format_rust(self) -> str:
        """Formats this method as a Rust `Direct<Main>` type argument."""
        return "Direct<Main>"


class ContractSwitch(StrictModel):
    """Contraction execution statically restricted to `ComputeUnit.MAIN` with switch routing."""

    kind: Literal["Switch"] = "Switch"
    tu: Literal[ComputeUnit.MAIN] = ComputeUnit.MAIN
    switch: SwitchConfig

    def format_rust(self) -> str:
        """Formats this method as a Rust `Switch<Main>` type argument."""
        return "Switch<Main>"


ContractMethod = Annotated[ContractDirect | ContractSwitch, Field(discriminator="kind")]

ExecMethod = Annotated[
    DirectMethod | SwitchMethod | TdmaMethod | PdmaMethod | HbmMulticastMethod | ClusterSwapMethod,
    Field(discriminator="kind"),
]


def to_contract_method(method: ExecMethod) -> ContractMethod:
    """Narrows `method` to `ContractMethod`, rejecting `Sub` and DMA realizations."""
    match method:
        case DirectMethod(tu=ComputeUnit.MAIN):
            return ContractDirect()
        case SwitchMethod(tu=ComputeUnit.MAIN, switch=sw):
            return ContractSwitch(switch=sw)
        case DirectMethod() | SwitchMethod():
            raise ValueError("invalid Contract method: Contract only supports Main tensor unit")
        case TdmaMethod() | PdmaMethod() | HbmMulticastMethod() | ClusterSwapMethod():
            raise ValueError(f"invalid Contract method: unsupported DMA method {method.kind}")


def legal_op_units(
    op: OpKind | str, method: ExecMethod, *, has_dpe: bool, allow_dual_transfer: bool
) -> tuple[ComputeUnit, ...]:
    """Computes legal tensor units for `op`, pinning `Contract` to `Main` and gating `Sub`."""
    kind = op if isinstance(op, OpKind) else OpKind.parse(op)
    if kind is OpKind.CONTRACT:
        to_contract_method(method)
        return (ComputeUnit.MAIN,)
    match method:
        case SwitchMethod(tu=tu):
            if kind is OpKind.TRANSFER and allow_dual_transfer and not has_dpe:
                return (ComputeUnit.MAIN, ComputeUnit.SUB)
            return (tu,)
        case DirectMethod(tu=tu):
            return (tu,)
        case TdmaMethod() | PdmaMethod() | HbmMulticastMethod() | ClusterSwapMethod():
            return (ComputeUnit.MAIN,)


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


for model in (DirectMethod, SwitchMethod, ContractDirect, ContractSwitch):
    model.model_rebuild()
