"""Neutral record ADTs (`TransferKind`, `TransferPlan`, `FrontierStats`, `DomainPage`)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ...ir import work
from ...ir.schedule import method as mt
from ..space.operand import LayoutChoice

__all__ = ["DomainPage", "FrontierStats", "TransferKind", "TransferPlan"]


class TransferKind(StrEnum):
    """Physical transfer mechanism connecting mismatching producer/consumer layouts."""

    DIRECT = "Direct"
    DMA_COPY = "DmaCopy"
    SWITCH = "Switch"
    HBM_MULTICAST = "HbmMulticast"
    CLUSTER_SWAP = "ClusterSwap"
    INTER_CHIP = "InterChip"


@dataclass(frozen=True, slots=True)
class TransferPlan:
    """Typed boundary transfer plan carrying method kind, switch config, and work items."""

    kind: TransferKind
    switch: mt.SwitchConfig | None
    items: tuple[work.Item, ...]
    unit: work.ComputeUnit = work.ComputeUnit.SUB

    def to_method(self) -> mt.ExecMethod:
        if self.kind is TransferKind.DIRECT:
            return mt.DirectMethod(tu=self.unit)
        if self.kind is TransferKind.SWITCH:
            assert self.switch is not None, "TransferKind.SWITCH requires a SwitchConfig"
            return mt.SwitchMethod(tu=self.unit, switch=self.switch)
        return {
            TransferKind.DMA_COPY: mt.TdmaMethod(),
            TransferKind.HBM_MULTICAST: mt.HbmMulticastMethod(),
            TransferKind.CLUSTER_SWAP: mt.ClusterSwapMethod(),
            TransferKind.INTER_CHIP: mt.PdmaMethod(),
        }[self.kind]


@dataclass(frozen=True, slots=True)
class FrontierStats:
    """Per-operation domain paging telemetry recorded by the frontier builder."""

    raw: int = 0
    canonical: int = 0
    unsupported: int = 0
    dominated: int = 0
    active: int = 0
    deferred: int = 0
    reopened: int = 0
    substitutes: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class DomainPage:
    """Active/residual `LayoutChoice` page with lower-bound witness metadata."""

    active: tuple[LayoutChoice, ...]
    residual: tuple[LayoutChoice, ...]
    stats: FrontierStats
    bound: float = 0.0
