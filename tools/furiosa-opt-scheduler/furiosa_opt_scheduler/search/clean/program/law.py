"""Hardware `ResourceId`s, limits, PPN conversion, and re-exported domain-agnostic constraints."""

from __future__ import annotations

from enum import IntEnum

from ....machine import Compiler, Machine
from ....optimization.clean_csp.schema import (
    Capacity,
    Constraint,
    Coupling,
    CouplingKind,
    Demand,
    Guard,
    ObjectiveMetric,
    Precedence,
    ShiftScope,
    Span,
)

__all__ = [
    "ENGINE_RESOURCES",
    "MEMORY_RESOURCES",
    "RESOURCE_LABELS",
    "Capacity",
    "Constraint",
    "Coupling",
    "CouplingKind",
    "Demand",
    "Guard",
    "ObjectiveMetric",
    "Precedence",
    "ResourceId",
    "ShiftScope",
    "Span",
    "ppn_subunits",
    "resource_limits",
]

RESOURCE_LABELS: tuple[str, ...] = (
    "Main",
    "Sub",
    "Tdma",
    "Pdma",
    "Pcie",
    "HbmBus",
    "Dm",
    "DmaFifo",
    "Trf",
    "Vrf",
    "DmPort",
    "Switch",
    "DmPpn",
    "Ve",
    "Dpe",
    "SliceDm",
)


class ResourceId(IntEnum):
    """Canonical 16 hardware resource identifiers shared across `Program` and solver."""

    MAIN = 0
    SUB = 1
    TDMA = 2
    PDMA = 3
    PCIE = 4
    HBM_BUS = 5
    DM = 6
    DMA_FIFO = 7
    TRF = 8
    VRF = 9
    DM_PORT = 10
    SWITCH = 11
    DM_PPN = 12
    VE = 13
    DPE = 14
    SLICE_DM = 15

    @property
    def label(self) -> str:
        return RESOURCE_LABELS[self]

    @property
    def is_engine(self) -> bool:
        return self in ENGINE_RESOURCES

    @property
    def is_memory(self) -> bool:
        return self in MEMORY_RESOURCES


ENGINE_RESOURCES: frozenset[ResourceId] = frozenset(
    {
        ResourceId.MAIN,
        ResourceId.SUB,
        ResourceId.TDMA,
        ResourceId.PDMA,
        ResourceId.PCIE,
        ResourceId.HBM_BUS,
        ResourceId.DMA_FIFO,
        ResourceId.DM_PORT,
        ResourceId.SWITCH,
        ResourceId.VE,
        ResourceId.DPE,
    }
)
MEMORY_RESOURCES: frozenset[ResourceId] = frozenset(
    {
        ResourceId.DM,
        ResourceId.DM_PPN,
        ResourceId.SLICE_DM,
        ResourceId.TRF,
        ResourceId.VRF,
    }
)


def ppn_subunits(bytes_count: int, ppn_bytes: int, subunits: int = 2) -> int:
    """Converts a DM byte footprint into page-aligned PPN subunits."""
    if bytes_count <= 0:
        return 0
    unit_bytes = max(1, ppn_bytes // subunits)
    if bytes_count <= unit_bytes:
        return 1
    return subunits * ((bytes_count + ppn_bytes - 1) // ppn_bytes)


def resource_limits(machine: Machine, compiler: Compiler) -> dict[int, int]:
    """Returns exact hardware capacity limits for all 16 `ResourceId`s."""
    sram = machine.chip.cluster.pe.sram
    return {
        int(ResourceId.MAIN): 1,
        int(ResourceId.SUB): 1,
        int(ResourceId.TDMA): 1,
        int(ResourceId.PDMA): 1,
        int(ResourceId.PCIE): 1,
        int(ResourceId.HBM_BUS): 2,
        int(ResourceId.DM): compiler.dm_limit(machine),
        int(ResourceId.DMA_FIFO): machine.chip.dma.fifo_depth,
        int(ResourceId.TRF): sram.trf,
        int(ResourceId.VRF): sram.vrf_usable,
        int(ResourceId.DM_PORT): 3,
        int(ResourceId.SWITCH): 1,
        int(ResourceId.DM_PPN): compiler.ppn_limit(machine),
        int(ResourceId.VE): 1,
        int(ResourceId.DPE): 1,
        int(ResourceId.SLICE_DM): compiler.slice_dm_limit(machine),
    }
