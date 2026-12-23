"""Hardware `ResourceId`s, limits, PPN conversion, and domain-agnostic scheduling laws."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Literal

from ...machine import Compiler, Machine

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


class ShiftScope(StrEnum):
    """Which endpoints' modulo shifts participate in a precedence inequality."""

    BOTH, PRODUCER, CONSUMER, NONE = "both", "producer", "consumer", "none"


class ObjectiveMetric(StrEnum):
    """Scheduling objective optimized directly inside CP-SAT."""

    STEADY_STATE_PERIOD = "steady_state_period"
    FINITE_EXECUTION_LATENCY = "finite_execution_latency"


class CouplingKind(StrEnum):
    """Structural coupling kind between two operations' factored decisions."""

    HOIST_EQ = "hoist_eq"
    SHIFT_IMPLIES_HOIST = "shift_implies_hoist"
    SHIFT_EQ = "shift_eq"


@dataclass(frozen=True, slots=True)
class Span:
    """Occupation interval `[begin, max(ends)]` (`begin=None` => `0`, `ends=()` => `period`)."""

    begin: int | None
    ends: tuple[int, ...]
    begins: tuple[int, ...] = ()
    wrap: bool = False
    distance: int = 0

    @property
    def is_static(self) -> bool:
        return self.begin is None and not self.begins and not self.ends

    def wrap_consumers(self, owner: int | None) -> tuple[int, ...]:
        lead = self.begin is not None and self.ends and self.ends[0] == self.begin
        if lead and len(self.ends) > 1:
            return self.ends[1:]
        return tuple(k for k in self.ends if k != owner)


@dataclass(frozen=True, slots=True)
class Guard:
    """Factored activation predicate over `(tile, layout, method, hoist)` (`None` = any)."""

    tile: int | None = None
    layout: int | None = None
    method: int | None = None
    hoist: bool | None = None

    @property
    def unconditional(self) -> bool:
        return (
            self.tile is None and self.layout is None and self.method is None and self.hoist is None
        )


@dataclass(frozen=True, slots=True)
class Demand:
    """Resource occupation over `span` of size `amount`, gated by `guard` on `owner`."""

    owner: int | None
    span: Span
    amount: int
    guard: Guard = Guard()


@dataclass(frozen=True, slots=True)
class Precedence:
    """Modulo precedence `end[producer, s] - start[consumer, s] <= (shift_diff + dist) * P`."""

    producer: int
    consumer: int
    edge: int | None = None
    distance: int = 0
    scope: ShiftScope = ShiftScope.BOTH
    rf_war: bool = False
    consumer_layouts: frozenset[int] | None = None
    barrier: bool = False
    dm_war: bool = False
    shift_barrier: bool = False

    @property
    def constraint_kind(self) -> Literal["precedence"]:
        return "precedence"


@dataclass(frozen=True, slots=True)
class Capacity:
    """Simultaneous resource capacity limit across `[0, period]` for one `(resource, shape)`."""

    resource: int
    shape: int
    limit: int
    demands: tuple[Demand, ...] = ()
    enforce_zero_duration: bool = False

    @property
    def constraint_kind(self) -> Literal["capacity"]:
        return "capacity"


@dataclass(frozen=True, slots=True)
class Coupling:
    """Factored cross-operation coupling constraint (e.g., paired carry hoisting)."""

    left: int
    right: int
    kind: CouplingKind = CouplingKind.HOIST_EQ

    @property
    def constraint_kind(self) -> Literal["coupling"]:
        return "coupling"


Constraint = Precedence | Capacity | Coupling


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
        int(ResourceId.DMA_FIFO): machine.chip.dma.tdma_tags,
        int(ResourceId.TRF): sram.trf,
        int(ResourceId.VRF): sram.vrf_usable,
        int(ResourceId.DM_PORT): 3,
        int(ResourceId.SWITCH): 1,
        int(ResourceId.DM_PPN): compiler.ppn_limit(machine),
        int(ResourceId.VE): 1,
        int(ResourceId.DPE): 1,
        int(ResourceId.SLICE_DM): compiler.slice_dm_limit(machine),
    }
