"""Hardware resource IDs and the four algebraic scheduling laws over a unified `Demand`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

from ...machine import Interval
from ...optimization import ShiftScope

if TYPE_CHECKING:
    from .assignment import ShapeTiming

__all__ = [
    "ENGINE_RESOURCES",
    "MEMORY_RESOURCES",
    "RESOURCE_LABELS",
    "Allowed",
    "AllowedKind",
    "Capacity",
    "Demand",
    "Duration",
    "Law",
    "Precedence",
    "ResourceId",
    "ShiftScope",
    "ppn_subunits",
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
    """Canonical hardware resource identifiers shared by parameters, laws, and analyzers."""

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

    @property
    def is_dm(self) -> bool:
        return self in (ResourceId.DM, ResourceId.DM_PPN, ResourceId.SLICE_DM)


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


class AllowedKind(StrEnum):
    """Structural encoding mode for an `Allowed` choice constraint."""

    TABLE = "table"
    TILE_LOCK = "tile_lock"
    CARRY_HOIST = "carry_hoist"
    GROUP_LOCK = "group_lock"


@dataclass(frozen=True, slots=True)
class Demand:
    """Occupation over `[begin, max(ends)]` (`begin=None` => `0`, `ends=()` => `period`)."""

    begin: int | None
    ends: tuple[int, ...]
    amount: int
    choice: int | None = None
    wrap: bool = False
    operation: int | None = None
    distance: int = 0
    begins: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.choice is not None and self.owner is None:
            raise ValueError("choice-conditioned demand requires an owner")

    @property
    def owner(self) -> int | None:
        return self.operation if self.operation is not None else self.begin

    @property
    def wrap_consumers(self) -> tuple[int, ...]:
        owner = self.owner
        if (
            self.begin is not None
            and self.ends
            and self.ends[0] == self.begin
            and len(self.ends) > 1
        ):
            return self.ends[1:]
        return tuple(k for k in self.ends if k != owner)

    def end_tick(
        self, timing: ShapeTiming, op_shift: Mapping[int, int], period: int, begin: int
    ) -> int:
        """Computes absolute end tick for this demand, unwrapping modulo shifts when wrapped."""
        if not self.wrap:
            return period if not self.ends else max(timing.ends[k].to_ticks() for k in self.ends)
        owner = self.owner
        p_sh = op_shift[owner] if owner is not None else 0
        if not self.ends:
            return period + max(0, p_sh + self.distance) * period
        has_self = self.begin is not None and self.ends[0] == self.begin and len(self.ends) > 1
        own = (
            (timing.ends[self.begin].to_ticks(),)
            if has_self and self.begin is not None
            else tuple(timing.ends[k].to_ticks() for k in self.ends if k == owner)
        )
        cons = tuple(
            timing.ends[k].to_ticks() + (p_sh - op_shift[k] + self.distance) * period
            for k in self.wrap_consumers
        )
        return max((*own, *cons), default=begin)


@dataclass(frozen=True, slots=True)
class Duration:
    """`end[operation, shape] - start[operation, shape] == table[choice[operation]]`."""

    name: str
    operation: int
    shape: int
    table: tuple[tuple[int, Interval], ...]


@dataclass(frozen=True, slots=True)
class Precedence:
    """`end[p, s] - start[c, s] <= (shift[p] - shift[c] + distance) * period[s]`."""

    name: str
    producer: int
    consumer: int
    shape: int
    distance: int = 0
    shift_scope: ShiftScope = ShiftScope.BOTH


@dataclass(frozen=True, slots=True)
class Capacity:
    """Total simultaneous resource `demands` stay within `limit` across `[0, period]`."""

    name: str
    resource: ResourceId | int
    shape: int
    limit: int
    demands: tuple[Demand, ...]


@dataclass(frozen=True, slots=True)
class Allowed:
    """Permitted `choice` combinations across `operations`."""

    name: str
    operations: tuple[int, ...]
    tuples: tuple[tuple[int, ...], ...]
    kind: AllowedKind = AllowedKind.TABLE


Law = Duration | Precedence | Capacity | Allowed
