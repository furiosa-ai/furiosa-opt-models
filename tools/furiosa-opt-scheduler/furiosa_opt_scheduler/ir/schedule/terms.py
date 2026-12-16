"""Leaf value models for `ScheduleIr` positions, operands, and regime branch reasons."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal, NamedTuple

from pydantic import AfterValidator, Field

from ..schema import StrictModel
from ..work import MemorySpace

__all__ = [
    "Access",
    "At",
    "AxisBinding",
    "AxisEntry",
    "BlockCtx",
    "BranchGuard",
    "BranchReason",
    "CapacityReason",
    "CountDecl",
    "CountLe",
    "CrossoverReason",
    "DrainedLoop",
    "Index",
    "IndexEq",
    "IteratorKind",
    "OpKind",
    "OpRole",
    "Operand",
    "Position",
    "SlotReason",
    "format_count_sub",
    "format_positions",
    "update_drained",
]

DrainedLoop = tuple[str, str, int]


@dataclass(frozen=True, slots=True)
class BlockCtx:
    """Block unquoting scope, active tile width, carry name, return flag, and drained loops."""

    scope: str
    tile: int | None
    carry: str
    emit_ret: bool
    drained: tuple[DrainedLoop, ...] = ()


class CountDecl(NamedTuple):
    axis: str
    name: str
    bound: int | None = None


class IteratorKind(StrEnum):
    PARALLEL, REDUCTION = "Parallel", "Reduction"


class AxisBinding(NamedTuple):
    axis: str
    kind: IteratorKind


AxisEntry = Annotated[AxisBinding | tuple[str, IteratorKind], AfterValidator(AxisBinding._make)]


class OpRole(StrEnum):
    COMPUTE, LOAD, STORE, STAGE = "Compute", "Load", "Store", "Stage"


class OpKind(StrEnum):
    """Typed dispatch kind parsed once from the schedule op head."""

    CONTRACT, TRANSFER, TILE_LOAD, TILE_STORE, OTHER = (
        "Contract",
        "Transfer",
        "TileLoad",
        "TileStore",
        "Other",
    )

    @classmethod
    def parse(cls, op: str) -> OpKind:
        head = op.split("<", 1)[0]
        if head == cls.CONTRACT.value:
            return cls.CONTRACT
        if head == cls.TRANSFER.value:
            return cls.TRANSFER
        if head == cls.TILE_LOAD.value:
            return cls.TILE_LOAD
        if head == cls.TILE_STORE.value:
            return cls.TILE_STORE
        return cls.OTHER


class Access(StrEnum):
    AFFINE, INDIRECT = "Affine", "Indirect"


class Index(StrictModel):
    kind: Literal["Index"] = "Index"
    var: str
    shift: int = 0

    def format_rust(self) -> str:
        if self.shift == 0:
            return self.var
        return f"{self.var} {'+' if self.shift > 0 else '-'} Shift::<{abs(self.shift)}>"


class At(StrictModel):
    kind: Literal["At"] = "At"
    step: int

    def format_rust(self) -> str:
        return "First" if self.step == 0 else "Last" if self.step == -1 else f"At::<{self.step}>"

    def format_for_loop(self, axis: str, count: str, tile: int) -> str:
        if self.step >= 0:
            return self.format_rust()
        back = -self.step
        return (
            f"Index::<{axis}, 0>::new("
            f"{{ let n = {count}.get().div_ceil({tile}); "
            f"if n > {back} {{ n - {back} }} else {{ 0 }} }})"
        )


Position = Index | At


def format_count_sub(count: str, sub: int) -> str:
    """Formats device-safe `ValidCount` subtraction without `core::intrinsics::saturating_sub`."""
    if sub <= 0:
        return count
    return (
        f"ValidCount::new({{ let n = {count}.get().div_ceil(1); "
        f"if n > {sub} {{ n - {sub} }} else {{ 0 }} }}, {count}.name())"
    )


def format_positions(coords: tuple[Position, ...], drained: tuple[DrainedLoop, ...] = ()) -> str:
    """Formats a position tuple, resolving negative drain `At` coords to runtime `Index`."""
    neg_i, parts = 0, list[str]()
    for c in coords:
        if isinstance(c, At) and c.step < 0 and drained:
            ax, cnt, tile = drained[min(neg_i, len(drained) - 1)]
            parts.append(c.format_for_loop(ax, cnt, tile))
            neg_i += 1
        else:
            parts.append(c.format_rust())
    p = ", ".join(parts)
    return "(First,)" if not parts else (f"({p},)" if len(parts) == 1 else f"({p})")


def update_drained(
    drained: tuple[DrainedLoop, ...], entry: DrainedLoop, peeled: bool, is_last: bool
) -> tuple[DrainedLoop, ...]:
    """Updates active drained-loop stack after visiting an `Each` step."""
    if not peeled and drained:
        return drained
    items = list(drained)
    pos = next((k for k, d in enumerate(items) if d[0] == entry[0]), None)
    if pos is not None:
        items[pos] = entry
        return tuple(items)
    return (*drained, entry) if is_last else (entry,)


class Operand(StrictModel):
    name: str
    access: Access = Field(default_factory=lambda: Access.AFFINE)


class CapacityReason(StrictModel):
    kind: Literal["Capacity"] = "Capacity"
    resource: MemorySpace
    limit: int = Field(ge=0)

    def format_rust(self) -> str:
        return f'BranchReason::Capacity {{ resource: "{self.resource}", limit: {self.limit} }}'


class CrossoverReason(StrictModel):
    kind: Literal["Crossover"] = "Crossover"
    low_label: str
    high_label: str

    def format_rust(self) -> str:
        lo, hi = self.low_label, self.high_label
        return f'BranchReason::Crossover {{ low_label: "{lo}", high_label: "{hi}" }}'


class CountLe(StrictModel):
    kind: Literal["CountLe"] = "CountLe"
    axis: str
    threshold: int = Field(ge=0)
    tile: Annotated[int, Field(ge=1)] | None = None
    trip_offset: Annotated[int, Field(le=0)] = 0
    count: str | None = None

    def metric(self, extent: int) -> int:
        if self.tile is None and self.trip_offset == 0:
            return extent
        raw = (extent + self.tile - 1) // self.tile if self.tile is not None else extent
        return max(0, raw + self.trip_offset)

    def holds(self, extent: int) -> bool:
        return self.metric(extent) <= self.threshold


class IndexEq(StrictModel):
    kind: Literal["IndexEq"] = "IndexEq"
    var: str
    slot: int = Field(ge=0)


BranchGuard = CountLe | IndexEq


class SlotReason(StrictModel):
    kind: Literal["Slot"] = "Slot"
    slot: int = Field(ge=0)

    def format_rust(self) -> str:
        return f"BranchReason::Slot {{ slot: {self.slot} }}"


BranchReason = CapacityReason | CrossoverReason | SlotReason

Operand.model_rebuild()
