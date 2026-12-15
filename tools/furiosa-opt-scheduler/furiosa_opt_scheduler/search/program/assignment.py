"""Concrete primal `Assignment`, normalized `Choice` costs, and modulo prologue/epilogue bounds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NewType

from ...ir.schedule.layout import Tensor, TrfTensor, VrfTensor
from ...ir.work import ComputeUnit, MemorySpace
from ...machine import Duration, Interval, MemoryContention
from .law import ResourceId

if TYPE_CHECKING:
    from .spacetime.tensor_space import TensorRealization

__all__ = [
    "Assignment",
    "Choice",
    "ChoiceId",
    "OperationChoice",
    "ShapeCost",
    "ShapeTiming",
    "TensorChoice",
    "modulo_bounds",
]

ChoiceId = NewType("ChoiceId", int)
FIXED_ENGINES = frozenset({ResourceId.TDMA, ResourceId.PDMA, ResourceId.PCIE})


@dataclass(frozen=True, slots=True)
class ShapeCost:
    """Precomputed duration and resource demands for one `(Choice, Shape)` pair."""

    duration: Interval
    out_dm: int = 0
    scratch_dm: int = 0
    trf: int = 0
    vrf: int = 0
    hbm_bus: int = 0
    dma_fifo: int = 0
    dm_port: int = 0
    switch: int = 0
    out_ppn: int = 0
    scratch_ppn: int = 0
    slice_dm: int = 0


@dataclass(frozen=True, slots=True)
class Choice:
    """Discrete per-operation execution choice carrying precomputed per-shape costs."""

    id: ChoiceId
    unit: ComputeUnit
    bus: MemoryContention
    memory: MemorySpace
    tile: int = 1
    hoisted: bool = False
    shift_max: int = 0
    costs: tuple[ShapeCost, ...] = ()
    code: int = 0
    fixed_engine: ResourceId | None = None
    trf_live_to_consumers: bool = False
    vrf_live_to_consumers: bool = False
    group_rows: int = 0
    mapping: TensorRealization | None = None

    def __post_init__(self) -> None:
        if self.tile < 1 or self.shift_max < 0 or self.group_rows < 0 or self.code < 0:
            raise ValueError(
                f"invalid Choice bounds: tile={self.tile}, shift_max={self.shift_max}, "
                f"group_rows={self.group_rows}, code={self.code}"
            )
        if self.fixed_engine is not None and self.fixed_engine not in FIXED_ENGINES:
            raise ValueError(f"invalid Choice fixed_engine: {self.fixed_engine!r}")
        if self.trf_live_to_consumers and self.vrf_live_to_consumers:
            raise ValueError("Choice cannot be live in both TRF and VRF")
        if self.trf_live_to_consumers and self.memory is not MemorySpace.TRF:
            raise ValueError(f"TRF-live Choice requires MemorySpace.TRF, got {self.memory}")
        if self.vrf_live_to_consumers and self.memory is not MemorySpace.VRF:
            raise ValueError(f"VRF-live Choice requires MemorySpace.VRF, got {self.memory}")
        if self.mapping is not None:
            out = self.mapping.output
            if isinstance(out, TrfTensor) and self.memory is not MemorySpace.TRF:
                raise ValueError(f"TrfTensor mapping requires MemorySpace.TRF, got {self.memory}")
            if isinstance(out, VrfTensor) and self.memory is not MemorySpace.VRF:
                raise ValueError(f"VrfTensor mapping requires MemorySpace.VRF, got {self.memory}")


@dataclass(frozen=True, slots=True)
class Assignment:
    """Complete concrete schedule witness for one regime over its envelope shapes."""

    tiles: tuple[tuple[str, int], ...]
    loop_order: tuple[str, ...]
    operations: tuple[OperationChoice, ...]
    tensors: tuple[TensorChoice, ...]
    shapes: tuple[ShapeTiming, ...]


@dataclass(frozen=True, slots=True)
class OperationChoice:
    """Chosen discrete option and modulo shift for one operation."""

    operation: int
    choice: ChoiceId
    shift: int


@dataclass(frozen=True, slots=True)
class TensorChoice:
    """Chosen spatial tensor layout for one tensor."""

    tensor: int
    layout: Tensor


@dataclass(frozen=True, slots=True)
class ShapeTiming:
    """Solved period, operation `[start, end]` timestamps, and modulo bounds for one shape."""

    shape: int
    period: Duration
    starts: tuple[Duration, ...]
    ends: tuple[Duration, ...]
    prologue: Duration = Duration.ZERO
    epilogue: Duration = Duration.ZERO

    def total_time(self, layers: int = 1) -> Duration:
        """Computes finite-layer total time `prologue + (layers - 1) * period + epilogue`."""
        count = max(1, layers)
        if self.prologue.nanoseconds == 0.0 and self.epilogue.nanoseconds == 0.0:
            return self.period * count
        return self.prologue + self.period * (count - 1) + self.epilogue


def modulo_bounds(
    period: int, starts: Sequence[int], ends: Sequence[int], shifts: Sequence[int]
) -> tuple[int, int]:
    """Returns `(prologue, epilogue)` ticks for a software-pipelined modulo schedule."""
    max_sh = max(shifts, default=0)
    if max_sh <= 0 or not starts:
        return (0, 0)
    t_min = min((max_sh - sh) * period + st for sh, st in zip(shifts, starts, strict=True))
    prologue = max(0, max_sh * period - t_min)
    epilogue = max(0, max(en - sh * period for sh, en in zip(shifts, ends, strict=True)))
    return (prologue, epilogue)
