"""Concrete primal `Assignment`, normalized `Choice` costs, and modulo prologue/epilogue bounds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NewType

from ...ir.schedule import OpRole, Run, is_dma_method
from ...ir.schedule.layout import DmTensor, HbmTensor, Tensor, TrfTensor, VrfTensor
from ...ir.work import ComputeUnit, MemorySpace
from ...machine import Duration, Interval, MemoryContention
from . import law
from .law import ResourceId

if TYPE_CHECKING:
    from .model import Program
    from .spacetime.tensor_space import TensorRealization

__all__ = [
    "Assignment",
    "Choice",
    "ChoiceId",
    "OperationChoice",
    "ShapeCost",
    "ShapeTiming",
    "TensorChoice",
    "dm_feasible",
    "dm_usage",
    "is_load",
    "is_store",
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
    ve: int = 0
    dpe: int = 0
    out_slice_dm: int = 0
    scratch_slice_dm: int = 0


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
    fixed_engine: ResourceId | None = None
    trf_live_to_consumers: bool = False
    vrf_live_to_consumers: bool = False
    group_rows: int = 0
    mapping: TensorRealization | None = None

    def __post_init__(self) -> None:
        if self.tile < 1 or self.shift_max < 0 or self.group_rows < 0:
            raise ValueError(
                f"invalid Choice bounds: tile={self.tile}, shift_max={self.shift_max}, "
                f"group_rows={self.group_rows}"
            )
        if self.fixed_engine is not None and self.fixed_engine not in FIXED_ENGINES:
            raise ValueError(f"invalid Choice fixed_engine: {self.fixed_engine!r}")
        if self.trf_live_to_consumers and self.memory is not MemorySpace.TRF:
            raise ValueError(f"TRF-live Choice requires MemorySpace.TRF, got {self.memory}")
        if (
            self.vrf_live_to_consumers
            and self.memory is not MemorySpace.VRF
            and not (self.trf_live_to_consumers and self.memory is MemorySpace.TRF)
        ):
            raise ValueError(
                f"VRF-live Choice requires MemorySpace.VRF or Scaled TRF, got {self.memory}"
            )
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


def is_load(run: Run, layouts: Mapping[str, Tensor]) -> bool:
    """Returns `True` if `run` is an `Hbm -> Dm` activation transfer."""
    return run.role == OpRole.LOAD or (
        run.role == OpRole.COMPUTE and is_dma_method(run.method)
        and len(run.operands) == 1 and isinstance(layouts.get(run.operands[0].name), HbmTensor)
        and isinstance(layouts.get(run.output), DmTensor)
    )  # fmt: skip


def is_store(run: Run, layouts: Mapping[str, Tensor]) -> bool:
    """Returns `True` if `run` is a `Dm -> Hbm` activation transfer."""
    return run.role == OpRole.STORE or (
        run.role == OpRole.COMPUTE and is_dma_method(run.method)
        and bool(run.operands) and isinstance(layouts.get(run.operands[0].name), DmTensor)
        and isinstance(layouts.get(run.output), HbmTensor)
    )  # fmt: skip


def dm_usage(prog: Program, mems: tuple[MemorySpace, ...]) -> tuple[int, int]:
    """Returns `(worst_dm, limit)` for static non-hoisted DM checks."""
    chs, worst_use, lim = prog.parameters.choices, 0, 1
    for entry in prog.laws:
        if isinstance(entry, law.Capacity) and entry.resource == ResourceId.DM:
            lim, by_op = entry.limit, dict[int, int]()
            for d in entry.demands:
                if (
                    (o := d.owner) is not None and o < len(mems) and mems[o] is MemorySpace.DM
                    and d.choice is not None and chs[o][d.choice].memory is MemorySpace.DM
                    and not chs[o][d.choice].hoisted
                ):  # fmt: skip
                    by_op[o] = max(by_op.get(o, 0), d.amount)
            worst_use = max(worst_use, sum(by_op.values()))
    return worst_use, lim


def dm_feasible(prog: Program, mems: tuple[MemorySpace, ...]) -> bool:
    """Returns `True` iff non-hoisted DM and per-op SRAM demands fit within hardware limits."""
    used, lim = dm_usage(prog, mems)
    if used > lim:
        return False
    chs, sram_ids = prog.parameters.choices, (ResourceId.SLICE_DM, ResourceId.VRF, ResourceId.TRF)
    for entry in prog.laws:
        if isinstance(entry, law.Capacity) and entry.resource in sram_ids:
            by_op: dict[int, int] = {}
            for d in entry.demands:
                if (
                    (o := d.owner) is not None and o < len(mems) and d.choice is not None
                    and chs[o][d.choice].memory is mems[o] and not chs[o][d.choice].hoisted
                ):  # fmt: skip
                    by_op[o] = min(by_op[o], d.amount) if o in by_op else d.amount
            if any(v > entry.limit for v in by_op.values()):
                return False
    return True
