"""4-part `Program`, neutral laws, witness `Solution`, pricing, and lazy builder (solver-free)."""

from __future__ import annotations

from ...ir.schedule.ir import ScheduleIr
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ..space.proof import Envelope
from .law import (
    ENGINE_RESOURCES,
    MEMORY_RESOURCES,
    RESOURCE_LABELS,
    Capacity,
    Constraint,
    Coupling,
    CouplingKind,
    Demand,
    Guard,
    ObjectiveMetric,
    Precedence,
    ResourceId,
    ShiftScope,
    Span,
    ppn_subunits,
    resource_limits,
)
from .model import (
    BuildConfig,
    EdgeDomain,
    EdgeId,
    EdgeKey,
    MethodVars,
    Objective,
    OpKey,
    Parameters,
    Program,
    SegmentSpec,
    SequenceVars,
    ShapeCost,
    TensorVars,
    Variables,
)
from .price import TilePriceCtx, output_memory, physical_floor, price_edge, price_op
from .records import DomainPage, FrontierStats, TransferKind, TransferPlan
from .solution import (
    BlockPath,
    MethodSol,
    SequenceSol,
    ShapeTiming,
    Solution,
    TensorSol,
    TimingLike,
    WitnessLike,
)

__all__ = [
    "ENGINE_RESOURCES", "MEMORY_RESOURCES", "RESOURCE_LABELS", "BlockPath", "BuildConfig",
    "Capacity", "Constraint", "Coupling", "CouplingKind", "Demand", "DomainPage", "EdgeDomain",
    "EdgeId", "EdgeKey", "FrontierStats", "Guard", "MethodSol", "MethodVars", "Objective",
    "ObjectiveMetric", "OpKey", "Parameters", "Precedence", "Program", "ResourceId",
    "SegmentSpec", "SequenceSol", "SequenceVars", "ShapeCost", "ShapeTiming", "ShiftScope",
    "Solution", "Span", "TensorSol", "TensorVars", "TilePriceCtx", "TimingLike", "TransferKind",
    "TransferPlan", "Variables", "WitnessLike", "build_program", "output_memory",
    "physical_floor", "ppn_subunits", "price_edge", "price_op", "resource_limits",
]  # fmt: skip


def build_program(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    machine: Machine,
    config: BuildConfig | None = None,
) -> Program:
    """Lazily invokes the candidate-catalog `Program` builder so checkers stay catalog-free."""
    from .build import build_program as run_build

    return run_build(schedule, visa, envelope, machine, config)
