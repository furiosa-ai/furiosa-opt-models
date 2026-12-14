"""Declarative scheduling program (`build`, `Program`, `Envelope`, and typed records)."""

from __future__ import annotations

from . import assignment, choices, emit, fission, law, loops, spacetime
from .assignment import (
    Assignment,
    Choice,
    ChoiceId,
    OperationChoice,
    ShapeCost,
    ShapeTiming,
    TensorChoice,
)
from .build import build
from .law import AllowedKind, Law, ResourceId
from .loops import HoistKind, RunSite
from .model import (
    Axis,
    AxisRange,
    AxisSwap,
    BuildOptions,
    Envelope,
    Objective,
    ObjectiveMetric,
    Operation,
    OperationId,
    Parameters,
    Program,
    ShapeId,
    Target,
    Tensor,
    TensorId,
    TensorUse,
    Variables,
    resolve_target,
)
from .spacetime import SpaceTime, TimeAxis, split_axis, split_plans

__all__ = [
    "AllowedKind",
    "Assignment",
    "Axis",
    "AxisRange",
    "AxisSwap",
    "BuildOptions",
    "Choice",
    "ChoiceId",
    "Envelope",
    "HoistKind",
    "Law",
    "Objective",
    "ObjectiveMetric",
    "Operation",
    "OperationChoice",
    "OperationId",
    "Parameters",
    "Program",
    "ResourceId",
    "RunSite",
    "ShapeCost",
    "ShapeId",
    "ShapeTiming",
    "SpaceTime",
    "Target",
    "Tensor",
    "TensorChoice",
    "TensorId",
    "TensorUse",
    "TimeAxis",
    "Variables",
    "assignment",
    "build",
    "choices",
    "emit",
    "fission",
    "law",
    "loops",
    "resolve_target",
    "spacetime",
    "split_axis",
    "split_plans",
]
