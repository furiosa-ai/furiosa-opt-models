"""Floor hierarchy (`F0..F4`) intervals and counterfactual relaxation via progressive laws."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

from ..cost import FloorScope, Shape
from ..ir.schedule import ScheduleIr
from ..ir.visa import VisaIr
from ..machine import Duration, Interval, Machine
from ..result import Err, Ok, Result
from . import program as pg
from .solver import adapt as ad

__all__ = [
    "Counterfactual", "FloorHierarchy", "FloorLevel", "FloorStage", "InvariantViolation",
    "LawKind", "RelaxSpec", "ViolationKind", "check_hierarchy", "counterfactual_gain",
    "hierarchy", "relax",
]  # fmt: skip


class FloorLevel(StrEnum):
    """Progressive law-activation levels from pure hardware physics to full allowed choices."""

    PHYSICAL, PRECEDENCE, ENGINES = "physical", "precedence", "engines"
    MEMORY, ALLOWED = "memory", "allowed"


class LawKind(StrEnum):
    """Algebraic law categories eligible for counterfactual relaxation."""

    DURATION, PRECEDENCE, CAPACITY, ALLOWED = "duration", "precedence", "capacity", "allowed"


class ViolationKind(StrEnum):
    """Structured failure classification for floor-hierarchy and relaxation checks."""

    INVARIANT, INFEASIBLE, MODEL_INVALID = "invariant", "infeasible", "model_invalid"


@dataclass(frozen=True, slots=True)
class RelaxSpec:
    """Counterfactual relaxation parameters and solver time budget."""

    label: str = "relaxed"
    dm_scale: float = 1.0
    drop_law_kinds: tuple[type[pg.law.Law] | LawKind, ...] = ()
    budget: Duration = Duration(5_000_000.0)


@dataclass(frozen=True, slots=True)
class FloorStage:
    """Sound bound interval `[lower, upper]` and optional witness for one floor-ladder stage."""

    level: FloorLevel
    lower: Duration
    upper: Duration | None
    optimal: bool
    witness: pg.Assignment | None = None

    def delta_from(self, prev: FloorStage) -> tuple[Duration, Duration | None]:
        """Returns sound step-gap bounds `[max(0, L_i - U_{i-1}), U_i - L_{i-1}]`."""
        lo_us = max(0.0, self.lower.microseconds - prev.upper.microseconds) if prev.upper else 0.0
        lo = Duration(lo_us)
        hi = (
            Duration(max(lo_us, self.upper.microseconds - prev.lower.microseconds))
            if self.upper
            else None
        )
        return (lo, hi)


@dataclass(frozen=True, slots=True)
class InvariantViolation:
    """Explicit failure returned when floor bounds violate validity or monotonicity."""

    reason: str
    site: str
    kind: ViolationKind = ViolationKind.INVARIANT


@dataclass(frozen=True, slots=True)
class FloorHierarchy:
    """Progressive bound-interval ladder `F0..F4` plus best feasible `primal` at one `Shape`."""

    stages: tuple[FloorStage, ...]
    primal: Duration | None
    floor_scope: FloorScope = FloorScope.REALIZED

    def stage(self, level: FloorLevel) -> FloorStage:
        """Returns the `FloorStage` matching `level`."""
        for entry in self.stages:
            if entry.level == level:
                return entry
        raise KeyError(level)


@dataclass(frozen=True, slots=True)
class Counterfactual:
    """What-if uncertainty interval and witness from relaxing resource limits or law kinds."""

    label: str
    baseline: FloorStage
    relaxed: FloorStage
    gain: Interval | None
    witness: pg.Assignment | None


def hierarchy(
    schedule: ScheduleIr,
    visa: VisaIr,
    shape: Shape,
    target: Machine | pg.Target,
    budget: Duration,
) -> Result[FloorHierarchy, InvariantViolation]:
    """Computes `F0..F4` sound bound intervals by progressive law activation without clamping."""
    resolved = pg.resolve_target(target)
    env = pg.Envelope(tuple(pg.AxisRange(ax, range(val, val + 1)) for ax, val in shape.axes))
    prog = pg.build(schedule, visa, env, resolved)
    f0_floor = prog.objective.shape_floors[0][1]
    f0 = FloorStage(FloorLevel.PHYSICAL, f0_floor.duration, f0_floor.duration, True, None)
    sub_b = Duration(max(200_000.0, budget.microseconds / 4.0))

    l1 = tuple(e for e in prog.laws if isinstance(e, pg.law.Duration | pg.law.Precedence))
    caps = tuple(e for e in prog.laws if isinstance(e, pg.law.Capacity))
    l2 = l1 + tuple(e for e in caps if pg.ResourceId(e.resource).is_engine)
    l3 = l2 + tuple(e for e in caps if pg.ResourceId(e.resource).is_memory)

    stages: list[FloorStage] = [f0]
    for level, laws_k in (
        (FloorLevel.PRECEDENCE, l1),
        (FloorLevel.ENGINES, l2),
        (FloorLevel.MEMORY, l3),
        (FloorLevel.ALLOWED, prog.laws),
    ):
        raw = solve_stage(prog, laws_k, sub_b, level)
        if isinstance(raw, Err):
            return raw
        lo, hi = max(stages[-1].lower, raw.value.lower), raw.value.upper
        if level is FloorLevel.PRECEDENCE and hi is not None:
            hi = max(f0_floor.duration, hi)
        stages.append(replace(raw.value, lower=lo, upper=hi))

    return check_hierarchy(tuple(stages), f0_floor.scope)


def check_hierarchy(
    stages: tuple[FloorStage, ...], floor_scope: FloorScope = FloorScope.REALIZED
) -> Result[FloorHierarchy, InvariantViolation]:
    """Validates `lower <= upper` and `lower <= primal + 1ns` across all stages without clamping."""
    tol = Duration(1e-3)
    primal = stages[-1].upper if stages else None
    for st in stages:
        site = st.level.value
        if st.upper is not None and st.lower > st.upper + tol:
            lo_u, hi_u = st.lower.microseconds, st.upper.microseconds
            return Err(InvariantViolation(f"{site} lower {lo_u:.3f}us > upper {hi_u:.3f}us", site))
        if primal is not None and st.lower > primal + tol:
            lo_u, pr_u = st.lower.microseconds, primal.microseconds
            return Err(InvariantViolation(f"{site} lower {lo_u:.3f}us > primal {pr_u:.3f}us", site))
    return Ok(FloorHierarchy(stages, primal, floor_scope))


def counterfactual_gain(baseline: FloorStage, relaxed: FloorStage) -> Interval | None:
    """Computes sound gain interval `[L_base - U_rel, U_base - L_rel]`, or `None` if unknown."""
    if baseline.upper is None or relaxed.upper is None:
        return None
    g_min = max(0.0, baseline.lower.microseconds - relaxed.upper.microseconds)
    g_max = max(g_min, baseline.upper.microseconds - relaxed.lower.microseconds)
    return Interval(Duration(g_min), Duration(g_max))


def relax(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: pg.Envelope,
    target: Machine | pg.Target,
    spec: RelaxSpec | None = None,
) -> Counterfactual:
    """Solves baseline vs relaxed `program.laws` to quantify counterfactual gain interval."""
    cfg = spec or RelaxSpec()
    if not math.isfinite(cfg.dm_scale) or cfg.dm_scale < 1.0:
        raise ValueError(f"dm_scale must be finite and >= 1.0: {cfg.dm_scale!r}")
    resolved = pg.resolve_target(target)
    prog = pg.build(schedule, visa, envelope, resolved)
    half_b = Duration(max(200_000.0, cfg.budget.microseconds / 2.0))

    def resolve(laws: tuple[pg.law.Law, ...]) -> FloorStage:
        res = solve_stage(prog, laws, half_b, FloorLevel.ALLOWED)
        if isinstance(res, Err):
            if res.error.kind is ViolationKind.MODEL_INVALID:
                raise ValueError(res.error.reason)
            return FloorStage(FloorLevel.ALLOWED, Duration.ZERO, None, False, None)
        return res.value

    drop_types = tuple(k for k in cfg.drop_law_kinds if isinstance(k, type))
    drop_kinds = frozenset(k for k in cfg.drop_law_kinds if isinstance(k, LawKind))
    relaxed_laws: list[pg.law.Law] = []
    for entry in prog.laws:
        drop_t = bool(drop_types and isinstance(entry, drop_types))
        if drop_t or type(entry).__name__.lower() in drop_kinds:
            continue
        if (
            cfg.dm_scale != 1.0 and isinstance(entry, pg.law.Capacity)
            and pg.ResourceId(entry.resource).is_dm
        ):  # fmt: skip
            relaxed_laws.append(replace(entry, limit=max(1, int(entry.limit * cfg.dm_scale))))
        else:
            relaxed_laws.append(entry)

    baseline = resolve(prog.laws)
    relaxed = resolve(tuple(relaxed_laws))
    return Counterfactual(
        cfg.label, baseline, relaxed, counterfactual_gain(baseline, relaxed), relaxed.witness
    )


def solve_stage(
    prog: pg.Program, laws: tuple[pg.law.Law, ...], budget: Duration, level: FloorLevel
) -> Result[FloorStage, InvariantViolation]:
    """Solves `prog` under `laws` and returns a sound `FloorStage` interval or error."""
    site = level.value
    res = ad.solve_region(replace(prog, laws=laws), budget)
    n_shapes = len(prog.parameters.shapes)
    min_tgt = min(
        (max(1, prog.objective.target_duration(s).to_ticks()) for s in range(n_shapes)),
        default=1,
    )
    scale = prog.objective.scale
    match res:
        case ad.RegionSolution():
            upper = max((st.period for st in res.assignment.shapes), default=Duration.ZERO)
            lo_ticks = max(0, math.floor((res.dual_lower * scale - 1.0) * min_tgt / scale))
            lower = min(Duration.from_ticks(lo_ticks), upper)
            return Ok(FloorStage(level, lower, upper, res.optimal, res.assignment))
        case ad.Unknown():
            lo_ticks = (
                max(0, math.floor((res.lower_bound * scale - 1.0) * min_tgt / scale))
                if res.lower_bound > 0.0 else 0
            )  # fmt: skip
            return Ok(FloorStage(level, Duration.from_ticks(lo_ticks), None, False, None))
        case ad.ProvenInfeasible():
            msg = f"stage {site} is infeasible: {', '.join(res.constraints)}"
            return Err(InvariantViolation(msg, site, ViolationKind.INFEASIBLE))
        case ad.ModelInvalid():
            msg = f"stage {site} model invalid: {res.reason}"
            return Err(InvariantViolation(msg, site, ViolationKind.MODEL_INVALID))
