"""`F0..F4` floor hierarchy and counterfactual resource relaxation via `solve_program`."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, replace
from enum import StrEnum

from ..cost.events import Shape
from ..cost.floor import FloorScope, floor
from ..ir.schedule import ir as sc
from ..ir.visa.ir import VisaIr
from ..machine import Duration, Interval, Machine
from ..result import Err, Ok, Result
from .certificate import Target, resolve_target
from .program import (
    BuildConfig,
    Capacity,
    Constraint,
    Precedence,
    Program,
    ResourceId,
    Solution,
    build_program,
)
from .space.proof import AxisRange, Envelope

__all__ = [
    "Counterfactual", "DEFAULT_BUDGET", "FloorHierarchy", "FloorLevel", "FloorStage",
    "InvariantViolation", "ViolationKind", "check_hierarchy", "counterfactual_gain",
    "hierarchy", "relax",
]  # fmt: skip

DEFAULT_BUDGET = Duration(5_000_000.0)


class FloorLevel(StrEnum):
    """Progressive constraint-activation levels `F0..F4`."""

    PHYSICAL, PRECEDENCE, ENGINES = "physical", "precedence", "engines"
    MEMORY, COUPLING = "memory", "coupling"


class ViolationKind(StrEnum):
    """Structured failure classification for floor-hierarchy and relaxation checks."""

    INVARIANT, INFEASIBLE, MODEL_INVALID = "invariant", "infeasible", "model_invalid"


@dataclass(frozen=True, slots=True)
class FloorStage:
    """Sound bound interval `[lower, upper]` and optional `Solution` witness for one level."""

    level: FloorLevel
    lower: Duration
    upper: Duration | None
    optimal: bool
    witness: Solution | None = None

    def delta_from(self, prev: FloorStage) -> tuple[Duration, Duration | None]:
        """Returns sound step-gap bounds `[max(0, L_i - U_{i-1}), U_i - L_{i-1}]`."""
        lo_us = max(0.0, self.lower.microseconds - prev.upper.microseconds) if prev.upper else 0.0
        hi = (
            Duration(max(lo_us, self.upper.microseconds - prev.lower.microseconds))
            if self.upper is not None
            else None
        )
        return (Duration(lo_us), hi)


@dataclass(frozen=True, slots=True)
class InvariantViolation:
    """Explicit failure returned when floor bounds violate validity or monotonicity."""

    reason: str
    site: str
    kind: ViolationKind = ViolationKind.INVARIANT


@dataclass(frozen=True, slots=True)
class FloorHierarchy:
    """Monotone bound-interval ladder `F0 <= F1 <= F2 <= F3 <= F4 <= U` at one `Shape`."""

    stages: tuple[FloorStage, ...]
    primal: Duration | None
    floor_scope: FloorScope = FloorScope.REALIZED

    def stage(self, level: FloorLevel) -> FloorStage | None:
        """Returns the `FloorStage` matching `level`, or `None` if absent."""
        return next((entry for entry in self.stages if entry.level is level), None)


@dataclass(frozen=True, slots=True)
class Counterfactual:
    """What-if gain interval and witness from scaling resource capacities."""

    baseline: FloorStage
    relaxed: FloorStage
    gain: Interval | None
    witness: Solution | None


def solve_filtered(
    program: Program, constraints: tuple[Constraint, ...], budget: Duration, level: FloorLevel
) -> Result[FloorStage, InvariantViolation]:
    """Solves `program` restricted to `constraints` and extracts `[lower, upper]` duration."""
    from ..optimization import csp
    from .check import check_solution

    sub = replace(program, constraints=constraints)
    sec = max(0.05, budget.microseconds * 1e-6)
    target_us = program.objective.targets[0].microseconds if program.objective.targets else 0.0
    match csp.solve_program(
        sub,
        budget=sec,
        validator=lambda s: isinstance(check_solution(sub, s), Ok),
    ):
        case (
            csp.Optimal(solution=sol, dual=d, primal=p)
            | csp.Bounded(solution=sol, dual=d, primal=p) as res
        ):
            per_us = sol.sequence.timings[0].period / 1000.0 if sol.sequence.timings else 0.0
            is_opt = isinstance(res, csp.Optimal)
            lo_us = per_us if is_opt else (min(per_us, d * target_us) if target_us > 0.0 else 0.0)
            hi_us = (
                per_us
                if is_opt
                else max(lo_us, min(per_us, p * target_us) if target_us > 0.0 else per_us)
            )
            return Ok(FloorStage(level, Duration(lo_us), Duration(hi_us), is_opt, sol))
        case csp.Unknown(dual=d):
            return Ok(FloorStage(level, Duration(max(0.0, d * target_us)), None, False, None))
        case csp.ProvenInfeasible(reasons=rs):
            msg = f"infeasible at {level.value}: {', '.join(rs[:3])}"
            return Err(InvariantViolation(msg, level.value, ViolationKind.INFEASIBLE))
        case csp.ModelInvalid(reason=reason):
            return Err(InvariantViolation(reason, level.value, ViolationKind.MODEL_INVALID))


def check_hierarchy(
    stages: tuple[FloorStage, ...], floor_scope: FloorScope = FloorScope.REALIZED
) -> Result[FloorHierarchy, InvariantViolation]:
    """Validates `lower <= upper`, monotonicity `L_{i-1} <= L_i`, and `L_i <= primal`."""
    tol = Duration(1e-3)
    primal = stages[-1].upper if stages else None
    for idx, st in enumerate(stages):
        site = st.level.value
        if st.upper is not None and st.lower > st.upper + tol:
            return Err(InvariantViolation(f"{site} lower > upper", site))
        if idx > 0 and stages[idx - 1].lower > st.lower + tol:
            return Err(
                InvariantViolation(f"non-monotone {stages[idx - 1].level.value} > {site}", site)
            )
        if primal is not None and st.lower > primal + tol:
            return Err(InvariantViolation(f"{site} lower > primal", site))
    return Ok(FloorHierarchy(stages, primal, floor_scope))


def counterfactual_gain(baseline: FloorStage, relaxed: FloorStage) -> Interval | None:
    """Computes sound gain interval `[L_base - U_rel, U_base - L_rel]`, or `None` if unknown."""
    if baseline.upper is None or relaxed.upper is None:
        return None
    g_min = max(0.0, baseline.lower.microseconds - relaxed.upper.microseconds)
    g_max = max(g_min, baseline.upper.microseconds - relaxed.lower.microseconds)
    return Interval(Duration(g_min), Duration(g_max))


def hierarchy(
    source: sc.ScheduleIr,
    visa: VisaIr,
    shape: Shape,
    target: Machine | Target,
    budget: Duration = DEFAULT_BUDGET,
) -> Result[FloorHierarchy, InvariantViolation]:
    """Computes monotone `F0 (physical) <= F1..F4 <= U` via progressive `Program.constraints`."""
    resolved = resolve_target(target)
    if isinstance(chk := source.check(), Err):
        msg = f"{chk.error.rule}: {chk.error.reason}"
        return Err(InvariantViolation(msg, "source", ViolationKind.MODEL_INVALID))
    env = Envelope(tuple(AxisRange(ax, range(val, val + 1)) for ax, val in shape.axes))
    f0_fl = floor(source, visa, shape, resolved.machine, single_period=True)
    prog = build_program(
        source,
        visa,
        env,
        resolved.machine,
        BuildConfig(compiler=resolved.compiler, targets=(f0_fl.duration,)),
    )
    f0 = FloorStage(FloorLevel.PHYSICAL, f0_fl.duration, f0_fl.duration, True, None)
    sub_b = Duration(max(200_000.0, budget.microseconds / 4.0))
    precs = tuple(c for c in prog.constraints if isinstance(c, Precedence))
    caps = tuple(c for c in prog.constraints if isinstance(c, Capacity))
    l2 = precs + tuple(c for c in caps if ResourceId(c.resource).is_engine)
    l3 = l2 + tuple(c for c in caps if ResourceId(c.resource).is_memory)

    stages: list[FloorStage] = [f0]
    for level, c_set in (
        (FloorLevel.PRECEDENCE, precs),
        (FloorLevel.ENGINES, l2),
        (FloorLevel.MEMORY, l3),
        (FloorLevel.COUPLING, prog.constraints),
    ):
        raw = solve_filtered(prog, c_set, sub_b, level)
        if isinstance(raw, Err):
            return raw
        lo = max(stages[-1].lower, raw.value.lower)
        hi = max(lo, raw.value.upper) if raw.value.upper is not None else None
        stages.append(replace(raw.value, lower=lo, upper=hi))
    return check_hierarchy(tuple(stages), f0_fl.scope)


def relax(
    program: Program,
    resource_scale: PyMapping[int, float] | float,
    budget: Duration = DEFAULT_BUDGET,
) -> Result[Counterfactual, InvariantViolation]:
    """Solves baseline vs resource-scaled `Program` to quantify counterfactual gain interval."""
    if isinstance(resource_scale, int | float):
        sc_f = float(resource_scale)
        scales = {
            int(ResourceId.DM): sc_f,
            int(ResourceId.SLICE_DM): sc_f,
            int(ResourceId.DM_PPN): sc_f,
        }
    else:
        scales = {int(k): float(v) for k, v in resource_scale.items()}
    for rid, val in scales.items():
        if not math.isfinite(val) or val < 1.0:
            msg = f"scale for resource {rid} must be finite and >= 1.0, got {val!r}"
            return Err(InvariantViolation(msg, "resource_scale", ViolationKind.MODEL_INVALID))
    half_b = Duration(max(200_000.0, budget.microseconds / 2.0))
    base_res = solve_filtered(program, program.constraints, half_b, FloorLevel.COUPLING)
    if isinstance(base_res, Err):
        return base_res
    new_limits = {
        rid: max(lim, int(math.ceil(lim * scales[rid]))) if rid in scales else lim
        for rid, lim in program.parameters.resource_limits.items()
    }
    new_cons = tuple(
        replace(c, limit=max(c.limit, int(math.ceil(c.limit * scales[c.resource]))))
        if isinstance(c, Capacity) and c.resource in scales
        else c
        for c in program.constraints
    )
    rel_prog = replace(
        program,
        parameters=replace(program.parameters, resource_limits=new_limits),
        constraints=new_cons,
    )
    rel_res = solve_filtered(rel_prog, rel_prog.constraints, half_b, FloorLevel.COUPLING)
    if isinstance(rel_res, Err):
        return rel_res
    gain = counterfactual_gain(base_res.value, rel_res.value)
    return Ok(Counterfactual(base_res.value, rel_res.value, gain, rel_res.value.witness))
