"""Disjunctive `LoopNest` Branch-and-Bound solver over direct `solve_program`."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

from ....cost import clean_floor
from ....cost.events import Shape
from ....ir.schedule import ir as sc
from ....ir.schedule import rewrites as rw
from ....ir.visa.ir import VisaIr
from ....machine import Duration, Machine
from ....optimization import clean_csp as csp
from ....result import Err, Ok
from ..certificate import (
    ModelInvalid,
    ProvenInfeasible,
    PrunedCandidate,
    RegionOutcome,
    RegionSolved,
    Target,
    Unknown,
    envelope_bounds,
    resolve_target,
    to_clean_shape,
)
from ..program import BuildConfig, build_program
from ..space.proof import Envelope
from ..space.sequence import collect_folds, hoistable_ops, loop_nests
from .derivation import lower_derivation

__all__ = ["NestQuery", "solve_nests", "solve_region"]


def hoist_all_for_floor(ir: sc.ScheduleIr) -> sc.ScheduleIr:
    """Hoists all loop-invariant ops on a scratch copy so `clean_floor.floor` stays sound."""
    cur = ir
    folds = {f.fold_id: f for f in collect_folds(cur)}
    fold_of = {oid: f.fold_id for f in folds.values() for oid in f.direct_op_ids}
    for oid in sorted(hoistable_ops(cur)):
        if (fid := fold_of.get(oid)) is not None and isinstance(
            nxt := rw.apply(cur, rw.Hoist(oid, folds[fid].axis)), Ok
        ):
            cur = nxt.value
    return cur


@dataclass(frozen=True, slots=True)
class NestQuery:
    """Bundled envelope, target, budget, corner targets, and wall-clock deadline."""

    envelope: Envelope
    target: Target
    budget: Duration
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()
    deadline: float | None = None


def solve_nests(source: sc.ScheduleIr, visa: VisaIr, query: NestQuery) -> RegionOutcome:
    """Evaluates `loop_nests` with floor-based Branch-and-Bound and sound global bounds."""
    if isinstance(chk := source.check(), Err):
        return ModelInvalid(f"{chk.error.rule}: {chk.error.reason}")

    machine = query.target.machine
    compiler = query.target.compiler
    shapes = query.envelope.corners()
    bounds = envelope_bounds(query.envelope)
    ct_map = dict(query.corner_targets)
    hoisted_src = hoist_all_for_floor(source)
    targets = tuple(
        ct_map[sh]
        if sh in ct_map
        else clean_floor.floor(
            hoisted_src, visa, to_clean_shape(sh), machine, single_period=True
        ).duration
        for sh in shapes
    )
    corner_targets = tuple(zip(shapes, targets, strict=True))

    def floor_ratio(nest_ir: sc.ScheduleIr) -> float:
        base_ir = hoist_all_for_floor(nest_ir)
        ratios: list[float] = []
        for sh, tgt in zip(shapes, targets, strict=True):
            nf = clean_floor.floor(
                base_ir, visa, to_clean_shape(sh), machine, single_period=True
            ).duration
            denom = float(max(1, tgt.to_ticks()))
            ratios.append(nf.nanoseconds / denom)
        return max(ratios, default=0.0)

    nests = loop_nests(source, visa, machine).items
    budget_dl = time.monotonic() + max(0.05, query.budget.microseconds * 1e-6)
    deadline = min(budget_dl, query.deadline) if query.deadline is not None else budget_dl

    best: RegionSolved | None = None
    best_primal = math.inf
    dual_lower = math.inf
    any_unknown = False
    any_non_opt = False
    pruned: list[PrunedCandidate] = []
    infeas_reasons: list[str] = []

    for idx, sk in enumerate(nests):
        fr = floor_ratio(sk.value)
        if best is not None and fr >= best_primal - 1e-6:
            pruned.append(
                PrunedCandidate(
                    f"nest_{idx}", "branch_and_bound_floor", f"{fr:.4f}>={best_primal:.4f}"
                )
            )
            dual_lower = min(dual_lower, fr)
            continue

        rem_s = deadline - time.monotonic()
        if best is not None and rem_s <= 0.02:
            any_unknown = True
            dual_lower = min(dual_lower, fr)
            pruned.append(PrunedCandidate(f"nest_{idx}", "budget_exhausted", f"floor={fr:.4f}"))
            continue

        left = max(1, len(nests) - idx)
        sub_s = max(0.05, rem_s * 0.55 if (best is None and left > 1) else rem_s / left)
        cfg = BuildConfig(compiler=compiler, targets=targets)
        prog = build_program(sk.value, visa, query.envelope, machine, cfg)
        res = csp.solve_program(prog, budget=sub_s)
        match res:
            case (
                csp.Optimal(solution=sol, dual=d, primal=p)
                | csp.Bounded(solution=sol, dual=d, primal=p)
            ):
                dual_lower = min(dual_lower, d)
                is_opt = isinstance(res, csp.Optimal)
                if not is_opt:
                    any_non_opt = True
                match lower_derivation(sk.value, prog, sol, machine, bounds):
                    case Err(viol):
                        any_unknown = True
                        pruned.append(
                            PrunedCandidate(
                                f"nest_{idx}", "derivation_failed", f"{viol.rule}:{viol.reason}"
                            )
                        )
                    case Ok(sol_deriv):
                        full_steps = (*sk.steps, *sol_deriv.steps)
                        if p < best_primal:
                            best_primal = p
                            best = RegionSolved(
                                schedule=sol_deriv.value,
                                nest_schedule=sk.value,
                                derivation=full_steps,
                                program=prog,
                                solution=sol,
                                dual_lower=d,
                                primal_upper=p,
                                optimal=is_opt,
                                corner_targets=corner_targets,
                            )
            case csp.ProvenInfeasible(reasons=rs):
                pruned.append(PrunedCandidate(f"nest_{idx}", "infeasible", ",".join(rs[:3])))
                infeas_reasons.extend(rs)
            case csp.Unknown(dual=d):
                any_unknown = True
                dual_lower = min(dual_lower, d)
            case csp.ModelInvalid(reason=reason):
                return ModelInvalid(reason)

    if best is not None:
        l_global = min(dual_lower, best_primal) if math.isfinite(dual_lower) else 0.0
        is_opt = (
            best.optimal
            and not any_unknown
            and not any_non_opt
            and abs(best_primal - l_global) <= 1e-4
        )
        return replace(
            best,
            dual_lower=l_global,
            primal_upper=best_primal,
            optimal=is_opt,
            pruned=tuple(pruned),
        )
    if any_unknown:
        return Unknown(lower_bound=dual_lower if math.isfinite(dual_lower) else 0.0)
    return ProvenInfeasible(
        reasons=tuple(dict.fromkeys(infeas_reasons)) or ("all_nests_infeasible",)
    )


def solve_region(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration,
) -> RegionOutcome:
    """Solves one single-regime `envelope` over all legal `LoopNest`s via Branch-and-Bound."""
    return solve_nests(source, visa, NestQuery(envelope, resolve_target(target), budget))
