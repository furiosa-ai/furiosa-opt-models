"""Recursive binary `Envelope` partition with CEGIS refinement and `Branch` composition."""

from __future__ import annotations

import math
import time

from ...cost.events import Shape
from ...ir.schedule import ir as sc
from ...ir.visa.ir import VisaIr
from ...machine import Duration, Machine
from ...result import Err, Ok
from ..branch import compose_branch
from ..certificate import (
    LeafProof,
    ModelInvalid,
    PartitionOutcome,
    PartitionSolved,
    ProvenInfeasible,
    RegionSolved,
    SplitProof,
    Target,
    Unknown,
    resolve_target,
    slice_envelope,
)
from ..space.proof import Envelope
from .cegis import EvalCtx, eval_schedule_at, refine_proof
from .nest import NestQuery, solve_nests
from .polish import dedup_proof, polish_proof
from .scalar import (
    RegimeSplit,
    breakpoint_cover,
    collect_breakpoints,
    covers_within,
    find_threshold,
)

__all__ = ["MAX_PARTITION_DEPTH", "partition"]

MAX_PARTITION_DEPTH = 3


def corner_targets_of(solved: RegionSolved) -> tuple[tuple[Shape, Duration], ...]:
    """Extracts solved per-corner upper durations from a `RegionSolved` anchor."""
    shapes = solved.program.parameters.shapes
    timings = solved.solution.sequence.timings
    return tuple((sh, Duration(tm.period / 1000.0)) for sh, tm in zip(shapes, timings, strict=True))


def partition(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration,
) -> PartitionOutcome:
    """Covers `envelope` with minimal regimes via recursive binary split, CEGIS, and dedup."""
    resolved = resolve_target(target)
    if isinstance(chk := source.check(), Err):
        return ModelInvalid(f"{chk.error.rule}: {chk.error.reason}")
    total_s = max(0.1, budget.microseconds * 1e-6)
    now0 = time.monotonic()
    deadline = now0 + total_s
    phase1_dl = now0 + total_s * 0.55 if total_s >= 20.0 else deadline
    ctx = EvalCtx(source, visa, resolved, tolerance=0.03, deadline=phase1_dl)
    cache: dict[tuple[tuple[str, int, int], ...], RegionSolved] = {}

    def solve_single(
        env: Envelope, share: float, ct: tuple[tuple[Shape, Duration], ...] = (), dl: float = 0.0
    ) -> PartitionOutcome:
        now = time.monotonic()
        eff_dl = dl if dl > now + 1.5 else min(deadline, now + max(1.5, (deadline - now) * 0.4))
        rem = max(0.05, (eff_dl - now) * share)
        res = solve_nests(source, visa, NestQuery(env, resolved, Duration(rem * 1e6), ct, eff_dl))
        match res:
            case RegionSolved():
                leaf = LeafProof(env, res.derivation, res.solution, res.corner_targets)
                return PartitionSolved(
                    res.schedule, leaf, res.dual_lower, res.primal_upper, res.optimal, res.pruned
                )
            case ProvenInfeasible() | Unknown() | ModelInvalid():
                return res

    def solve_anchor(
        env: Envelope, share: float, dl: float = 0.0
    ) -> RegionSolved | ProvenInfeasible | Unknown | ModelInvalid:
        key = tuple((a.axis, a.span.start, a.span.stop) for a in env.axes)
        if key in cache:
            return cache[key]
        eff_dl = dl if dl > 0.0 else deadline
        rem = max(0.05, min(2.5, (eff_dl - time.monotonic()) * share))
        res = solve_nests(source, visa, NestQuery(env, resolved, Duration(rem * 1e6), (), eff_dl))
        if isinstance(res, RegionSolved):
            cache[key] = res
        return res

    def split_node(
        env: Envelope, depth: int, ct: tuple[tuple[Shape, Duration], ...], node_dl: float
    ) -> PartitionOutcome:
        var_axes = [(i, e) for i, e in enumerate(env.axes) if len(e.span) > 1]
        if not var_axes or depth <= 0 or time.monotonic() >= node_dl - 2.5:
            return solve_single(env, 1.0, ct, node_dl)

        share = 1.0 / max(5, 3 * len(var_axes))
        scored: list[
            tuple[
                int,
                str,
                int,
                int,
                RegimeSplit,
                bool,
                tuple[tuple[Shape, Duration], ...],
                tuple[tuple[Shape, Duration], ...],
            ]
        ] = []
        best_ct: dict[Shape, Duration] = dict(ct)

        for ax_i, entry in var_axes:
            if scored and time.monotonic() >= node_dl - 0.2:
                break
            lo, hi = entry.span.start, entry.span.stop - 1
            r_lo = solve_anchor(slice_envelope(env, ax_i, lo), share, node_dl)
            if isinstance(r_lo, ModelInvalid):
                return r_lo
            r_hi = solve_anchor(slice_envelope(env, ax_i, hi), share, node_dl)
            if isinstance(r_hi, ModelInvalid):
                return r_hi
            if not isinstance(r_lo, RegionSolved) or not isinstance(r_hi, RegionSolved):
                continue

            lo_ct, hi_ct = corner_targets_of(r_lo), corner_targets_of(r_hi)
            for sh, dur in (*lo_ct, *hi_ct):
                if sh not in best_ct or dur < best_ct[sh]:
                    best_ct[sh] = dur

            tiles = tuple(
                sorted(
                    {
                        *r_lo.solution.sequence.tiles.values(),
                        *r_hi.solution.sequence.tiles.values(),
                    }
                )
            )
            cap_th = find_threshold(
                lo,
                hi,
                lambda x, s=r_lo.schedule, i=ax_i: math.isfinite(
                    eval_schedule_at(s, ctx, env, i, x)
                ),
            )
            is_cap = cap_th is not None and not math.isfinite(
                eval_schedule_at(r_lo.schedule, ctx, env, ax_i, hi)
            )
            bp_hi = cap_th + 1 if is_cap and cap_th is not None else hi
            bps = collect_breakpoints(lo, bp_hi, tiles)
            cov = breakpoint_cover(
                (lo, hi),
                lambda x, s=r_lo.schedule, i=ax_i: eval_schedule_at(s, ctx, env, i, x),
                lambda x, s=r_hi.schedule, i=ax_i: eval_schedule_at(s, ctx, env, i, x),
                breakpoints=(*bps, *((cap_th, cap_th + 1) if cap_th is not None else ())),
                tolerance=ctx.tolerance,
            )
            scored.append((ax_i, entry.axis, lo, hi, cov, is_cap, lo_ct, hi_ct))

        if not scored:
            return solve_single(env, 1.0, ct, node_dl)

        forcing = [item for item in scored if not item[4].single_covers or item[5]]
        merged_ct = tuple(best_ct.items())
        if not forcing:
            return solve_single(env, 1.0, merged_ct, node_dl)

        if all(not item[5] for item in forcing) and max(item[4].regret for item in forcing) <= 1.15:
            full = solve_single(env, 0.35, merged_ct, node_dl)
            if isinstance(full, ModelInvalid):
                return full
            if isinstance(full, PartitionSolved):
                covers_all = all(
                    covers_within(
                        tuple(
                            eval_schedule_at(full.schedule, ctx, env, ax_i, x) for x in cov.points
                        ),
                        cov.best_costs,
                        ctx.tolerance,
                    )
                    for ax_i, _, _, _, cov, _, _, _ in forcing
                )
                if covers_all:
                    return full

        ax_i, ax_name, lo, hi, cov, _, lo_ct, hi_ct = max(
            forcing, key=lambda x: (int(x[5]), x[4].regret)
        )
        th = min(hi - 1, max(lo, cov.threshold))
        then_env = slice_envelope(env, ax_i, range(lo, th + 1))
        else_env = slice_envelope(env, ax_i, range(th + 1, hi + 1))
        now = time.monotonic()
        rem_total = node_dl - now
        if rem_total < 4.5:
            return solve_single(env, 1.0, merged_ct, node_dl)
        half_dl = now + rem_total * 0.5
        then_res = split_node(then_env, depth - 1, lo_ct, half_dl)
        if isinstance(then_res, ModelInvalid):
            return then_res
        if not isinstance(then_res, PartitionSolved):
            return solve_single(env, 1.0, merged_ct, node_dl)
        else_res = split_node(else_env, depth - 1, hi_ct, node_dl)
        if isinstance(else_res, ModelInvalid):
            return else_res
        if not isinstance(else_res, PartitionSolved):
            return solve_single(env, 1.0, merged_ct, node_dl)

        match compose_branch(ax_name, th, then_res.schedule, else_res.schedule):
            case Err(viol):
                return ModelInvalid(f"{viol.rule}: {viol.reason}")
            case Ok(composed):
                sp = SplitProof(ax_name, th, then_res.proof, else_res.proof)
                combined = PartitionSolved(
                    composed,
                    sp,
                    max(then_res.dual_lower, else_res.dual_lower),
                    max(then_res.primal_upper, else_res.primal_upper),
                    then_res.optimal and else_res.optimal,
                    (*then_res.pruned, *else_res.pruned),
                )
                return dedup_proof(combined, ctx)

    initial = split_node(envelope, MAX_PARTITION_DEPTH, (), phase1_dl)
    if not isinstance(initial, PartitionSolved):
        return initial
    if time.monotonic() < phase1_dl - 0.15 and any(len(e.span) >= 3 for e in envelope.axes):
        refined = refine_proof(initial, ctx)
        if not isinstance(refined, PartitionSolved):
            return refined
        initial = refined
    polished = polish_proof(initial, ctx, deadline)
    if isinstance(polished, ModelInvalid):
        return polished
    return dedup_proof(polished, ctx)
