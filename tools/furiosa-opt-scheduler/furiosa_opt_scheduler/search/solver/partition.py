"""Memoized 2D `Envelope` partition with full-digest cache, 2D interior checks, and code budget."""

from __future__ import annotations

import math
import time
from dataclasses import replace

from ...ir.schedule import ir as sc
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Compiler, Duration, Machine
from ...result import Err, Ok
from .. import certificate as ct
from ..branch import compose_branch
from ..space.proof import Envelope
from ..space.sequence import collect_folds
from . import scalar as sm
from .cegis import (
    EvalCtx,
    RectMemoEntry,
    eval_schedule_at,
    eval_schedule_point,
    launch_exceptions,
    point_envelope,
    rect_key,
    refine_leaf_proof,
    scan_interior_2d,
    schedule_digest,
    target_digest,
)
from .nest import NestQuery, code_admitted, code_footprint_bytes, solve_nests

__all__ = [
    "MAX_PARTITION_DEPTH",
    "code_admitted",
    "code_footprint_bytes",
    "compose_bounded",
    "partition",
    "proof_primal_upper",
    "same_leaf_decisions",
]

MAX_PARTITION_DEPTH = 3


def same_leaf_decisions(a: ct.LeafProof, b: ct.LeafProof) -> bool:
    """Returns `True` iff two adjacent `LeafProof`s carry identical structural decisions."""
    if a.derivation == b.derivation:
        return True
    sa, sb = a.solution, b.solution
    return (
        sa.sequence.tiles == sb.sequence.tiles
        and sa.sequence.hoists == sb.sequence.hoists
        and sa.sequence.shifts == sb.sequence.shifts
        and sa.sequence.ranks == sb.sequence.ranks
        and sa.sequence.edge_ranks == sb.sequence.edge_ranks
        and sa.sequence.edge_shifts == sb.sequence.edge_shifts
        and sa.tensor.selected_layouts == sb.tensor.selected_layouts
        and sa.tensor.selected_out_layouts == sb.tensor.selected_out_layouts
        and sa.tensor.selected_edge_methods == sb.tensor.selected_edge_methods
        and sa.method.selected_methods == sb.method.selected_methods
    )


def proof_primal_upper(proof: ct.Proof, compiler: Compiler, depth: int = 0) -> float:
    """Computes path-priced primal upper bound including `branch_dispatch` per `SplitProof`."""
    match proof:
        case ct.SplitProof(then_proof=tp, else_proof=ep):
            return max(
                proof_primal_upper(tp, compiler, depth + 1),
                proof_primal_upper(ep, compiler, depth + 1),
            )
        case ct.LeafProof(
            solution=sol,
            corner_targets=ct_list,
            primal_upper=leaf_u,
            metric=metric,
            layers=layers,
            scale=scale,
        ):
            disp_ticks = compiler.branch_dispatch.nominal.to_ticks() * depth
            if disp_ticks <= 0 or not ct_list:
                return leaf_u if leaf_u is not None else 0.0
            eff_scale = max(1, scale)
            finite = metric == "finite_execution_latency"
            eff_layers = max(1, layers) if finite else 1
            best_u = 0.0
            for (_sh, dur_t), tm in zip(ct_list, sol.sequence.timings, strict=False):
                tgt = max(1, dur_t.to_ticks())
                denom = max(1, eff_layers * tgt) if (finite and eff_layers > 1) else tgt
                base_ticks = tm.period * eff_layers if (finite and eff_layers > 1) else tm.period
                reg = math.ceil(((base_ticks + disp_ticks) * eff_scale) / denom)
                best_u = max(best_u, reg / eff_scale)
            return max(best_u, leaf_u or 0.0)


def compose_bounded(
    axis: str,
    threshold: int,
    then_res: ct.PartitionSolved,
    else_res: ct.PartitionSolved,
    compiler: Compiler,
) -> ct.PartitionSolved | ct.ModelInvalid | None:
    """Composes two arms under joint `code_region_bytes` & `max_code_ops` (`Tasks == 1`)."""
    match compose_branch(axis, threshold, then_res.schedule, else_res.schedule):
        case Err(viol):
            return ct.ModelInvalid(f"{viol.rule}: {viol.reason}")
        case Ok(composed):
            if not code_admitted(composed, compiler):
                return None
            sp = ct.SplitProof(axis, threshold, then_res.proof, else_res.proof)
            primal_u = proof_primal_upper(sp, compiler, 0)
            both_single = (
                isinstance(then_res.proof, ct.LeafProof)
                and isinstance(else_res.proof, ct.LeafProof)
                and all(len(a.span) <= 1 for a in then_res.proof.envelope.axes)
                and all(len(a.span) <= 1 for a in else_res.proof.envelope.axes)
            )
            dual_l = (
                max(then_res.dual_lower, else_res.dual_lower)
                if both_single
                else min(then_res.dual_lower, else_res.dual_lower)
            )
            if dual_l > primal_u + 1e-6:
                return ct.ModelInvalid(
                    f"bound inversion in split compose: {dual_l} > {primal_u}"
                )
            is_opt = (
                both_single
                and then_res.optimal
                and else_res.optimal
                and abs(dual_l - primal_u) <= 1e-4
            )
            return ct.PartitionSolved(
                composed,
                sp,
                dual_l,
                primal_u,
                is_opt,
                (*then_res.pruned, *else_res.pruned),
            )


def partition(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | ct.Target,
    budget: Duration,
) -> ct.PartitionOutcome:
    """Covers `envelope` via memoized 2D rectangle search under one monotonic deadline."""
    resolved = ct.resolve_target(target)
    if isinstance(chk := source.check(), Err):
        return ct.ModelInvalid(f"{chk.error.rule}: {chk.error.reason}")
    now0 = time.monotonic()
    total_s = max(0.0, budget.microseconds * 1e-6)
    deadline = now0 + total_s
    ctx = EvalCtx(
        source=source,
        visa=visa,
        target=resolved,
        tolerance=resolved.tolerance,
        deadline=deadline,
        tgt_digest=target_digest(resolved),
    )
    ctx = EvalCtx(
        source=source,
        visa=visa,
        target=resolved,
        tolerance=resolved.tolerance,
        deadline=deadline,
        memo=ctx.memo,
        rect_memo=ctx.rect_memo,
        sched_digests=ctx.sched_digests,
        source_digest=schedule_digest(source, ctx),
        tgt_digest=ctx.tgt_digest,
    )
    ax_fold_ids: dict[str, tuple[int, ...]] = {}
    for f in collect_folds(source):
        if f.tile is not None:
            ax_fold_ids[f.axis] = (*ax_fold_ids.get(f.axis, ()), f.fold_id)

    def to_leaf_solved(env: Envelope, res: ct.RegionSolved) -> ct.PartitionOutcome:
        if not code_admitted(res.schedule, resolved.compiler):
            return ct.Unknown(0.0)
        is_single = all(len(a.span) <= 1 for a in env.axes)
        if is_single:
            dual_l = res.dual_lower
            is_opt = res.optimal
        else:
            pt_lbs: list[float] = []
            for sh in env.corners():
                p_ent = ctx.rect_memo.get(rect_key(point_envelope(env, sh.axes), ctx))
                if p_ent is not None and math.isfinite(p_ent.dual_lower):
                    pt_lbs.append(p_ent.dual_lower)
            dual_l = min(min(pt_lbs), res.primal_upper) if pt_lbs else 0.0
            is_opt = False
        leaf = ct.LeafProof(
            env,
            res.derivation,
            res.solution,
            res.corner_targets,
            dual_l,
            res.primal_upper,
        )
        return ct.PartitionSolved(
            res.schedule, leaf, dual_l, res.primal_upper, is_opt, res.pruned
        )

    def solve_rect(
        env: Envelope, share: float, lim_dl: float = deadline, leaf_cap: int = 0
    ) -> ct.RegionOutcome:
        use_cap = (
            leaf_cap > 0
            and any(len(a.span) > 1 for a in env.axes)
            and resolved.compiler.max_code_ops > 0
            and leaf_cap < resolved.compiler.max_code_ops
        )
        rk = rect_key(env, ctx)
        cached = ctx.rect_memo.get(rk)
        if cached is not None:
            if isinstance(cached.outcome, ct.ProvenInfeasible):
                return cached.outcome
            if isinstance(cached.outcome, ct.RegionSolved):
                fits_cap = (
                    (not use_cap)
                    or len(collect_ops(cached.outcome.schedule.body)) <= leaf_cap
                )
                if fits_cap and (cached.optimal or share < 0.9):
                    return cached.outcome
            elif not use_cap and cached.optimal:
                return cached.outcome
        eff_dl = min(deadline, lim_dl)
        rem_wall = eff_dl - time.monotonic()
        if rem_wall <= 0.01:
            return cached.outcome if cached is not None else ct.Unknown(0.0)
        alloc = rem_wall * min(1.0, max(0.01, share))
        leaf_tgt = (
            replace(resolved, compiler=replace(resolved.compiler, max_code_ops=leaf_cap))
            if use_cap
            else resolved
        )
        res = solve_nests(
            source,
            visa,
            NestQuery(env, leaf_tgt, Duration(alloc * 1e6), (), eff_dl),
        )
        if use_cap:
            return res
        match res:
            case ct.RegionSolved():
                if (
                    cached is not None
                    and isinstance(cached.outcome, ct.RegionSolved)
                    and cached.outcome.primal_upper < res.primal_upper
                ):
                    keep_d = max(cached.dual_lower, res.dual_lower)
                    if keep_d > cached.outcome.primal_upper + 1e-6:
                        return ct.ModelInvalid(
                            f"bound inversion on resume: {keep_d} > {cached.outcome.primal_upper}"
                        )
                    merged = ct.RegionSolved(
                        schedule=cached.outcome.schedule,
                        nest_schedule=cached.outcome.nest_schedule,
                        derivation=cached.outcome.derivation,
                        program=cached.outcome.program,
                        solution=cached.outcome.solution,
                        dual_lower=keep_d,
                        primal_upper=cached.outcome.primal_upper,
                        optimal=cached.outcome.optimal,
                        corner_targets=cached.outcome.corner_targets,
                        pruned=cached.outcome.pruned,
                    )
                    ctx.rect_memo[rk] = RectMemoEntry(merged, keep_d, merged.optimal)
                    return merged
                ctx.rect_memo[rk] = RectMemoEntry(res, res.dual_lower, res.optimal)
                return res
            case ct.ProvenInfeasible():
                ctx.rect_memo[rk] = RectMemoEntry(res, math.inf, True)
                return res
            case ct.Unknown(lower_bound=lb):
                best_lb = max(lb, cached.dual_lower) if cached is not None else lb
                if cached is not None and isinstance(cached.outcome, ct.RegionSolved):
                    return cached.outcome
                unk = ct.Unknown(best_lb)
                ctx.rect_memo[rk] = RectMemoEntry(unk, best_lb, False)
                return unk
            case ct.ModelInvalid():
                return res

    def solve_single(
        env: Envelope, share: float, lim_dl: float = deadline, leaf_cap: int = 0
    ) -> ct.PartitionOutcome:
        is_multi = any(len(a.span) > 1 for a in env.axes)
        res = solve_rect(env, share, lim_dl, leaf_cap=leaf_cap)
        match res:
            case ct.RegionSolved():
                return to_leaf_solved(env, res)
            case ct.ModelInvalid():
                return res
            case ct.ProvenInfeasible() | ct.Unknown():
                return ct.Unknown(0.0) if is_multi else res

    def compose_fn(
        ax: str, th: int, tr: ct.PartitionSolved, er: ct.PartitionSolved
    ) -> ct.PartitionSolved | ct.ModelInvalid | None:
        return compose_bounded(ax, th, tr, er, resolved.compiler)

    def dedup_adjacent(built: ct.PartitionSolved, env: Envelope) -> ct.PartitionOutcome:
        match built.proof:
            case ct.SplitProof(then_proof=tp, else_proof=ep) if (
                isinstance(tp, ct.LeafProof)
                and isinstance(ep, ct.LeafProof)
                and same_leaf_decisions(tp, ep)
                and not launch_exceptions(env)
            ):
                rk = rect_key(env, ctx)
                cached = ctx.rect_memo.get(rk)
                if (
                    cached is not None
                    and isinstance(cached.outcome, ct.RegionSolved)
                    and cached.outcome.primal_upper <= built.primal_upper + ctx.tolerance
                ):
                    return to_leaf_solved(env, cached.outcome)
                return built
            case _:
                return built

    def axis_is_invariant(sched: sc.ScheduleIr, env: Envelope, ax_i: int) -> bool:
        entry = env.axes[ax_i]
        lo, hi = entry.span.start, entry.span.stop - 1
        if entry.axis in ax_fold_ids:
            return False
        if any(any(a == entry.axis for a, _ in coords) for coords, _ in env.launches):
            return False
        sl_lo = ct.slice_envelope(env, ax_i, lo).corners()
        sl_hi = ct.slice_envelope(env, ax_i, hi).corners()
        for c_lo, c_hi in zip(sl_lo, sl_hi, strict=True):
            v_lo = eval_schedule_point(sched, ctx, point_envelope(env, c_lo.axes))
            v_hi = eval_schedule_point(sched, ctx, point_envelope(env, c_hi.axes))
            if not math.isfinite(v_lo) or not math.isfinite(v_hi) or abs(v_lo - v_hi) > 1e-6:
                return False
        return True

    max_ops_lim = resolved.compiler.max_code_ops
    src_ops_n = max(1, len(collect_ops(source.body)))

    def split_node(
        env: Envelope,
        depth: int,
        fixed: frozenset[str] = frozenset(),
        node_dl: float = deadline,
        limits: tuple[int, int] = (4, max_ops_lim),
    ) -> ct.PartitionOutcome:
        lex_depth, op_cap = limits
        lex_pts = launch_exceptions(env)
        if lex_pts:
            if lex_depth <= 0 or time.monotonic() >= node_dl - 0.02:
                return ct.Unknown(0.0)
            pt_m = {a.axis: a.span.start for a in lex_pts[0].axes}
            for ax_i, entry in enumerate(env.axes):
                lo, hi = entry.span.start, entry.span.stop - 1
                pv = pt_m[entry.axis]
                if len(entry.span) >= 3 and lo < pv < hi:
                    th = pv if pv == hi - 1 else pv - 1
                    t_env = ct.slice_envelope(env, ax_i, range(lo, th + 1))
                    e_env = ct.slice_envelope(env, ax_i, range(th + 1, hi + 1))
                    half_dl = time.monotonic() + (node_dl - time.monotonic()) * 0.5
                    nxt_lim = (lex_depth - 1, op_cap)
                    t_res = split_node(t_env, depth, fixed, half_dl, nxt_lim)
                    e_res = split_node(e_env, depth, fixed, node_dl, nxt_lim)
                    if isinstance(t_res, ct.ModelInvalid):
                        return t_res
                    if isinstance(e_res, ct.ModelInvalid):
                        return e_res
                    if isinstance(t_res, ct.PartitionSolved) and isinstance(
                        e_res, ct.PartitionSolved
                    ):
                        built_lx = compose_fn(entry.axis, th, t_res, e_res)
                        if isinstance(built_lx, ct.ModelInvalid):
                            return built_lx
                        if built_lx is not None:
                            return built_lx
                    return ct.Unknown(0.0)
            return ct.Unknown(0.0)

        var_axes = [
            (i, e) for i, e in enumerate(env.axes) if len(e.span) > 1 and e.axis not in fixed
        ]
        if not var_axes or depth <= 0 or (op_cap > 0 and op_cap < 2 * src_ops_n):
            return solve_single(env, 1.0, node_dl, leaf_cap=op_cap)
        rem_node = node_dl - time.monotonic()
        if rem_node <= 0.005:
            return ct.Unknown(0.0)

        t_r0 = time.monotonic()
        root_share = (
            min(0.18, 9.0 / rem_node)
            if depth >= MAX_PARTITION_DEPTH
            else min(0.32, max(0.18, 8.5 / rem_node))
        )
        root_res = solve_rect(env, root_share, node_dl)
        root_wall = time.monotonic() - t_r0
        if isinstance(root_res, ct.ModelInvalid):
            return root_res

        invariant_axes: set[str] = set()
        interior_overflow: Envelope | None = None
        corners_ok = False
        corner_per: dict[tuple[tuple[str, int], ...], int] = {}
        if isinstance(root_res, ct.RegionSolved):
            r_sched = root_res.schedule
            r_tiles = tuple(
                sorted({t for t in root_res.solution.sequence.tiles.values() if t > 1})
            )
            r_corners = env.corners()
            r_timings = root_res.solution.sequence.timings
            corner_per = {
                sh.axes: tm.period for sh, tm in zip(r_corners, r_timings, strict=False)
            }
            corners_ok = len(corner_per) == len(r_corners)
            worst_corner_ratio = root_res.primal_upper
            for ax_i, entry in var_axes:
                if entry.axis in ax_fold_ids or any(
                    any(a == entry.axis for a, _ in coords) for coords, _ in env.launches
                ):
                    continue
                lo, hi = entry.span.start, entry.span.stop - 1
                sl_lo = ct.slice_envelope(env, ax_i, lo).corners()
                sl_hi = ct.slice_envelope(env, ax_i, hi).corners()
                same_corners = corners_ok and all(
                    corner_per.get(c_lo.axes) == corner_per.get(c_hi.axes)
                    for c_lo, c_hi in zip(sl_lo, sl_hi, strict=True)
                )
                if same_corners or (
                    not corners_ok
                    and time.monotonic() < deadline - 0.5
                    and axis_is_invariant(r_sched, env, ax_i)
                ):
                    invariant_axes.add(entry.axis)
            hit_2d = (
                None
                if time.monotonic() >= deadline - 0.5
                else scan_interior_2d(r_sched, env, r_tiles, ctx)
            )
            if hit_2d is not None and not math.isfinite(hit_2d[1]):
                interior_overflow = hit_2d[0]
            if (
                corners_ok
                and interior_overflow is None
                and hit_2d is None
                and worst_corner_ratio <= 1.0 + ctx.tolerance + 1e-6
            ):
                return to_leaf_solved(env, root_res)
            if interior_overflow is None and time.monotonic() >= node_dl - 0.5:
                return to_leaf_solved(env, root_res)

        if interior_overflow is not None:
            pt_m = {a.axis: a.span.start for a in interior_overflow.axes}
            for ax_i, entry in var_axes:
                lo, hi = entry.span.start, entry.span.stop - 1
                if lo < pt_m[entry.axis] < hi:
                    th = min(hi - 1, max(lo, pt_m[entry.axis] - 1))
                    t_env = ct.slice_envelope(env, ax_i, range(lo, th + 1))
                    e_env = ct.slice_envelope(env, ax_i, range(th + 1, hi + 1))
                    half_dl = time.monotonic() + (node_dl - time.monotonic()) * 0.5
                    t_res = split_node(t_env, depth - 1, fixed | invariant_axes, half_dl)
                    e_res = split_node(e_env, depth - 1, fixed | invariant_axes, node_dl)
                    if isinstance(t_res, ct.ModelInvalid):
                        return t_res
                    if isinstance(e_res, ct.ModelInvalid):
                        return e_res
                    if isinstance(t_res, ct.PartitionSolved) and isinstance(
                        e_res, ct.PartitionSolved
                    ):
                        built_ov = compose_fn(entry.axis, th, t_res, e_res)
                        if isinstance(built_ov, ct.ModelInvalid):
                            return built_ov
                        if built_ov is not None:
                            return built_ov
                    return ct.Unknown(0.0)

        active_axes = [(i, e) for i, e in var_axes if e.axis not in invariant_axes]
        if not active_axes:
            return (
                to_leaf_solved(env, root_res)
                if isinstance(root_res, ct.RegionSolved)
                else solve_single(env, 1.0, node_dl)
            )

        if isinstance(root_res, ct.RegionSolved) and corners_ok:
            def ax_priority(item: tuple[int, object]) -> tuple[int, int]:
                ai = item[0]
                ent = env.axes[ai]
                lo_c = ct.slice_envelope(env, ai, ent.span.start).corners()
                hi_c = ct.slice_envelope(env, ai, ent.span.stop - 1).corners()
                same_c = int(
                    all(
                        corner_per.get(c_l.axes) == corner_per.get(c_h.axes)
                        for c_l, c_h in zip(lo_c, hi_c, strict=True)
                    )
                )
                non_fold = int(
                    ent.axis not in ax_fold_ids
                    and not any(any(a == ent.axis for a, _ in coords) for coords, _ in env.launches)
                )
                return (non_fold, same_c)

            active_axes.sort(key=ax_priority)

        rem_probe = max(0.05, node_dl - time.monotonic())
        share = min(0.42, max(0.22, 10.0 / rem_probe), 1.0 / max(2, len(active_axes)))
        scored: list[tuple[int, str, int, int, sm.RegimeSplit, bool, int | None]] = []
        for ax_i, entry in active_axes:
            if scored and time.monotonic() >= node_dl - 0.15:
                break
            is_non_fold_non_launch = entry.axis not in ax_fold_ids and not any(
                any(a == entry.axis for a, _ in coords) for coords, _ in env.launches
            )
            if scored and is_non_fold_non_launch and (
                any(not it[4].single_covers or it[5] for it in scored)
                or (node_dl - time.monotonic()) < 15.0
            ):
                break
            if any(not it[4].single_covers or it[5] for it in scored) and (
                node_dl - time.monotonic() < total_s * 0.65
            ):
                break
            lo, hi = entry.span.start, entry.span.stop - 1
            r_lo = solve_rect(ct.slice_envelope(env, ax_i, lo), share, node_dl)
            if isinstance(r_lo, ct.ModelInvalid):
                return r_lo
            if isinstance(r_lo, ct.RegionSolved):
                fids = ax_fold_ids.get(entry.axis) or ()
                lo_t = tuple(
                    r_lo.solution.sequence.tiles[fid]
                    for fid in fids
                    if fid in r_lo.solution.sequence.tiles
                    and r_lo.solution.sequence.tiles[fid] > 1
                )
                if (
                    lo_t
                    and all((lo + t - 1) // t == (hi + t - 1) // t for t in lo_t)
                    and math.isfinite(eval_schedule_at(r_lo.schedule, ctx, env, ax_i, hi))
                ):
                    cov = sm.RegimeSplit((lo, hi), (1.0, 1.0), (1.0, 1.0), lo, 1.0, True)
                    scored.append((ax_i, entry.axis, lo, hi, cov, False, None))
                    continue
            r_hi = solve_rect(ct.slice_envelope(env, ax_i, hi), share, node_dl)
            if isinstance(r_hi, ct.ModelInvalid):
                return r_hi
            if not isinstance(r_lo, ct.RegionSolved) or not isinstance(r_hi, ct.RegionSolved):
                continue
            tiles = tuple(
                sorted(
                    {
                        *r_lo.solution.sequence.tiles.values(),
                        *r_hi.solution.sequence.tiles.values(),
                    }
                )
            )
            if r_lo.schedule == r_hi.schedule:
                cov = sm.RegimeSplit((lo, hi), (1.0, 1.0), (1.0, 1.0), lo, 1.0, True)
                scored.append((ax_i, entry.axis, lo, hi, cov, False, None))
                continue
            hi_ok = math.isfinite(eval_schedule_at(r_lo.schedule, ctx, env, ax_i, hi))
            cap_th: int | None = None
            if not hi_ok:
                lo_t_hint = sorted(
                    {t for t in r_lo.solution.sequence.tiles.values() if lo <= t < hi}
                )
                for th_c in lo_t_hint:
                    if math.isfinite(
                        eval_schedule_at(r_lo.schedule, ctx, env, ax_i, th_c)
                    ) and not math.isfinite(
                        eval_schedule_at(r_lo.schedule, ctx, env, ax_i, th_c + 1)
                    ):
                        cap_th = th_c
                        break
                if cap_th is None:
                    cap_th = sm.find_threshold(
                        lo,
                        hi,
                        lambda x, s=r_lo.schedule, i=ax_i: math.isfinite(
                            eval_schedule_at(s, ctx, env, i, x)
                        ),
                    )
            is_cap = cap_th is not None and not hi_ok
            bp_hi = cap_th + 1 if is_cap and cap_th is not None else hi
            bps = sm.collect_breakpoints(lo, bp_hi, tiles)
            cand_bps = (*((cap_th, cap_th + 1) if cap_th is not None else ()), *bps)
            bp_rem = node_dl - time.monotonic()
            bp_dl = min(node_dl - 0.5, time.monotonic() + min(3.0, max(0.2, bp_rem * 0.15)))
            kept_bps: list[int] = [lo, hi]
            eval_schedule_at(r_lo.schedule, ctx, env, ax_i, lo)
            eval_schedule_at(r_hi.schedule, ctx, env, ax_i, lo)
            eval_schedule_at(r_lo.schedule, ctx, env, ax_i, hi)
            eval_schedule_at(r_hi.schedule, ctx, env, ax_i, hi)
            for x in cand_bps:
                if x in (lo, hi) or x in kept_bps or not (lo < x < hi):
                    continue
                if len(kept_bps) > 2 and time.monotonic() >= bp_dl:
                    break
                eval_schedule_at(r_lo.schedule, ctx, env, ax_i, x)
                eval_schedule_at(r_hi.schedule, ctx, env, ax_i, x)
                kept_bps.append(x)
            cov = sm.breakpoint_cover(
                (lo, hi),
                lambda x, s=r_lo.schedule, i=ax_i: eval_schedule_at(s, ctx, env, i, x),
                lambda x, s=r_hi.schedule, i=ax_i: eval_schedule_at(s, ctx, env, i, x),
                breakpoints=kept_bps,
                tolerance=ctx.tolerance,
            )
            scored.append((ax_i, entry.axis, lo, hi, cov, is_cap, cap_th))

        forcing = [item for item in scored if not item[4].single_covers or item[5]]
        if not forcing:
            return (
                to_leaf_solved(env, root_res)
                if isinstance(root_res, ct.RegionSolved)
                else ct.Unknown(0.0)
            )

        if isinstance(root_res, ct.RegionSolved):
            covers_all = all(
                all(
                    sm.relative_ratio(eval_schedule_at(root_res.schedule, ctx, env, ax_i, x), ref)
                    <= 1.0 + ctx.tolerance + 1e-6
                    for x, ref in reversed(tuple(zip(cov.points, cov.best_costs, strict=True)))
                )
                for ax_i, _, _, _, cov, _, _ in forcing
            )
            if covers_all:
                return to_leaf_solved(env, root_res)

        ax_i, ax_name, lo, hi, cov, is_cap, cap_th = max(
            forcing, key=lambda x: (int(x[5]), x[4].regret)
        )
        raw_th = min(cap_th, cov.threshold) if is_cap and cap_th is not None else cov.threshold
        th = min(hi - 1, max(lo, raw_th))
        then_env = ct.slice_envelope(env, ax_i, range(lo, th + 1))
        else_env = ct.slice_envelope(env, ax_i, range(th + 1, hi + 1))
        if time.monotonic() >= node_dl - 0.15:
            return (
                to_leaf_solved(env, root_res)
                if isinstance(root_res, ct.RegionSolved)
                else solve_single(env, 1.0, node_dl)
            )
        child_fixed = (
            fixed
            | invariant_axes
            | frozenset(ax for _, ax, _, _, c, is_c, _ in scored if c.single_covers and not is_c)
        )
        def log_weight(e: Envelope) -> float:
            return sum(
                math.log2((a.span.stop - 1) / max(1, a.span.start))
                for a in e.axes
                if len(a.span) > 1 and (a.axis in ax_fold_ids or not ax_fold_ids)
            )

        rem_split = node_dl - time.monotonic()
        w_then, w_else = max(0.5, log_weight(then_env)), max(0.5, log_weight(else_env))
        is_single_tile_cap = is_cap and cap_th is not None and th == cap_th
        if is_single_tile_cap:
            then_depth = 0
            then_bud = min(rem_split * 0.24, max(6.0, root_wall * 1.2))
        else:
            then_frac = min(0.75, max(0.28, w_then / (w_then + w_else)))
            then_bud = rem_split * then_frac
            min_sub_bud = max(0.25, min(24.0, root_wall * 3.5))
            then_depth = depth - 1 if (depth > 1 and then_bud >= min_sub_bud) else 0
            if then_depth == 0:
                then_bud = min(rem_split * 0.45, max(then_bud, min(6.5, root_wall * 1.2)))
        half_dl = time.monotonic() + then_bud
        if op_cap > 0 and then_depth == 0:
            cap_div = 3 if depth >= 2 else 2
            then_cap = min(op_cap - src_ops_n, max(src_ops_n + 32, op_cap // cap_div))
        else:
            then_cap = max(src_ops_n, op_cap - src_ops_n) if op_cap > 0 else 0
        then_res = split_node(then_env, then_depth, child_fixed, half_dl, (lex_depth, then_cap))
        if isinstance(then_res, ct.ModelInvalid):
            return then_res
        if not isinstance(then_res, ct.PartitionSolved):
            if isinstance(root_res, ct.RegionSolved):
                return to_leaf_solved(env, root_res)
            if node_dl - time.monotonic() > 0.5:
                return solve_single(env, 1.0, node_dl, leaf_cap=op_cap)
            return ct.Unknown(0.0)
        then_ops_n = len(collect_ops(then_res.schedule.body))
        else_cap = max(0, op_cap - then_ops_n) if op_cap > 0 else 0
        rem_else = node_dl - time.monotonic()
        min_else_bud = max(0.25, min(18.0, root_wall * 3.0))
        else_can_split = else_cap == 0 or else_cap >= 2 * src_ops_n
        else_depth = depth - 1 if (depth > 1 and rem_else >= min_else_bud and else_can_split) else 0
        else_res = split_node(else_env, else_depth, child_fixed, node_dl, (lex_depth, else_cap))
        if isinstance(else_res, ct.ModelInvalid):
            return else_res
        if (
            not isinstance(else_res, ct.PartitionSolved)
            and else_depth > 0
            and node_dl - time.monotonic() > 0.5
        ):
            else_res = solve_single(else_env, 1.0, node_dl, leaf_cap=else_cap)
            if isinstance(else_res, ct.ModelInvalid):
                return else_res
        if not isinstance(else_res, ct.PartitionSolved):
            if isinstance(root_res, ct.RegionSolved):
                return to_leaf_solved(env, root_res)
            if node_dl - time.monotonic() > 0.5:
                return solve_single(env, 1.0, node_dl, leaf_cap=op_cap)
            return ct.Unknown(0.0)
        built = compose_fn(ax_name, th, then_res, else_res)
        if isinstance(built, ct.ModelInvalid):
            return built
        if built is None and isinstance(else_res.proof, ct.SplitProof):
            rem_fb = node_dl - time.monotonic()
            if rem_fb > 0.5:
                fb_else = solve_single(else_env, 1.0, node_dl)
                if isinstance(fb_else, ct.PartitionSolved):
                    built = compose_fn(ax_name, th, then_res, fb_else)
                    if isinstance(built, ct.ModelInvalid):
                        return built
        if built is None and isinstance(then_res.proof, ct.SplitProof):
            rem_fb = node_dl - time.monotonic()
            if rem_fb > 0.5:
                fb_then = solve_single(then_env, 1.0, node_dl)
                if isinstance(fb_then, ct.PartitionSolved):
                    built = compose_fn(ax_name, th, fb_then, else_res)
                    if isinstance(built, ct.ModelInvalid):
                        return built
        if built is None:
            return (
                to_leaf_solved(env, root_res)
                if isinstance(root_res, ct.RegionSolved)
                else ct.Unknown(0.0)
            )
        return dedup_adjacent(built, env)

    initial = split_node(envelope, MAX_PARTITION_DEPTH)
    if not isinstance(initial, ct.PartitionSolved):
        return initial
    if (
        isinstance(initial.proof, ct.LeafProof)
        and time.monotonic() < deadline - 0.15
        and any(len(e.span) >= 3 for e in envelope.axes)
    ):
        refined = refine_leaf_proof(initial.proof, initial.schedule, ctx, solve_rect, compose_fn)
        if isinstance(refined, ct.ModelInvalid | ct.Unknown):
            return refined
        if isinstance(refined, ct.PartitionSolved) and refined.proof != initial.proof:
            return refined
    return initial
