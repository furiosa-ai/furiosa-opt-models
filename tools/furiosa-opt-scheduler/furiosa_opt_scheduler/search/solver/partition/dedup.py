"""Post-partition adjacent identical-regime deduplication pass."""

from __future__ import annotations

from collections.abc import Callable

from ....ir import schedule as sc
from ... import program as pg
from ..adapt import ModelInvalid
from . import sweep as sw
from .validate import Regime, RegionQuery, SolveBestOutcome, SolvedRegion

__all__ = ["dedup_regimes", "merge_leaf_regimes"]


def merge_leaf_regimes(
    r_lo: SolveBestOutcome,
    r_hi: SolveBestOutcome,
    sub_lo: pg.Envelope,
    sub_hi: pg.Envelope,
    split_info: tuple[str, int, sc.BranchReason],
) -> tuple[Regime, Regime] | ModelInvalid | None:
    """Validates a leaf-depth binary split, returning `None` to fall back to `single_regime`."""
    if isinstance(r_lo, ModelInvalid):
        return r_lo
    if isinstance(r_hi, ModelInvalid):
        return r_hi
    if not isinstance(r_lo, SolvedRegion) or not isinstance(r_hi, SolvedRegion):
        return None
    if r_lo.schedule.body == r_hi.schedule.body and sw.choice_sig(
        r_lo.program, r_lo.solution.assignment
    ) == sw.choice_sig(r_hi.program, r_hi.solution.assignment):
        return None
    ax, th, reason = split_info
    return (
        Regime.from_solved(r_lo, sub_lo, reason, ((ax, th, reason),)),
        Regime.from_solved(r_hi, sub_hi),
    )


def dedup_regimes(
    regimes: tuple[Regime, ...],
    query: RegionQuery,
    solve_fn: Callable[[RegionQuery], SolveBestOutcome],
) -> tuple[Regime, ...]:
    """Merges adjacent regimes with identical lowered schedules along their shared split axis."""
    if len(regimes) <= 1:
        return regimes
    out: list[Regime] = []
    for reg in regimes:
        if not out:
            out.append(reg)
            continue
        prev = out[-1]
        pa, ra = prev.envelope.axes, reg.envelope.axes
        diffs = [i for i, (x, y) in enumerate(zip(pa, ra, strict=False)) if x != y]
        same = (
            len(pa) == len(ra)
            and len(diffs) == 1
            and prev.fission == reg.fission
            and prev.interchange == reg.interchange
            and prev.splits == reg.splits
            and prev.fusions == reg.fusions
            and prev.subtiles == reg.subtiles
            and prev.schedule.body == reg.schedule.body
            and prev.schedule.tensors == reg.schedule.tensors
        )
        if (
            same
            and pa[diffs[0]].axis == ra[diffs[0]].axis
            and pa[diffs[0]].span.stop == ra[diffs[0]].span.start
        ):
            ax_i, cut = diffs[0], pa[diffs[0]].span.stop - 1
            ax = pa[ax_i].axis
            span = range(pa[ax_i].span.start, ra[ax_i].span.stop)
            m_env = sw.slice_envelope(prev.envelope, ax_i, span)
            res = solve_fn(query.slice_query(m_env, 0.35, floor_us=500_000.0))
            if isinstance(res, SolvedRegion):
                bnds = tuple(
                    mk for mk in (*prev.boundaries, *reg.boundaries) if (mk[0], mk[1]) != (ax, cut)
                )
                m_reg = Regime.from_solved(res, m_env, reg.boundary, bnds)
                cap = max(prev.primal_upper, reg.primal_upper) * (1.0 + query.tolerance + 1e-6)
                if m_reg.schedule.body == reg.schedule.body or m_reg.primal_upper <= cap:
                    out[-1] = m_reg
                    continue
        out.append(reg)
    return tuple(out)
