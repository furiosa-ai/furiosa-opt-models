"""Bounded 1D/box scalar minimization and non-monotonic breakpoint minimax covers."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate

__all__ = [
    "RegimeSplit",
    "breakpoint_cover",
    "collect_breakpoints",
    "covers_within",
    "find_threshold",
    "minimax_split",
    "minimize",
    "minimize_box",
]

GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True, slots=True)
class RegimeSplit:
    """Result of a 1D non-monotonic minimax breakpoint sweep over an integer span."""

    points: tuple[int, ...]
    lower_costs: tuple[float, ...]
    upper_costs: tuple[float, ...]
    threshold: int
    regret: float
    single_covers: bool

    @property
    def best_costs(self) -> tuple[float, ...]:
        """Pointwise lower envelope across the lower and upper endpoint candidates."""
        return tuple(min(a, b) for a, b in zip(self.lower_costs, self.upper_costs, strict=True))


def minimize(
    objective: Callable[[float], float],
    lo: float,
    hi: float,
    tol: float = 1e-4,
    max_iters: int = 40,
) -> tuple[float, float]:
    """Minimizes scalar `objective` over `[lo, hi]` and returns `(best_x, best_value)`."""
    if lo > hi:
        raise ValueError(f"lo ({lo}) must be <= hi ({hi})")
    if lo == hi:
        return (lo, objective(lo))
    a, b = lo, hi
    c = b - GOLDEN_RATIO * (b - a)
    d = a + GOLDEN_RATIO * (b - a)
    fc, fd = objective(c), objective(d)
    step = 0
    while step < max_iters and (b - a) > tol:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - GOLDEN_RATIO * (b - a)
            fc = objective(c)
        else:
            a, c, fc = c, d, fd
            d = a + GOLDEN_RATIO * (b - a)
            fd = objective(d)
        step += 1
    mid = 0.5 * (a + b)
    fmid = objective(mid)
    return min(((c, fc), (d, fd), (mid, fmid)), key=lambda pair: pair[1])


def minimize_box(
    objective: Callable[[tuple[float, ...]], float],
    initial: tuple[float, ...],
    bounds: Sequence[tuple[float, float]],
    rounds: int = 2,
    tol: float = 1e-4,
) -> tuple[float, ...]:
    """Minimizes `objective` over a Cartesian box of scalar bounds."""
    if len(initial) != len(bounds):
        raise ValueError(f"initial length ({len(initial)}) != bounds length ({len(bounds)})")

    def sweep_axis(vec: tuple[float, ...], axis: int) -> tuple[float, ...]:
        lo, hi = bounds[axis]
        cur_val = objective(vec)
        best_x, best_val = minimize(
            lambda x: objective((*vec[:axis], x, *vec[axis + 1 :])), lo, hi, tol
        )
        if best_val >= cur_val:
            return vec
        return (*vec[:axis], best_x, *vec[axis + 1 :])

    indices = tuple(range(len(bounds))) * max(0, rounds)
    return reduce(sweep_axis, indices, initial)


def breakpoint_cover(
    span: tuple[int, int],
    eval_lower: Callable[[int], float],
    eval_upper: Callable[[int], float],
    breakpoints: Sequence[int] = (),
    tolerance: float = 0.03,
) -> RegimeSplit:
    """Computes an assumption-free 1D minimax split over integer `span = (lo, hi)`."""
    lo, hi = span
    pts = (lo,) if lo >= hi else tuple(sorted({lo, hi, *(x for x in breakpoints if lo <= x <= hi)}))
    lower_costs = tuple(eval_lower(x) for x in pts)
    upper_costs = tuple(eval_upper(x) for x in pts)
    best = tuple(min(a, b) for a, b in zip(lower_costs, upper_costs, strict=True))
    covered = covers_within(lower_costs, best, tolerance) or covers_within(
        upper_costs, best, tolerance
    )
    threshold, regret = minimax_split(pts, lower_costs, upper_costs)
    return RegimeSplit(
        points=pts,
        lower_costs=lower_costs,
        upper_costs=upper_costs,
        threshold=threshold,
        regret=regret,
        single_covers=covered,
    )


def collect_breakpoints(
    lo: int,
    hi: int,
    periods: Sequence[int] = (),
    *,
    extra: Iterable[int] = (),
) -> tuple[int, ...]:
    """Collects all sorted 1D breakpoints: endpoints, extras, and `k * p`, `k * p + 1` jumps."""
    if lo >= hi:
        return (lo,)
    base = {lo, hi, *(x for x in extra if lo <= x <= hi)}
    jumps = (
        x
        for period in sorted({v for v in periods if v > 1})
        for k in range(max(1, lo // period), hi // period + 1)
        for x in (k * period, k * period + 1)
        if lo <= x <= hi
    )
    return tuple(sorted(base.union(jumps)))


def find_threshold(
    lo: int,
    hi: int,
    feasible: Callable[[int], bool],
    usage: Callable[[int], tuple[int, int]] | None = None,
) -> int | None:
    """Locates the exact integer `x` where `feasible` transitions True -> False, or `None`."""
    if lo >= hi or not feasible(lo) or feasible(hi):
        return None
    left, right = lo, hi - 1
    if usage is not None:
        used_lo, limit = usage(lo)
        used_hi, limit_hi = usage(hi)
        if used_hi > used_lo and used_lo <= limit < used_hi and limit_hi > 0:
            est = max(
                left, min(right, lo + int((limit - used_lo) * (hi - lo) // (used_hi - used_lo)))
            )
            left, right = (est, right) if feasible(est) else (left, est - 1)
    while left < right:
        mid = (left + right + 1) // 2
        left, right = (mid, right) if feasible(mid) else (left, mid - 1)
    return left


def covers_within(
    candidate: Sequence[float], reference: Sequence[float], tolerance: float = 0.03
) -> bool:
    """Returns `True` iff `candidate` stays within `(1 + tolerance) * reference` at every point."""
    return all(
        relative_ratio(cand, ref) <= 1.0 + tolerance + 1e-6
        for cand, ref in zip(candidate, reference, strict=True)
    )


def minimax_split(
    points: Sequence[int], lower_costs: Sequence[float], upper_costs: Sequence[float]
) -> tuple[int, float]:
    """Finds `(threshold, regret)` minimizing worst relative regret without monotonicity."""
    count = len(points)
    if count <= 1:
        return (points[0], 1.0)
    best = tuple(min(a, b) for a, b in zip(lower_costs, upper_costs, strict=True))
    pref_ratios = (
        relative_ratio(cost, ref) for cost, ref in zip(lower_costs[:-1], best[:-1], strict=True)
    )
    pref = tuple(accumulate(pref_ratios, max, initial=1.0))[1:]
    suff_ratios = (
        relative_ratio(cost, ref)
        for cost, ref in zip(reversed(upper_costs[1:]), reversed(best[1:]), strict=True)
    )
    suff = tuple(reversed(tuple(accumulate(suff_ratios, max, initial=1.0))[1:]))
    regrets = tuple(max(p, s) for p, s in zip(pref, suff, strict=True))
    min_reg = min(regrets)
    best_idx = max(
        idx
        for idx, reg in enumerate(regrets)
        if reg <= min_reg + 1e-9 or (math.isinf(min_reg) and math.isinf(reg))
    )
    return (points[best_idx], regrets[best_idx])


def relative_ratio(cost: float, best: float) -> float:
    """Computes `cost / best` handling infinite and zero boundary values."""
    if not math.isfinite(best):
        return 1.0
    if not math.isfinite(cost):
        return math.inf
    return (1.0 if cost <= 0.0 else math.inf) if best <= 0.0 else cost / best
