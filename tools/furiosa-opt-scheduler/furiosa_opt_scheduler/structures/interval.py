"""Sweep-line peak load computation over linear and periodic demand intervals."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate, chain
from operator import itemgetter

__all__ = ["DemandSpan", "peak_load", "union_length"]


@dataclass(frozen=True, slots=True)
class DemandSpan:
    """Half-open demand interval `[begin, end)` carrying a nonnegative load `amount`."""

    begin: int
    end: int
    amount: int


def union_length(intervals: Iterable[tuple[int, int]]) -> int:
    """Computes total covered length of a union of half-open `[begin, end)` intervals."""
    ordered = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not ordered:
        return 0
    lo, hi = ordered[0]
    total = 0
    for cur_lo, cur_hi in ordered[1:]:
        if cur_lo <= hi:
            hi = max(hi, cur_hi)
        else:
            total += hi - lo
            lo, hi = cur_lo, cur_hi
    return total + (hi - lo)


def peak_load(spans: Iterable[DemandSpan], period: int | None = None) -> int:
    """Computes exact peak simultaneous load over linear or periodic `[begin, end)` spans."""
    if period is not None and period <= 0:
        raise ValueError(f"period must be positive, got {period}")
    active = tuple(span for span in spans if span.amount > 0 and span.end > span.begin)
    if not active:
        return 0
    if period is None:
        events = sorted(
            chain.from_iterable(
                ((span.begin, span.amount), (span.end, -span.amount)) for span in active
            )
        )
        return max(accumulate(map(itemgetter(1), events), initial=0))
    base = 0
    events_list: list[tuple[int, int]] = []
    for span in active:
        q, r = divmod(span.end - span.begin, period)
        base += q * span.amount
        if r > 0:
            start = span.begin % period
            stop = start + r
            if stop <= period:
                events_list.extend(((start, span.amount), (stop, -span.amount)))
            else:
                events_list.extend(
                    (
                        (0, span.amount),
                        (stop - period, -span.amount),
                        (start, span.amount),
                        (period, -span.amount),
                    )
                )
    if not events_list:
        return base
    events_list.sort()
    return max(accumulate(map(itemgetter(1), events_list), initial=base))
