"""Index media prompt spans once and select only those intersecting each decoder chunk."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from typing import Generic, NamedTuple, TypeVar

T = TypeVar("T")


class MediaIntersection(NamedTuple, Generic[T]):
    """One chunk-clipped media span and its first source feature row."""

    start: int
    stop: int
    source_start: int
    value: T


class MediaSpanIndex(Generic[T]):
    """Sorted, disjoint media row spans with logarithmic chunk intersection lookup."""

    __slots__ = ("_regions", "_starts", "_stops")

    def __init__(self, regions: Iterable[tuple[int, int, int, T]]) -> None:
        ordered = tuple(sorted(regions, key=lambda region: region[0]))
        previous_stop = 0
        for start, stop, source_start, _ in ordered:
            if start < 0 or start >= stop:
                raise ValueError("media spans must be nonempty and start at a prompt row")
            if source_start < 0:
                raise ValueError("media source rows must start at a nonnegative row")
            if start < previous_stop:
                raise ValueError("media prompt spans overlap")
            previous_stop = stop
        self._regions = ordered
        self._starts = tuple(region[0] for region in ordered)
        self._stops = tuple(region[1] for region in ordered)

    def intersect(self, start: int, stop: int) -> tuple[MediaIntersection[T], ...]:
        """Clip indexed spans to `[start, stop)` and map their first source feature row."""
        if start < 0 or stop < start:
            raise ValueError("prompt chunk is not an ordered nonnegative row range")
        if start == stop:
            return ()
        first = bisect_right(self._stops, start)
        last = bisect_left(self._starts, stop)
        return tuple(
            MediaIntersection(
                max(start, region_start),
                min(stop, region_stop),
                source_start + max(start, region_start) - region_start,
                value,
            )
            for region_start, region_stop, source_start, value in self._regions[first:last]
        )
