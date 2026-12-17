"""Search-space `Proof` monoid, `Envelope`, and lossless `Space[T, Proof]` combinators."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple, TypeVar

from ....cost.events import Shape
from ....space import Space

__all__ = [
    "AxisRange",
    "Envelope",
    "Funnel",
    "Nogood",
    "Proof",
    "dedup_space",
    "filter_space",
    "of_space",
    "pure_space",
    "reduce_space",
]

T = TypeVar("T")


class AxisRange(NamedTuple):
    """Named runtime axis paired with its continuous integer range."""

    axis: str
    span: range


@dataclass(frozen=True, slots=True)
class Envelope:
    """Continuous runtime axis ranges covered by one compiled bucket-free binary."""

    axes: tuple[AxisRange, ...]

    def __init__(self, axes: Sequence[AxisRange | tuple[str, range]] = ()) -> None:
        normalized = tuple(
            item if isinstance(item, AxisRange) else AxisRange(item[0], item[1]) for item in axes
        )
        object.__setattr__(self, "axes", normalized)

    def corners(self) -> tuple[Shape, ...]:
        """Returns the Cartesian corner `Shape`s spanning this envelope."""
        axis_vals = [
            [(entry.axis, entry.span.start)]
            if len(entry.span) <= 1
            else [(entry.axis, entry.span.start), (entry.axis, entry.span.stop - 1)]
            for entry in self.axes
        ]
        return (
            tuple(Shape(axes=combo) for combo in product(*axis_vals)) if axis_vals else (Shape(()),)
        )

    def max_extent(self, axis: str, fallback: int = 1) -> int:
        """Returns the maximum integer extent of `axis` across this envelope."""
        for entry in self.axes:
            if entry.axis == axis or entry.axis.lower() == axis.lower():
                return max(1, entry.span.stop - 1) if len(entry.span) > 0 else fallback
        return fallback


@dataclass(frozen=True, slots=True)
class Funnel:
    """Additive candidate-pruning counters across search stages."""

    raw: int = 0
    canonical: int = 0
    valid: int = 0
    nogood: int = 0
    bound: int = 0
    solved: int = 0

    def combine(self, other: Funnel) -> Funnel:
        return Funnel(
            self.raw + other.raw,
            self.canonical + other.canonical,
            self.valid + other.valid,
            self.nogood + other.nogood,
            self.bound + other.bound,
            self.solved + other.solved,
        )


@dataclass(frozen=True, slots=True)
class Nogood:
    """Minimal conflict clause matching any candidate whose co-live keys cover `keys`."""

    keys: frozenset[str]

    def matches(self, live: frozenset[str]) -> bool:
        return bool(self.keys) and self.keys <= live


@dataclass(frozen=True, slots=True)
class Proof:
    """Monoid witness accumulating min lower bound, nogoods, funnel counts, and reasons."""

    lower: float = math.inf
    nogoods: frozenset[Nogood] = frozenset()
    funnel: Funnel = Funnel()
    reasons: tuple[str, ...] = ()

    def combine(self, other: Proof) -> Proof:
        return Proof(
            min(self.lower, other.lower),
            self.nogoods | other.nogoods,
            self.funnel.combine(other.funnel),
            tuple(dict.fromkeys((*self.reasons, *other.reasons))),
        )


def pure_space(item: T) -> Space[T, Proof]:
    """Lifts one candidate into `Space[T, Proof]` recording `Funnel(raw=1)`."""
    return Space.pure(item, Proof(funnel=Funnel(raw=1)))


def of_space(items: Iterable[T]) -> Space[T, Proof]:
    """Lifts candidate items into `Space[T, Proof]` recording `Funnel(raw=len(items))`."""
    tup = tuple(items)
    return Space.of(tup, Proof(funnel=Funnel(raw=len(tup))))


def filter_space(
    space: Space[T, Proof], pred: Callable[[T], bool], reason: Callable[[T], str]
) -> Space[T, Proof]:
    """Filters `space` via `Space.filter`, logging each rejected reason into `Proof`."""
    return space.filter(pred, lambda item: Proof(reasons=(reason(item),)))


def dedup_space(space: Space[T, Proof], key: Callable[[T], Hashable]) -> Space[T, Proof]:
    """Deduplicates `space` via `Space.dedup`, recording duplicate count in `Proof`."""
    return space.dedup(key, lambda _item: Proof(funnel=Funnel(canonical=1)))


def reduce_space(space: Space[T, Proof], dominates: Callable[[T, T], bool]) -> Space[T, Proof]:
    """Keeps Pareto-undominated items via `Space.reduce`, recording pruned count in `Proof`."""
    return space.reduce(dominates, lambda _win, _lose: Proof(funnel=Funnel(bound=1)))
