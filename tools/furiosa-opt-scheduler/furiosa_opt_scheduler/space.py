"""Pure generic `Space[T, W]` list-writer container with lossless monadic primitives."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

from .result import Monoid

__all__ = ["Space"]

T = TypeVar("T")
U = TypeVar("U")
S = TypeVar("S")
W = TypeVar("W", bound=Monoid)
V = TypeVar("V", bound=Monoid)


@dataclass(frozen=True, slots=True)
class Space(Generic[T, W]):
    """Immutable `(items, log)` pair parameterized by any `Monoid` witness `W`."""

    items: tuple[T, ...]
    log: W

    @staticmethod
    def of(items: Iterable[U], log: V) -> Space[U, V]:
        return Space(tuple(items), log)

    @staticmethod
    def pure(item: U, log: V) -> Space[U, V]:
        return Space((item,), log)

    def map(self, fn: Callable[[T], U]) -> Space[U, W]:
        return Space(tuple(fn(item) for item in self.items), self.log)

    def bind(self, fn: Callable[[T], Space[U, W]]) -> Space[U, W]:
        out: list[U] = []
        acc = self.log
        for item in self.items:
            sub = fn(item)
            out.extend(sub.items)
            acc = acc.combine(sub.log)
        return Space(tuple(out), acc)

    def filter(self, pred: Callable[[T], bool], witness: Callable[[T], W]) -> Space[T, W]:
        kept: list[T] = []
        acc = self.log
        for item in self.items:
            if pred(item):
                kept.append(item)
            else:
                acc = acc.combine(witness(item))
        return Space(tuple(kept), acc)

    def dedup(self, key: Callable[[T], Hashable], tag: Callable[[T], W]) -> Space[T, W]:
        seen: set[Hashable] = set()
        kept: list[T] = []
        acc = self.log
        for item in self.items:
            k = key(item)
            if k in seen:
                acc = acc.combine(tag(item))
            else:
                seen.add(k)
                kept.append(item)
        return Space(tuple(kept), acc)

    def reduce(self, dominates: Callable[[T, T], bool], tag: Callable[[T, T], W]) -> Space[T, W]:
        kept: list[T] = []
        acc = self.log
        for i, cand in enumerate(self.items):
            winner = next(
                (
                    other
                    for j, other in enumerate(self.items)
                    if j != i and dominates(other, cand) and (not dominates(cand, other) or j < i)
                ),
                None,
            )
            if winner is None:
                kept.append(cand)
            else:
                acc = acc.combine(tag(winner, cand))
        return Space(tuple(kept), acc)

    def fold(self, init: S, step: Callable[[S, T], S]) -> S:
        acc = init
        for item in self.items:
            acc = step(acc, item)
        return acc
