"""Pure generic `Space[T, W]` list-writer container with four universal primitives."""

from __future__ import annotations

from collections.abc import Callable, Iterable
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

    def fold(self, init: S, step: Callable[[S, T], S]) -> S:
        acc = init
        for item in self.items:
            acc = step(acc, item)
        return acc
