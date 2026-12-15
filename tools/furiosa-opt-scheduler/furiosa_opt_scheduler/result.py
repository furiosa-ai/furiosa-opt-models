"""Explicit `Result` sum type, `Monoid` protocol, and applicative `collect`."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, Never, Protocol, Self, TypeVar

__all__ = ["Err", "Monoid", "Ok", "Result", "collect"]

T = TypeVar("T")
U = TypeVar("U")
E = TypeVar("E")


class Monoid(Protocol):
    """Associative combination law for accumulating logs, bounds, or diagnostics."""

    def combine(self, other: Self) -> Self: ...


W = TypeVar("W", bound=Monoid)


@dataclass(frozen=True, slots=True)
class Ok(Generic[T]):
    value: T

    def map(self, fn: Callable[[T], U]) -> Ok[U]:
        return Ok(fn(self.value))

    def bind(self, fn: Callable[[T], Result[U, E]]) -> Result[U, E]:
        return fn(self.value)


@dataclass(frozen=True, slots=True)
class Err(Generic[E]):
    error: E

    def map(self, fn: Callable[[Never], U]) -> Err[E]:
        return self

    def bind(self, fn: Callable[[Never], Result[U, E]]) -> Err[E]:
        return self


Result = Ok[T] | Err[E]


def collect(results: Iterable[Result[T, W]], empty: W) -> Result[tuple[T, ...], W]:
    """Collects all `Ok` values or accumulates every `Err` via `Monoid.combine`."""
    values: list[T] = []
    acc = empty
    failed = False
    for res in results:
        match res:
            case Ok(value):
                values.append(value)
            case Err(error):
                acc = acc.combine(error)
                failed = True
    return Err(acc) if failed else Ok(tuple(values))
