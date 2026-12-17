"""Explicit `Result` sum type, `Monoid` protocol, `Derivation`, `fold`, and `collect`."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, Never, Protocol, Self, TypeVar

__all__ = ["Derivation", "Err", "Monoid", "Ok", "Result", "collect", "fold"]

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)
U = TypeVar("U")
E = TypeVar("E")
E_co = TypeVar("E_co", covariant=True)
F = TypeVar("F")
S = TypeVar("S")


class Monoid(Protocol):
    """Associative combination law for accumulating logs, bounds, or diagnostics."""

    def combine(self, other: Self) -> Self: ...


W = TypeVar("W", bound=Monoid)


@dataclass(frozen=True, slots=True)
class Ok(Generic[T_co]):
    value: T_co

    def map(self, fn: Callable[[T_co], U]) -> Ok[U]:
        return Ok(fn(self.value))

    def map_err(self, fn: Callable[[Never], F]) -> Ok[T_co]:
        del fn
        return self

    def bind(self, fn: Callable[[T_co], Result[U, E]]) -> Result[U, E]:
        return fn(self.value)


@dataclass(frozen=True, slots=True)
class Err(Generic[E_co]):
    error: E_co

    def map(self, fn: Callable[[Never], U]) -> Err[E_co]:
        del fn
        return self

    def map_err(self, fn: Callable[[E_co], F]) -> Err[F]:
        return Err(fn(self.error))

    def bind(self, fn: Callable[[Never], Result[U, E]]) -> Err[E_co]:
        del fn
        return self


Result = Ok[T_co] | Err[E_co]


def fold(init: T, steps: Iterable[S], step: Callable[[T, S], Result[T, E]]) -> Result[T, E]:
    """Monadic left fold (`foldM`) threading `Ok` state and short-circuiting on first `Err`."""
    acc: Result[T, E] = Ok(init)
    for item in steps:
        match acc:
            case Ok(val):
                acc = step(val, item)
            case Err():
                return acc
    return acc


@dataclass(frozen=True, slots=True)
class Derivation(Generic[T, S]):
    """Value paired with the ordered sequence of steps that derived it."""

    value: T
    steps: tuple[S, ...] = ()

    def step(self, rule: S, fn: Callable[[T], Result[T, E]]) -> Result[Derivation[T, S], E]:
        return fn(self.value).map(lambda nxt: Derivation(nxt, (*self.steps, rule)))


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
