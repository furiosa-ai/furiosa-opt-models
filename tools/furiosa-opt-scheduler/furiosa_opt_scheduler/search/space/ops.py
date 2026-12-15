"""Application combinators (`narrow`, `unique`, `pareto`, `reject`, `solve`) on `Space`."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

from ...result import Err, Ok, Result
from ...space import Space
from .proof import (
    Bounded,
    Dominated,
    FoldResult,
    Funnel,
    HasLive,
    Infeasible,
    Invalid,
    Nogood,
    Proof,
    Pruned,
    Solved,
    StepOutcome,
)

__all__ = ["narrow", "of", "order", "pareto", "pure", "reject", "solve", "unique"]

T = TypeVar("T")
W = TypeVar("W")


def pure(item: T) -> Space[T, Proof]:
    """Lifts a single candidate into `Space[T, Proof]` with empty `Proof`."""
    return Space.pure(item, Proof())


def of(items: Iterable[T]) -> Space[T, Proof]:
    """Lifts candidate items into `Space[T, Proof]`, recording `Funnel.raw`."""
    tup = tuple(items)
    return Space.of(tup, Proof(funnel=Funnel(raw=len(tup))))


def unique(space: Space[T, Proof], key: Callable[[T], Hashable]) -> Space[T, Proof]:
    """Deduplicates candidates via `Space.fold`, recording `Funnel.canonical`."""

    def keep(
        acc: tuple[frozenset[Hashable], tuple[T, ...]], item: T
    ) -> tuple[frozenset[Hashable], tuple[T, ...]]:
        seen, items = acc
        k = key(item)
        return acc if k in seen else (seen | {k}, (*items, item))

    _, kept = space.fold((frozenset[Hashable](), ()), keep)
    return Space(kept, space.log.combine(Proof(funnel=Funnel(canonical=len(kept)))))


def narrow(space: Space[T, Proof], check: Callable[[T], Result[T, Pruned]]) -> Space[T, Proof]:
    """Filters candidates via `Space.bind`, accumulating nogoods, bounds, and valid counts."""

    def step(item: T) -> Space[T, Proof]:
        match check(item):
            case Ok(kept):
                return Space.pure(kept, Proof(funnel=Funnel(valid=1)))
            case Err(pruned):
                match pruned:
                    case Infeasible(reason=reason, nogood=ng):
                        ngs = frozenset({ng}) if ng is not None else frozenset[Nogood]()
                        return Space.of((), Proof(nogoods=ngs, reasons=(reason,)))
                    case Bounded(lower=lb):
                        return Space.of((), Proof(lower=lb))
                    case Dominated():
                        return Space.of((), Proof())

    return space.bind(step)


def reject(
    space: Space[T, Proof],
    nogoods: frozenset[Nogood] = frozenset(),
    live: Callable[[T], frozenset[str]] | None = None,
) -> Space[T, Proof]:
    """Drops candidates covered by accumulated or supplied `Nogood`s via `Space.bind`."""
    active = space.log.nogoods | nogoods
    if not active:
        return space

    def step(item: T) -> Space[T, Proof]:
        keys: frozenset[str] = (
            live(item)
            if live is not None
            else (item.live() if isinstance(item, HasLive) else frozenset())
        )
        if any(ng.matches(keys) for ng in active):
            return Space.of((), Proof(funnel=Funnel(nogood=1)))
        return Space.pure(item, Proof())

    seeded = Space(space.items, space.log.combine(Proof(nogoods=active)))
    return seeded.bind(step)


def pareto(space: Space[T, Proof], dominates: Callable[[T, T], bool]) -> Space[T, Proof]:
    """Keeps the Pareto-undominated subset of `space.items` under `dominates`."""
    kept = tuple(
        cand
        for i, cand in enumerate(space.items)
        if not any(
            dominates(other, cand) and (not dominates(cand, other) or j < i)
            for j, other in enumerate(space.items)
            if j != i
        )
    )
    return Space(kept, space.log)


def order(space: Space[T, Proof], key: Callable[[T], float]) -> Space[T, Proof]:
    """Orders `space.items` ascending by `key` while preserving `space.log`."""
    return Space(tuple(sorted(space.items, key=key)), space.log)


@dataclass(frozen=True, slots=True)
class FoldState(Generic[W]):
    winner: W | None
    upper: float
    optimal: bool
    proof: Proof
    solved: int = 0
    invalid: str | None = None


def solve(
    space: Space[T, Proof],
    step: Callable[[T, float], StepOutcome[W]],
    bound: Callable[[T], float] | None = None,
    stop: Callable[[T], bool] | None = None,
) -> FoldResult[W]:
    """Sound Branch-and-Bound via `Space.fold`, preserving `lower <= OPT_global <= upper`."""

    def accumulate(state: FoldState[W], item: T) -> FoldState[W]:
        if state.invalid is not None:
            return state
        ngs = state.proof.nogoods
        if ngs and isinstance(item, HasLive) and any(ng.matches(item.live()) for ng in ngs):
            return FoldState(
                state.winner,
                state.upper,
                state.optimal,
                state.proof.combine(Proof(funnel=Funnel(nogood=1))),
                state.solved,
            )
        if (
            bound is not None
            and state.winner is not None
            and (lb := bound(item)) >= state.upper - 1e-9
        ):
            return FoldState(
                state.winner,
                state.upper,
                state.optimal,
                state.proof.combine(Proof(lower=lb, funnel=Funnel(bound=1))),
                state.solved,
            )
        if state.solved > 0 and stop is not None and stop(item):
            lb_skip = bound(item) if bound is not None else 0.0
            return FoldState(
                state.winner,
                state.upper,
                state.optimal,
                state.proof.combine(Proof(lower=lb_skip)),
                state.solved,
            )
        solved = state.solved + 1
        match step(item, state.upper):
            case Solved(witness=w, lower=s_lo, upper=s_hi, optimal=s_opt):
                proof = state.proof.combine(Proof(lower=s_lo, funnel=Funnel(solved=1)))
                if state.winner is None or s_hi < state.upper:
                    return FoldState(w, s_hi, s_opt, proof, solved)
                return FoldState(state.winner, state.upper, state.optimal, proof, solved)
            case Infeasible(reason=reason, nogood=ng):
                ng_set = frozenset({ng}) if ng is not None else frozenset[Nogood]()
                proof = state.proof.combine(
                    Proof(nogoods=ng_set, funnel=Funnel(solved=1), reasons=(reason,))
                )
                return FoldState(state.winner, state.upper, state.optimal, proof, solved)
            case Bounded(lower=s_lo):
                proof = state.proof.combine(Proof(lower=s_lo, funnel=Funnel(solved=1)))
                return FoldState(state.winner, state.upper, state.optimal, proof, solved)
            case Invalid(reason=reason):
                proof = state.proof.combine(Proof(funnel=Funnel(solved=1)))
                return FoldState(None, math.inf, False, proof, solved, reason)

    final = space.fold(FoldState[W](None, math.inf, False, space.log), accumulate)
    p = final.proof
    if final.invalid is not None:
        return FoldResult(None, p.lower, math.inf, False, (), p.nogoods, p.funnel, final.invalid)
    if final.winner is None:
        return FoldResult(None, p.lower, math.inf, False, p.reasons, p.nogoods, p.funnel)
    eff_lo = min(p.lower, final.upper)
    opt = final.optimal and eff_lo >= final.upper - 1e-6
    return FoldResult(final.winner, eff_lo, final.upper, opt, p.reasons, p.nogoods, p.funnel)
