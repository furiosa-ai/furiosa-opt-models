"""Search-space `Proof` monoid (`Funnel`, `Nogood`, lower bound, reasons) and outcome ADTs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, runtime_checkable

__all__ = [
    "Bounded", "Dominated", "FoldResult", "Funnel", "HasLive", "Infeasible",
    "Invalid", "Nogood", "Proof", "Pruned", "Solved", "StepOutcome",
]  # fmt: skip

W = TypeVar("W")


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

    def __add__(self, other: Funnel) -> Funnel:
        return self.combine(other)


@dataclass(frozen=True, slots=True)
class Nogood:
    """Minimal conflict clause matching any candidate whose co-live keys cover `keys`."""

    keys: frozenset[str]

    def matches(self, live: frozenset[str]) -> bool:
        return bool(self.keys) and self.keys <= live


@runtime_checkable
class HasLive(Protocol):
    """Protocol for candidates exposing mandatory co-live resource keys."""

    def live(self) -> frozenset[str]: ...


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


@dataclass(frozen=True, slots=True)
class Infeasible:
    reason: str
    nogood: Nogood | None = None


@dataclass(frozen=True, slots=True)
class Bounded:
    lower: float


@dataclass(frozen=True, slots=True)
class Dominated:
    pass


Pruned = Infeasible | Bounded | Dominated


@dataclass(frozen=True, slots=True)
class Invalid:
    reason: str


@dataclass(frozen=True, slots=True)
class Solved(Generic[W]):
    witness: W
    lower: float
    upper: float
    optimal: bool


StepOutcome = Solved[W] | Infeasible | Bounded | Invalid


@dataclass(frozen=True, slots=True)
class FoldResult(Generic[W]):
    """Final Branch-and-Bound result preserving `lower <= OPT_global <= upper`."""

    winner: W | None
    lower: float
    upper: float
    optimal: bool
    reasons: tuple[str, ...]
    nogoods: frozenset[Nogood]
    funnel: Funnel
    invalid: str | None = None
