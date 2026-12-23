"""CP-SAT solver backend status ADTs (`Optimal`, `Bounded`, `ProvenInfeasible`, `Unknown`)."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Generic, TypeVar

__all__ = [
    "Bounded",
    "ModelInvalid",
    "Optimal",
    "Outcome",
    "ProvenInfeasible",
    "SolvedTiming",
    "SolvedWitness",
    "Unknown",
]

SolT = TypeVar("SolT")
BlockPath = tuple[tuple[int, int], ...]
EMPTY_INT_MAP: PyMapping[int, int] = MappingProxyType({})
EMPTY_RANK_MAP: PyMapping[BlockPath, tuple[int, ...]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class SolvedTiming:
    """Backend-extracted integer period, op `[start, end]` ticks, and active edge starts."""

    shape: int
    period: int
    starts: PyMapping[int, int]
    ends: PyMapping[int, int]
    edge_starts: PyMapping[int, int] = field(default_factory=lambda: EMPTY_INT_MAP)


@dataclass(frozen=True, slots=True)
class SolvedWitness:
    """Backend-extracted raw integer witness lifted by `ProgramLike.build_solution`."""

    tiles: PyMapping[int, int]
    hoists: PyMapping[int, bool]
    shifts: PyMapping[int, int]
    timings: tuple[SolvedTiming, ...]
    ranks: PyMapping[BlockPath, tuple[int, ...]] = field(default_factory=lambda: EMPTY_RANK_MAP)
    edge_ranks: PyMapping[int, int] = field(default_factory=lambda: EMPTY_INT_MAP)
    edge_shifts: PyMapping[int, int] = field(default_factory=lambda: EMPTY_INT_MAP)
    layouts: PyMapping[int, int] = field(default_factory=lambda: EMPTY_INT_MAP)
    edges: PyMapping[int, int] = field(default_factory=lambda: EMPTY_INT_MAP)
    methods: PyMapping[int, int] = field(default_factory=lambda: EMPTY_INT_MAP)


@dataclass(frozen=True, slots=True)
class Optimal(Generic[SolT]):
    solution: SolT
    dual: float
    primal: float


@dataclass(frozen=True, slots=True)
class Bounded(Generic[SolT]):
    solution: SolT
    dual: float
    primal: float


@dataclass(frozen=True, slots=True)
class ProvenInfeasible:
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unknown:
    dual: float


@dataclass(frozen=True, slots=True)
class ModelInvalid:
    reason: str


Outcome = Optimal[SolT] | Bounded[SolT] | ProvenInfeasible | Unknown | ModelInvalid
