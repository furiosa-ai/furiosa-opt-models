"""Structural `ProgramLike` protocols decoupling CP-SAT directly from domain layers."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence, Set
from typing import Protocol, TypeVar

from .schema import Constraint, ObjectiveMetric, ShiftScope

__all__ = [
    "EdgeDomainLike",
    "MethodVarsLike",
    "ObjectiveLike",
    "ParametersLike",
    "ProgramLike",
    "SequenceVarsLike",
    "ShapeCostLike",
    "TensorVarsLike",
    "VariablesLike",
]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
OpCo = TypeVar("OpCo", bound=int, covariant=True)
EdgeCo = TypeVar("EdgeCo", bound=int, covariant=True)


class SequenceVarsLike(Protocol[OpT]):
    @property
    def folds(self) -> PyMapping[int, tuple[int, ...]]: ...
    @property
    def hoistable(self) -> Set[OpT]: ...
    @property
    def shift_max(self) -> PyMapping[OpT, int]: ...
    @property
    def fold_of(self) -> PyMapping[OpT, int | None]: ...
    @property
    def inner_shift(self) -> Set[OpT]: ...
    @property
    def deferred(self) -> Set[OpT]: ...


class EdgeDomainLike(Protocol[OpCo, EdgeCo]):
    @property
    def id(self) -> EdgeCo: ...
    @property
    def producer(self) -> OpCo: ...
    @property
    def consumer(self) -> OpCo: ...
    @property
    def plans(self) -> PyMapping[tuple[int, int], Sequence[object]]: ...
    @property
    def distance(self) -> int: ...
    @property
    def scope(self) -> ShiftScope: ...


class TensorVarsLike(Protocol[OpT, EdgeCo]):
    @property
    def layouts(self) -> PyMapping[OpT, Sequence[object]]: ...
    @property
    def edges(self) -> Sequence[EdgeDomainLike[OpT, EdgeCo]]: ...


class MethodVarsLike(Protocol[OpT]):
    @property
    def methods(self) -> PyMapping[OpT, Sequence[object]]: ...


class VariablesLike(Protocol[OpT, EdgeCo]):
    @property
    def op_ids(self) -> Sequence[OpT]: ...
    @property
    def sequence(self) -> SequenceVarsLike[OpT]: ...
    @property
    def tensor(self) -> TensorVarsLike[OpT, EdgeCo]: ...
    @property
    def method(self) -> MethodVarsLike[OpT]: ...


class ShapeCostLike(Protocol):
    @property
    def duration_ticks(self) -> int: ...
    @property
    def resource_demands(self) -> tuple[tuple[int, int], ...]: ...


class ParametersLike(Protocol[OpT, EdgeT]):
    @property
    def shapes(self) -> Sequence[object]: ...
    @property
    def op_costs(
        self,
    ) -> PyMapping[OpT, PyMapping[tuple[int, int, int, bool], Sequence[ShapeCostLike]]]: ...
    @property
    def edge_costs(
        self,
    ) -> PyMapping[EdgeT, PyMapping[tuple[int, int, int, int], Sequence[ShapeCostLike]]]: ...
    @property
    def horizons(self) -> tuple[int, ...]: ...
    @property
    def resource_limits(self) -> PyMapping[int, int]: ...


class ObjectiveLike(Protocol):
    @property
    def metric(self) -> ObjectiveMetric: ...
    @property
    def layers(self) -> int: ...
    @property
    def scale(self) -> int: ...
    @property
    def target_ticks(self) -> tuple[int, ...]: ...


class ProgramLike(Protocol[OpT, EdgeT]):
    @property
    def variables(self) -> VariablesLike[OpT, EdgeT]: ...
    @property
    def parameters(self) -> ParametersLike[OpT, EdgeT]: ...
    @property
    def constraints(self) -> tuple[Constraint, ...]: ...
    @property
    def objective(self) -> ObjectiveLike: ...
