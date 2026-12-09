"""Generic multi-objective Pareto frontier filter."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Generic, TypeVar

T = TypeVar("T")
K = TypeVar("K")


class ParetoFrontier(Generic[T]):
    @staticmethod
    def filter_vectors(
        items: Sequence[T], cost_fn: Callable[[T], tuple[float, ...]], *, tol: float = 1e-12
    ) -> list[T]:
        if len(items) <= 1:
            return list(items)
        raw = sorted(
            ((cost_fn(x), i, x) for i, x in enumerate(items)),
            key=lambda r: (sum(r[0]), r[0], r[1]),
        )
        kcs: list[tuple[float, ...]] = []
        out: list[T] = []
        for vec, _, item in raw:
            n = len(vec)
            if not any(all(kc[i] <= vec[i] + tol for i in range(n)) for kc in kcs):
                kcs.append(vec)
                out.append(item)
        return out

    @staticmethod
    def filter_grouped(
        items: Iterable[T],
        key_fn: Callable[[T], K],
        cost_fn: Callable[[T], tuple[float, ...]],
        *,
        tol: float = 1e-12,
    ) -> list[T]:
        bks: dict[K, list[T]] = {}
        for x in items:
            bks.setdefault(key_fn(x), []).append(x)
        return [y for g in bks.values() for y in ParetoFrontier.filter_vectors(g, cost_fn, tol=tol)]
