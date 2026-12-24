"""Search-space `Proof` monoid, `Envelope`, and lossless `Space[T, Proof]` combinators."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, fields
from itertools import product
from typing import NamedTuple, TypeVar

from ...cost.events import Shape
from ...ir.visa.control import Launch
from ...space import Space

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
    "uncovered_launch_witnesses",
]
T = TypeVar("T")


class AxisRange(NamedTuple):
    axis: str
    span: range


@dataclass(frozen=True, slots=True)
class Envelope:
    axes: tuple[AxisRange, ...]
    launches: tuple[tuple[tuple[tuple[str, int], ...], Launch], ...] = ()

    def __init__(
        self,
        axes: Sequence[AxisRange | tuple[str, range]] = (),
        launches: Sequence[tuple[tuple[tuple[str, int], ...], Launch]] = (),
    ) -> None:
        object.__setattr__(
            self, "axes", tuple(x if isinstance(x, AxisRange) else AxisRange(*x) for x in axes)
        )
        object.__setattr__(self, "launches", tuple(launches))

    def launch_for(self, axes: tuple[tuple[str, int], ...]) -> Launch | None:
        ax = dict(axes)
        return next((ln for k, ln in self.launches if all(ax.get(a) == v for a, v in k)), None)

    def corners(self) -> tuple[Shape, ...]:
        vs = [
            [(e.axis, e.span.start)]
            if len(e.span) <= 1
            else [(e.axis, e.span.start), (e.axis, e.span.stop - 1)]
            for e in self.axes
        ]
        return (
            tuple(Shape(c, self.launch_for(c)) for c in product(*vs))
            if vs
            else (Shape((), self.launch_for(())),)
        )

    def span_of(self, axis: str) -> range | None:
        lo = axis.lower()
        return next((e.span for e in self.axes if e.axis == axis or e.axis.lower() == lo), None)

    def max_extent(self, axis: str, fallback: int = 1) -> int:
        return max(1, sp.stop - 1) if (sp := self.span_of(axis)) and len(sp) > 0 else fallback

    def min_extent(self, axis: str, fallback: int = 1) -> int:
        sp = self.span_of(axis)
        return (sp.start if len(sp) > 0 else 0) if sp is not None else fallback


def uncovered_launch_witnesses(env: Envelope) -> tuple[tuple[tuple[str, int], ...], ...]:
    """Returns extreme witnesses for active `Launch` rules not covered by `env.corners()`."""
    if not env.launches or not env.axes:
        return ()
    rules: tuple[tuple[tuple[str, int], ...], ...] = (*(k for k, _ in env.launches), ())
    corner_set = {sh.axes for sh in env.corners()}
    span_by_ax = {e.axis: e.span for e in env.axes}
    out: list[tuple[tuple[str, int], ...]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()
    for r_idx, r_key in enumerate(rules):
        k_map: dict[str, int] = {}
        ok = True
        for ax, val in r_key:
            sp = span_by_ax.get(ax)
            if sp is None or val not in sp or (ax in k_map and k_map[ax] != val):
                ok = False
                break
            k_map[ax] = val
        if not ok:
            continue
        prev: list[tuple[tuple[str, int], ...]] = []
        shadowed = False
        for j in range(r_idx):
            pj_map: dict[str, int] = {}
            pj_ok = True
            for ax, val in rules[j]:
                sp = span_by_ax.get(ax)
                if (
                    sp is None
                    or val not in sp
                    or (ax in k_map and k_map[ax] != val)
                    or (ax in pj_map and pj_map[ax] != val)
                ):
                    pj_ok = False
                    break
                if ax not in k_map:
                    pj_map[ax] = val
            if not pj_ok:
                continue
            if not pj_map:
                shadowed = True
                break
            prev.append(tuple(pj_map.items()))
        if shadowed:
            continue
        free = tuple(e for e in env.axes if e.axis not in k_map)
        if not free:
            coords = tuple((e.axis, k_map[e.axis]) for e in env.axes)
            if coords not in corner_set and coords not in seen:
                seen.add(coords)
                out.append(coords)
            continue
        ax_bounds: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        for e in free:
            lo, hi = e.span.start, e.span.stop - 1
            ment = {v for pj in prev for a, v in pj if a == e.axis}
            min_free = next((x for x in range(lo, hi + 1) if x not in ment), None)
            max_free = next((x for x in range(hi, lo - 1, -1) if x not in ment), None)
            asc = tuple(sorted({*ment, *(() if min_free is None else (min_free,))}))
            desc = tuple(sorted({*ment, *(() if max_free is None else (max_free,))}, reverse=True))
            ax_bounds.append((e.axis, asc, desc))

        if len(free) <= 3:
            dirs: tuple[tuple[bool, ...], ...] = tuple(product((False, True), repeat=len(free)))
        else:
            base_min = (False,) * len(free)
            base_max = (True,) * len(free)
            flips = tuple(tuple(i == j for j in range(len(free))) for i in range(len(free)))
            dirs = (base_min, base_max, *flips)

        for d_vec in dirs:
            cands_by_ax = [
                (ax_n, desc if use_max else asc)
                for (ax_n, asc, desc), use_max in zip(ax_bounds, d_vec, strict=True)
            ]
            assigned = dict(k_map)

            def find_pt(
                idx: int,
                active: list[tuple[tuple[str, int], ...]],
                cands: list[tuple[str, tuple[int, ...]]] = cands_by_ax,
                out_map: dict[str, int] = assigned,
            ) -> bool:
                if idx == len(cands):
                    return not active
                ax_n, cvals = cands[idx]
                for v in cvals:
                    nxt: list[tuple[tuple[str, int], ...]] = []
                    blocked = False
                    for pj in active:
                        rem_p: list[tuple[str, int]] = []
                        falsified = False
                        for a, pv in pj:
                            if a == ax_n:
                                if pv != v:
                                    falsified = True
                                    break
                            else:
                                rem_p.append((a, pv))
                        if falsified:
                            continue
                        if not rem_p:
                            blocked = True
                            break
                        nxt.append(tuple(rem_p))
                    if blocked:
                        continue
                    out_map[ax_n] = v
                    if find_pt(idx + 1, nxt):
                        return True
                return False

            if find_pt(0, prev):
                coords = tuple((e.axis, assigned[e.axis]) for e in env.axes)
                if coords not in corner_set and coords not in seen:
                    seen.add(coords)
                    out.append(coords)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Funnel:
    raw: int = 0
    canonical: int = 0
    valid: int = 0
    nogood: int = 0
    bound: int = 0
    solved: int = 0
    unsupported: int = 0
    dominated: int = 0
    active: int = 0
    deferred: int = 0
    reopened: int = 0

    def combine(self, o: Funnel) -> Funnel:
        return Funnel(*(getattr(self, f.name) + getattr(o, f.name) for f in fields(self)))


@dataclass(frozen=True, slots=True)
class Nogood:
    keys: frozenset[str]

    def matches(self, live: frozenset[str]) -> bool:
        return bool(self.keys) and self.keys <= live


@dataclass(frozen=True, slots=True)
class Proof:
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
    return Space.pure(item, Proof(funnel=Funnel(raw=1)))


def of_space(items: Iterable[T]) -> Space[T, Proof]:
    return Space.of(tup := tuple(items), Proof(funnel=Funnel(raw=len(tup))))


def filter_space(
    sp: Space[T, Proof], p: Callable[[T], bool], r: Callable[[T], str]
) -> Space[T, Proof]:
    return sp.filter(p, lambda item: Proof(reasons=(r(item),)))


def dedup_space(sp: Space[T, Proof], key: Callable[[T], Hashable]) -> Space[T, Proof]:
    return sp.dedup(key, lambda _item: Proof(funnel=Funnel(canonical=1)))


def reduce_space(sp: Space[T, Proof], dom: Callable[[T, T], bool]) -> Space[T, Proof]:
    return sp.reduce(dom, lambda _w, _l: Proof(funnel=Funnel(bound=1, dominated=1)))
