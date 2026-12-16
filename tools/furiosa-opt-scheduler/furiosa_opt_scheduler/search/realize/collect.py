"""`RealizedRun` schedule-tree collector and `Violation` diagnostic monoid."""

from __future__ import annotations

from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass

from ...ir import schedule as sc
from ...ir.mapping import At, Mapping, Shift, Stride, Symbol
from ..program import spacetime as st

__all__ = ["GuardFrame", "LoopFrame", "RealizedRun", "Violation", "Violations"]

GuardFrame = tuple[sc.BranchGuard, int, bool]


@dataclass(frozen=True, slots=True)
class LoopFrame:
    """Enclosing `Each` loop frame metadata for realization equivalence checking."""

    axis: str
    count: str
    tile: int | None
    trip_offset: int
    drain: int
    var: str = ""
    tree_path: tuple[int, ...] = ()
    tile_axis: str = ""


@dataclass(frozen=True, slots=True)
class Violation:
    """Single counterexample identifying why a certificate failed verification."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class Violations:
    """`Monoid` accumulating independent proof-check violations."""

    items: tuple[Violation, ...] = ()

    @property
    def messages(self) -> tuple[str, ...]:
        return tuple(f"{violation.site}: {violation.reason}" for violation in self.items)

    def combine(self, other: Violations) -> Violations:
        return Violations(self.items + other.items)

    @staticmethod
    def one(reason: str, site: str) -> Violations:
        return Violations((Violation(reason, site),))


@dataclass(frozen=True, slots=True)
class RealizedRun:
    """One `Run` paired with its canonical `ScheduleMapping`, loop domain, and guard context."""

    run: sc.Run
    mapping: st.ScheduleMapping
    loops: tuple[LoopFrame, ...]
    guards: tuple[GuardFrame, ...]

    @classmethod
    def collect(
        cls,
        schedule: sc.ScheduleIr,
        drains: AbcMapping[tuple[int, ...], int] | None = None,
    ) -> tuple[tuple[RealizedRun, ...], set[tuple[str, int]], bool, tuple[sc.Each, ...]]:
        """Collects realized runs, emitted tiles, loop flag, and `Each` nodes in one traversal."""
        layouts = {t.name: t for t in schedule.tensors}
        out, tiles, eaches = list[RealizedRun](), set[tuple[str, int]](), list[sc.Each]()

        def walk(
            steps: tuple[sc.Step, ...],
            path: tuple[Mapping | sc.Each, ...],
            loops: tuple[LoopFrame, ...],
            guards: tuple[GuardFrame, ...],
            tree_state: tuple[tuple[int, ...], frozenset[int]] = ((), frozenset()),
        ) -> None:
            tree_path, collapsed_subs = tree_state
            collapsed, fallbacks = st.canonical_slot_pairs(steps, schedule.counts)
            for idx, step in enumerate(steps):
                if idx in fallbacks:
                    continue
                at = At(index=idx)
                match step:
                    case sc.Run():
                        shifts = {p.var: p.shift for p in step.position if isinstance(p, sc.Index)}
                        coords: list[Mapping] = []
                        for item in path:
                            if isinstance(item, sc.Each):
                                b: Mapping = Symbol(symbol=item.axis)
                                b = (
                                    Stride(inner=b, stride=item.tile)
                                    if item.tile is not None
                                    else b
                                )
                                sh = shifts.get(item.var, 0)
                                coords.append(Shift(axis=b, offset=sh) if sh != 0 else b)
                            else:
                                coords.append(item)
                        coords.append(at)
                        mp = st.ScheduleMapping(st.pack_sequence(coords), layouts.get(step.output))
                        out.append(cls(step, mp, loops, guards))
                    case sc.Each():
                        eaches.append(step)
                        if step.tile is not None:
                            tiles.add((step.axis, step.tile))
                        cur_tree = (*tree_path, idx)
                        dr = drains.get(cur_tree, 0) if drains is not None else 0
                        frame = LoopFrame(
                            step.axis, step.count, step.tile, step.trip_offset, dr, step.var,
                            cur_tree, sc.resolve_tile_axis(step, layouts) if step.tile else "",
                        )  # fmt: skip
                        nxt = (*loops, frame)
                        subs = collapsed.get(idx, frozenset())
                        walk(step.body, (*path, at, step), nxt, guards, (cur_tree, subs))
                    case sc.Branch():
                        gd = step.effective_guard
                        if idx in collapsed_subs and isinstance(gd, sc.IndexEq):
                            sp = (*path[:-1], At(index=gd.slot))
                            walk(
                                step.then_body, sp, loops, (*guards, (gd, 0, True)),
                                ((*tree_path, idx, 0), frozenset()),
                            )  # fmt: skip
                        else:
                            tp, ep = (*path, at, At(index=0)), (*path, at, At(index=1))
                            walk(
                                step.then_body, tp, loops, (*guards, (gd, 0, False)),
                                ((*tree_path, idx, 0), frozenset()),
                            )  # fmt: skip
                            walk(
                                step.else_body, ep, loops, (*guards, (gd, 1, False)),
                                ((*tree_path, idx, 1), frozenset()),
                            )  # fmt: skip

        walk(schedule.body, (), (), ())
        for item in out:
            for coord in st.flatten_sequence(item.mapping.sequence):
                if (dec := st.decode_loop(coord)) is not None and dec[1] is not None:
                    tiles.add((dec[0], dec[1]))
        return tuple(out), tiles, bool(eaches), tuple(eaches)
