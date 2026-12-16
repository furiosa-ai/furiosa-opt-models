"""O(1) steady-state loop folding for `cost/timeline.py` discrete-event simulation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..ir import work
from ..ir.work import Engine
from ..machine import Duration, Interval

__all__ = ["FoldRuntime", "LoopFold", "SimCursors"]


@dataclass(frozen=True, slots=True)
class LoopFold:
    """Projects `extra_trips` skipped steady-state iterations from `iter1` and `iter2`."""

    iter1: tuple[int, ...]
    iter2: tuple[int, ...]
    extra_trips: int


@dataclass(slots=True)
class SimCursors:
    """Engine and shared-unit completion cursors updated during one simulation pass."""

    engine_end: dict[Engine, Interval]
    switch_end: Interval = Interval.ZERO
    ve_end: Interval = Interval.ZERO
    dpe_end: Interval = Interval.ZERO
    total: Interval = Interval.ZERO

    def ready(self, item: work.Item, dep: Interval) -> Interval:
        """Returns earliest start time of `item` respecting engine and shared-unit queues."""
        st = dep.max(self.engine_end[item.engine])
        if isinstance(item, work.Switch) or (isinstance(item, work.Ve) and item.inter_slice):
            st = st.max(self.switch_end)
        if isinstance(item, work.Ve):
            st = st.max(self.ve_end)
        elif isinstance(item, work.Dpe):
            st = st.max(self.dpe_end)
        return st

    def advance(self, item: work.Item, end: Interval) -> None:
        """Advances engine and shared-unit completion cursors after `item` ends at `end`."""
        self.engine_end[item.engine] = self.engine_end[item.engine].max(end)
        if isinstance(item, work.Switch) or (isinstance(item, work.Ve) and item.inter_slice):
            self.switch_end = self.switch_end.max(end)
        if isinstance(item, work.Ve):
            self.ve_end = self.ve_end.max(end)
        elif isinstance(item, work.Dpe):
            self.dpe_end = self.dpe_end.max(end)
        self.total = self.total.max(end)


@dataclass(slots=True)
class FoldSlot:
    """Per-pass steady-state accumulator for one `LoopFold`."""

    iter1_set: frozenset[int]
    iter2_set: frozenset[int]
    extra: int
    remaining: int
    eng1: dict[Engine, Interval] = field(default_factory=dict)
    eng2: dict[Engine, Interval] = field(default_factory=dict)
    sw1: Interval = Interval.ZERO
    sw2: Interval = Interval.ZERO
    ve1: Interval = Interval.ZERO
    ve2: Interval = Interval.ZERO
    dpe1: Interval = Interval.ZERO
    dpe2: Interval = Interval.ZERO
    max1: Interval = Interval.ZERO
    max2: Interval = Interval.ZERO
    held: list[tuple[int, Engine]] = field(default_factory=list)


def interval_delta(after: Interval, before: Interval) -> Interval:
    """Non-negative component-wise `after - before` interval difference."""
    lo = max(0.0, after.lower.microseconds - before.lower.microseconds)
    hi = max(0.0, after.upper.microseconds - before.upper.microseconds)
    return Interval(Duration(lo), Duration(max(lo, hi)))


def clamp_delta(delta: Interval, cap: Interval) -> Interval:
    """Clamps a per-engine iteration delta component-wise to `<= cap`."""
    lo = min(delta.lower.microseconds, cap.lower.microseconds)
    hi = min(delta.upper.microseconds, cap.upper.microseconds)
    return Interval(Duration(lo), Duration(max(lo, hi)))


@dataclass(slots=True)
class FoldRuntime:
    """Applies inner-to-outer `LoopFold` projections in O(1) without unrolling high trips."""

    slots: tuple[FoldSlot, ...]
    by_iter1: dict[int, tuple[int, ...]]
    by_iter2: dict[int, tuple[int, ...]]

    @classmethod
    def of(cls, folds: Sequence[LoopFold]) -> FoldRuntime:
        slots = tuple(
            FoldSlot(frozenset(f.iter1), frozenset(f.iter2), f.extra_trips, len(f.iter2))
            for f in folds
        )
        m1, m2 = dict[int, list[int]](), dict[int, list[int]]()
        for idx, slot in enumerate(slots):
            for ev in slot.iter1_set:
                m1.setdefault(ev, []).append(idx)
            for ev in slot.iter2_set:
                m2.setdefault(ev, []).append(idx)
        return cls(
            slots, {k: tuple(v) for k, v in m1.items()}, {k: tuple(v) for k, v in m2.items()}
        )

    def hold_successor(self, src: int, dst: int, engine: Engine) -> bool:
        """Defers `dst` on the innermost unfinished `iter2` fold excluding `dst`."""
        for f_idx in self.by_iter2.get(src, ()):
            slot = self.slots[f_idx]
            if slot.remaining > 0 and dst not in slot.iter2_set:
                slot.held.append((dst, engine))
                return True
        return False

    def complete(
        self, index: int, item: work.Item, end: Interval, cursors: SimCursors
    ) -> list[tuple[int, Interval]]:
        """Records completion of `index`, fires closed folds, and returns released deps."""
        engine = item.engine
        is_sw = isinstance(item, work.Switch) or (isinstance(item, work.Ve) and item.inter_slice)
        is_ve, is_dpe = isinstance(item, work.Ve), isinstance(item, work.Dpe)

        def record(
            slot: FoldSlot, is_two: bool, eng_map: dict[Engine, Interval], mx: Interval
        ) -> None:
            target = slot.eng2 if is_two else slot.eng1
            for eng, val in eng_map.items():
                cur = target.get(eng)
                target[eng] = val if cur is None else cur.max(val)
            if is_two:
                slot.max2 = slot.max2.max(mx)
            else:
                slot.max1 = slot.max1.max(mx)

        def bump(slot: FoldSlot, is_two: bool, vals: tuple[Interval, Interval, Interval]) -> None:
            if is_two:
                slot.sw2, slot.ve2, slot.dpe2 = (
                    slot.sw2.max(vals[0]),
                    slot.ve2.max(vals[1]),
                    slot.dpe2.max(vals[2]),
                )
            else:
                slot.sw1, slot.ve1, slot.dpe1 = (
                    slot.sw1.max(vals[0]),
                    slot.ve1.max(vals[1]),
                    slot.dpe1.max(vals[2]),
                )

        u_vals = (
            end if is_sw else Interval.ZERO,
            end if is_ve else Interval.ZERO,
            end if is_dpe else Interval.ZERO,
        )
        for f_idx in self.by_iter1.get(index, ()):
            slot = self.slots[f_idx]
            record(slot, False, {engine: end}, end)
            bump(slot, False, u_vals)

        released: list[tuple[int, Interval]] = []
        iter2_folds = self.by_iter2.get(index, ())
        for pos, f_idx in enumerate(iter2_folds):
            slot = self.slots[f_idx]
            record(slot, True, {engine: end}, end)
            bump(slot, True, u_vals)
            slot.remaining -= 1
            if slot.remaining != 0:
                continue
            d_max = interval_delta(slot.max2, slot.max1)
            shifted_eng: dict[Engine, Interval] = {}
            for eng, e2 in slot.eng2.items():
                d_e = clamp_delta(interval_delta(e2, slot.eng1.get(eng, slot.max1)), d_max)
                adv = e2 + (d_e if d_e.upper.microseconds > 0.0 else d_max) * slot.extra
                shifted_eng[eng] = adv
                cursors.engine_end[eng] = cursors.engine_end[eng].max(adv)
            s_sw = (
                slot.sw2 + clamp_delta(interval_delta(slot.sw2, slot.sw1), d_max) * slot.extra
                if slot.sw2.upper.microseconds > 0.0
                else Interval.ZERO
            )
            s_ve = (
                slot.ve2 + clamp_delta(interval_delta(slot.ve2, slot.ve1), d_max) * slot.extra
                if slot.ve2.upper.microseconds > 0.0
                else Interval.ZERO
            )
            s_dpe = (
                slot.dpe2 + clamp_delta(interval_delta(slot.dpe2, slot.dpe1), d_max) * slot.extra
                if slot.dpe2.upper.microseconds > 0.0
                else Interval.ZERO
            )
            cursors.switch_end = cursors.switch_end.max(s_sw)
            cursors.ve_end = cursors.ve_end.max(s_ve)
            cursors.dpe_end = cursors.dpe_end.max(s_dpe)
            adv_max = slot.max2 + d_max * slot.extra
            cursors.total = cursors.total.max(adv_max)
            for out_idx in self.by_iter1.get(index, ()):
                o_slot = self.slots[out_idx]
                record(o_slot, False, shifted_eng, adv_max)
                bump(o_slot, False, (s_sw, s_ve, s_dpe))
            for out_idx in iter2_folds[pos + 1 :]:
                o_slot = self.slots[out_idx]
                record(o_slot, True, shifted_eng, adv_max)
                bump(o_slot, True, (s_sw, s_ve, s_dpe))
            for dst, dst_eng in slot.held:
                released.append((dst, shifted_eng.get(dst_eng, adv_max)))
            slot.held.clear()
        return released
