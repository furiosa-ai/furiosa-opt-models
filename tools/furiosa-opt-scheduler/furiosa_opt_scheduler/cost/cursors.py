"""Engine and shared-unit completion cursors for five-engine timeline simulation."""

from __future__ import annotations

from dataclasses import dataclass

from ..ir import work
from ..ir.work import Engine
from ..machine import Interval

__all__ = ["SimCursors"]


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
        if isinstance(item, work.Link) and item.channel is Engine.TDMA:
            st = st.max(self.engine_end[Engine.MAIN])
        uses_sw = (
            isinstance(item, work.Switch)
            or (isinstance(item, work.Ve) and item.inter_slice)
            or (isinstance(item, work.Dpe) and item.fetch is not None)
        )
        if uses_sw:
            st = st.max(self.switch_end)
        if isinstance(item, work.Ve):
            st = st.max(self.ve_end)
        elif isinstance(item, work.Dpe):
            st = st.max(self.dpe_end)
            if item.occupies_ve:
                st = st.max(self.ve_end)
        return st

    def advance(self, item: work.Item, end: Interval) -> None:
        """Advances engine and shared-unit completion cursors after `item` ends at `end`."""
        self.engine_end[item.engine] = self.engine_end[item.engine].max(end)
        if isinstance(item, work.Link) and item.channel is Engine.TDMA:
            self.engine_end[Engine.MAIN] = self.engine_end[Engine.MAIN].max(end)
        uses_sw = (
            isinstance(item, work.Switch)
            or (isinstance(item, work.Ve) and item.inter_slice)
            or (isinstance(item, work.Dpe) and item.fetch is not None)
        )
        if uses_sw:
            self.switch_end = self.switch_end.max(end)
        if isinstance(item, work.Ve):
            self.ve_end = self.ve_end.max(end)
        elif isinstance(item, work.Dpe):
            self.dpe_end = self.dpe_end.max(end)
            if item.occupies_ve:
                self.ve_end = self.ve_end.max(end)
        self.total = self.total.max(end)
