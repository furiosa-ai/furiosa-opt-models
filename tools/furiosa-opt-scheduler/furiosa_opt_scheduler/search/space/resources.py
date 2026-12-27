from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from ...cost.duration import duration
from ...cost.fabric_profile import BIT_SWITCH, BIT_VE, ENG_BIT, ItemProfile
from ...ir import work
from ...ir.plan import Decided, Op
from ...machine import Machine, MemoryContention
from .legality import Placement

__all__ = ["Resources", "Candidate", "Demand"]


class Resources(NamedTuple):
    main: float
    sub: float
    tdma: float
    pdma: float
    pcie: float
    cp: float
    hbm: float
    dm_port: float
    switch: float
    ve: float
    dm_peak: int

    @classmethod
    def measure(cls, items: tuple[work.Item, ...], machine: Machine, peak: int) -> Resources:
        busy = dict.fromkeys(work.Engine, 0.0)
        cp = hbm = dm = switch = ve = 0.0
        for item in items:
            profile = ItemProfile.of(item, machine)
            solo = duration(item, MemoryContention.UNCONTENDED, machine).lower.microseconds
            for engine, bit in ENG_BIT.items():
                if profile.locks & bit:
                    busy[engine] += solo
            cp += min(solo, profile.hold.lower.microseconds)
            hbm += profile.hbm_bytes
            dm += (
                profile.dm_bytes
                + profile.dpe_slices
                * machine.chip.cluster.pe.sram.slice_bw_bytes_per_cycle
                * machine.chip.tcp_clock
                * 1e-6
                * max(0, solo - profile.launch.lower.microseconds)
            )
            if profile.locks & BIT_SWITCH:
                switch += solo
            if isinstance(item, work.Dpe):
                switch += item.fetch_packets * 1e6 / machine.chip.tcp_clock
            if profile.locks & BIT_VE:
                ve += solo
        return cls(
            busy[work.Engine.MAIN],
            busy[work.Engine.SUB],
            busy[work.Engine.TDMA],
            busy[work.Engine.PDMA],
            busy[work.Engine.PCIE],
            cp,
            hbm,
            dm,
            switch,
            ve,
            peak,
        )

    def dominates(self, other: Resources) -> bool:
        return all(a <= b for a, b in zip(self, other, strict=True)) and self != other

    def repeat(self, count: int) -> Resources:
        return Resources._make([*(v * count for v in self[:-1]), self.dm_peak])


@dataclass(frozen=True, slots=True)
class Service:
    locks: int
    ps: int
    lower: int
    upper: int

    @classmethod
    def of(cls, item: work.Item, machine: Machine) -> Service:
        locks = ItemProfile.of(item, machine).locks
        if isinstance(item, work.Link):
            locks |= ENG_BIT[item.channel]
        time = duration(item, MemoryContention.UNCONTENDED, machine)
        return cls(
            locks,
            max(1, round(time.midpoint.microseconds * 1e6)),
            int(time.lower.microseconds * 1e6),
            int(time.upper.microseconds * 1e6),
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    op: Op[Decided]
    inputs: tuple[Placement, ...]
    outputs: tuple[Placement, ...]
    items: tuple[work.Item, ...]
    resources: Resources
    commands: tuple[Service, ...]

    def service(self, machine: Machine) -> tuple[float, ...]:
        busy = dict.fromkeys(work.Engine, 0.0)
        array = vector = 0.0
        for item in self.items:
            us = duration(item, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
            busy[item.engine] += us
            if isinstance(item, work.Dpe):
                array += us
            if isinstance(item, work.Ve) or isinstance(item, work.Dpe) and item.occupies_ve:
                vector += us
        return (*busy.values(), array, vector)


@dataclass(frozen=True, slots=True)
class Demand:
    services: dict[tuple[work.Item, ...], tuple[float, ...]]
    trips: int
    outer: int
    boundary: Literal["Drain", "Pipeline"] | None = None

    def bound(self, groups: Sequence[tuple[Candidate, ...]]) -> int:
        totals = [0.0] * (len(work.Engine) + 2)
        for group in groups:
            repeat = self.trips if group[0].op.phase == "body" else 1
            values = [self.services[r.items] for r in group]
            for i, costs in enumerate(zip(*values, strict=True)):
                totals[i] += repeat * min(costs)

        def distance(reverse: bool) -> float:
            if any(r.op.carry for group in groups for r in group):
                return 0.0
            ready: dict[str, int] = {}
            first: int | None = None
            for group in reversed(groups) if reverse else groups:
                op = group[0].op
                src, dst = (op.outputs, op.inputs) if reverse else (op.inputs, op.outputs)
                start = max((ready.get(n, 0) for n in src), default=0)
                end: int | None = None
                for row in group:
                    now = start
                    for cmd in reversed(row.commands) if reverse else row.commands:
                        if cmd.locks & BIT_VE:
                            first = now if first is None else min(first, now)
                        now += cmd.lower
                    end = now if end is None else min(now, end)
                assert end is not None
                for n in dst:
                    ready[n] = max(ready.get(n, 0), end)
            return (first or 0) / 1e6

        return int(
            max(
                max(totals) * self.outer, totals[-1] * self.outer + distance(False) + distance(True)
            )
            * 1e6
        )
