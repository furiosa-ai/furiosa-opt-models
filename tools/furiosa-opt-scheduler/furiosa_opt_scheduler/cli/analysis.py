from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import Field, NonNegativeInt, PositiveInt

from ..cost.events import Event, EventGraph
from ..cost.fabric import simulate_fluid
from ..cost.hazards import Hazard, validate
from ..cost.hbm import traffic
from ..ir.schema import StrictModel
from ..ir.work import Dpe, Engine, Hbm, Link
from ..machine import Machine
from ..result import Err, Ok, Result

__all__ = ["Runtime", "Point", "Report", "Attribution", "Delta", "Comparison"]

Time = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Runtime(StrictModel):
    M: NonNegativeInt | None = None
    L: NonNegativeInt | None = None
    trip: tuple[str, ...] = ()
    runtime: tuple[str, ...] = ()
    param: tuple[str, ...] = ()
    scalar: tuple[str, ...] = ()


@dataclass(slots=True)
class Attribution:
    scopes: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    loops: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    engines: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))

    def charge(self, event: Event, duration: float) -> None:
        self.scopes["/".join(event.scopes) or event.item.origin] += duration
        self.loops["/".join(axis for axis, _ in event.coord) or "<root>"] += duration
        self.engines[event.item.engine.value] += duration


class Point(StrictModel):
    M: NonNegativeInt | None
    L: NonNegativeInt | None
    lower_us: Time
    upper_us: Time
    device_us: Time | None = None
    system_step_us: Time | None = None
    floor_us: Time
    resource_us: dict[str, Time]
    dm_bytes: NonNegativeInt
    utilization: dict[Engine, Time]
    commands: dict[str, Time]
    loops: dict[str, Time]
    hazards: tuple[Hazard, ...] = ()

    @classmethod
    def replay(
        cls,
        point: Runtime,
        graph: EventGraph,
        machine: Machine,
        attribution: Attribution | None = None,
        host_us: float = 0.0,
    ) -> Result[Point, str]:
        utilization = dict.fromkeys(Engine, 0.0)

        def occupy(starts: list[float], ends: list[float], elapsed: float) -> None:
            if not elapsed:
                return
            last = dict.fromkeys(Engine, 0.0)
            for i in sorted(range(len(starts)), key=starts.__getitem__):
                engine = graph.events[i].item.engine
                busy = max(0.0, ends[i] - max(starts[i], last[engine]))
                utilization[engine] += busy / (2 * elapsed)
                last[engine] = max(last[engine], ends[i])

        sim = simulate_fluid(graph, machine, observe=occupy)
        if isinstance(sim, Err):
            return Err(sim.error.reason)
        spans, total = sim.value
        chip = machine.chip
        array = chip.cluster.pe.tu.dpe
        mac_cycles = hbm_bytes = peer_bytes = 0.0
        commands = defaultdict[str, float](float)
        loops = defaultdict[str, float](float)
        for event, span in zip(graph.events, spans, strict=True):
            item = event.item
            start, stop = span.start.midpoint.microseconds, span.end.midpoint.microseconds
            engine = item.engine
            if attribution is not None:
                attribution.charge(event, stop - start)
            commands[f"{engine}:{event.op_id}:{item.origin}"] += stop - start
            if event.coord:
                loops[f"{engine}:" + "/".join(axis for axis, _ in event.coord)] += stop - start
            if isinstance(item, Dpe):
                cols = array.fp8_cols if item.dtype.bits <= 8 else array.bf16_cols
                mac_cycles += item.macs / (array.mac_rows * cols)
            if isinstance(item, Hbm):
                hbm_bytes += traffic(item, machine)
            if isinstance(item, Link):
                peer_bytes += item.bytes_count
        resources = {
            "array": mac_cycles * 1e6 / (chip.slices * chip.tcp_clock),
            "hbm": hbm_bytes * 1e6 / (chip.hbm.peak - machine.background),
            "link": peer_bytes * 1e6 / (machine.interconnect.peak - machine.background),
        }

        def top(times: dict[str, float]) -> dict[str, float]:
            return {k: times[k] for k in sorted(times, key=times.__getitem__, reverse=True)[:10]}

        return Ok(
            cls(
                M=point.M,
                L=point.L,
                lower_us=total.lower.microseconds,
                upper_us=total.upper.microseconds,
                device_us=total.midpoint.microseconds,
                system_step_us=total.midpoint.microseconds + host_us,
                floor_us=max(resources.values()),
                resource_us=resources,
                dm_bytes=graph.memory.dm,
                utilization=utilization,
                commands=top(commands),
                loops=top(loops),
                hazards=validate(graph),
            )
        )


class Report(StrictModel):
    chips: PositiveInt
    bindings: dict[str, bool]
    points: tuple[Point, ...] = Field(min_length=1)


class Delta(StrictModel):
    M: int | None
    L: int | None
    before_us: Time
    after_us: Time
    delta_us: float
    sign: str
    scopes: dict[str, float]
    loops: dict[str, float]
    engines: dict[str, float]
    top_scopes: tuple[str, ...]
    before_hazards: tuple[Hazard, ...]
    after_hazards: tuple[Hazard, ...]

    @classmethod
    def between(cls, before: Attribution, after: Attribution, a: Point, b: Point) -> Delta:
        def changes(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
            return {
                k: right.get(k, 0.0) - left.get(k, 0.0)
                for k in sorted(left.keys() | right.keys())
                if right.get(k, 0.0) != left.get(k, 0.0)
            }

        start = (a.lower_us + a.upper_us) / 2
        stop = (b.lower_us + b.upper_us) / 2
        delta = stop - start
        scopes = changes(before.scopes, after.scopes)
        return cls(
            M=a.M,
            L=a.L,
            before_us=start,
            after_us=stop,
            delta_us=delta,
            sign="+" if delta > 0 else "-" if delta < 0 else "0",
            scopes=scopes,
            loops=changes(before.loops, after.loops),
            engines=changes(before.engines, after.engines),
            top_scopes=tuple(sorted(scopes, key=lambda k: -abs(scopes[k]))[:10]),
            before_hazards=a.hazards,
            after_hazards=b.hazards,
        )


class Comparison(StrictModel):
    points: tuple[Delta, ...]
