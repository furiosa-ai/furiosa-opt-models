from __future__ import annotations

from collections import defaultdict
from typing import Annotated

from pydantic import Field, NonNegativeInt, PositiveInt

from ..cost.events import EventGraph
from ..cost.fabric import simulate_fluid
from ..cost.hazards import Hazard, validate
from ..cost.hbm import traffic
from ..ir.schema import StrictModel
from ..ir.work import Dpe, Engine, Hbm, Link
from ..machine import Machine
from ..result import Err, Ok, Result

__all__ = ["Runtime", "Point", "Report"]

Time = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Runtime(StrictModel):
    M: NonNegativeInt | None = None
    L: NonNegativeInt | None = None
    trip: tuple[str, ...] = ()
    runtime: tuple[str, ...] = ()
    param: tuple[str, ...] = ()
    scalar: tuple[str, ...] = ()


class Point(StrictModel):
    M: NonNegativeInt | None
    L: NonNegativeInt | None
    lower_us: Time
    upper_us: Time
    floor_us: Time
    resource_us: dict[str, Time]
    dm_bytes: NonNegativeInt
    utilization: dict[Engine, Time]
    commands: dict[str, Time]
    loops: dict[str, Time]
    hazards: tuple[Hazard, ...] = ()

    @classmethod
    def replay(cls, point: Runtime, graph: EventGraph, machine: Machine) -> Result[Point, str]:
        sim = simulate_fluid(graph, machine)
        if isinstance(sim, Err):
            return Err(sim.error.reason)
        spans, total = sim.value
        chip = machine.chip
        array = chip.cluster.pe.tu.dpe
        mac_cycles = hbm_bytes = peer_bytes = 0.0
        commands = defaultdict[str, float](float)
        loops = defaultdict[str, float](float)
        busy = dict.fromkeys(Engine, 0.0)
        end = dict.fromkeys(Engine, 0.0)
        for event, span in sorted(
            zip(graph.events, spans, strict=True), key=lambda pair: pair[1].start.midpoint
        ):
            item = event.item
            start, stop = span.start.midpoint.microseconds, span.end.midpoint.microseconds
            engine = item.engine
            busy[engine] += max(0.0, stop - max(start, end[engine]))
            end[engine] = max(end[engine], stop)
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
            "hbm": hbm_bytes * 1e6 / chip.hbm.peak,
            "link": peer_bytes * 1e6 / machine.interconnect.peak,
        }
        elapsed = total.midpoint.microseconds or 1.0

        def top(times: dict[str, float]) -> dict[str, float]:
            return {k: times[k] for k in sorted(times, key=times.__getitem__, reverse=True)[:10]}

        return Ok(
            cls(
                M=point.M,
                L=point.L,
                lower_us=total.lower.microseconds,
                upper_us=total.upper.microseconds,
                floor_us=max(resources.values()),
                resource_us=resources,
                dm_bytes=graph.memory.dm,
                utilization={k: t / elapsed for k, t in busy.items()},
                commands=top(commands),
                loops=top(loops),
                hazards=validate(graph),
            )
        )


class Report(StrictModel):
    chips: PositiveInt
    bindings: dict[str, bool]
    points: tuple[Point, ...] = Field(min_length=1)
