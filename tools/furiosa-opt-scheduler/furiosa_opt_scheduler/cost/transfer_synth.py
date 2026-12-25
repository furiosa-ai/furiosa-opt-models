from __future__ import annotations

from dataclasses import dataclass

from ..ir import mapping as mp
from ..ir import switch, work
from ..ir.plan import Layout, Method
from ..machine import Machine
from .route import packet_elems, switch_route

__all__ = ["Boundary"]


@dataclass(frozen=True, slots=True)
class Boundary:
    name: str
    dtype: mp.Scalar
    axes: dict[str, int]
    volume: int

    def routes(
        self, src: Layout, dst: Layout, machine: Machine
    ) -> dict[Method, tuple[work.Item, ...]]:
        if src == dst:
            return {Method.IDENTITY: ()}
        burst = self.dtype.byte_size(mp.contiguous_run(src.element, dst.element))
        out: dict[Method, tuple[work.Item, ...]] = {}
        if burst < 8 or burst % 8 or self.volume % 8:
            return out
        chip = machine.chip
        if src.chip != dst.chip:
            if machine.chips < 2 or burst < min(self.volume, chip.hbm.write_sector):
                return out
            for channel in (work.Engine.TDMA, work.Engine.PDMA):
                out[Method(channel.value)] = (
                    work.Link(self.name, self.volume, machine.chips, work.LinkKind.PCIE, channel),
                )
            return out
        if src.cluster != dst.cluster or src.lane != dst.lane:
            return out
        if (
            src.slice == dst.slice
            and mp.to_factors(src.element, self.axes)
            and mp.to_factors(dst.element, self.axes)
        ):
            out[Method.TDMA] = (
                work.Sram(
                    self.name, self.volume, chip.cluster.pes * chip.clusters, False, burst=burst
                ),
            )
        cluster = chip.cluster
        route = switch_route(
            (src.slice, dst.slice),
            (src.element, dst.element),
            self.axes,
            (cluster.pes, cluster.pes * cluster.pe.slices),
            packet_elems(self.dtype, machine),
        )
        if route is None:
            return out
        config, ring = route
        size = src.element.allocated(self.axes)
        for unit, method in (
            (work.ComputeUnit.MAIN, Method.SWITCH_MAIN),
            (work.ComputeUnit.SUB, Method.SWITCH_SUB),
        ):
            out[method] = (
                work.Switch(
                    self.name,
                    self.volume,
                    ring,
                    config.kind,
                    config.slice0 if isinstance(config, switch.SliceSwitch) else None,
                    self.dtype.byte_size(size),
                    unit,
                    slice1=config.slice1 if isinstance(config, switch.SliceSwitch) else None,
                ),
            )
        return out
