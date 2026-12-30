from __future__ import annotations

from dataclasses import dataclass

from ..ir import mapping as mp
from ..ir import switch, work
from ..ir.plan import Layout, Method
from ..ir.visa.checks import has_padded_pair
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
            count = machine.chips
            if (
                count < 2
                or src.levels[1:4] != dst.levels[1:4]
                or any(mp.to_factors(m, self.axes) is None for m in (src.element, dst.element))
            ):
                return out
            # Canonical unpartitioned storage uses a unit broadcast on each chip.
            replicas = (mp.Broadcast(size=1), mp.Broadcast(size=count))
            if src.chip in replicas and dst.chip.axes() and dst.chip.allocated(self.axes) == count:
                source = mp.to_factors(src.element, self.axes)
                target = mp.to_factors(dst.element, self.axes)
                owners = mp.to_factors(dst.chip, self.axes)
                if source is None or target is None or owners is None:
                    return out
                if mp.merge_factors(source) == mp.merge_factors((*owners, *target)):
                    return {Method.IDENTITY: ()}
                return out
            # Partial replicas would exchange within subgroups, which `Link` cannot price.
            for m in (src.chip, dst.chip):
                if not (m in replicas or isinstance(m, mp.At) or mp.shards(m, self.axes) == count):
                    return out
            gather = bool(src.chip.axes()) and dst.chip in replicas
            exchange = bool(src.chip.axes() and dst.chip.axes())
            volume = self.volume
            if src.chip.axes():
                if volume % count:
                    return out
                volume = volume // count * (1 if exchange else count - 1)
            if exchange:
                if volume % count or src.chip.axes() & dst.chip.axes():
                    return out
                volume = volume // count * (count - 1)
            if not volume or volume % 8:
                return out
            for channel in (work.Engine.TDMA, work.Engine.PDMA):
                if channel == work.Engine.PDMA and burst < min(volume, chip.hbm.write_sector):
                    continue
                kind = work.LinkKind.ALL_GATHER if gather else work.LinkKind.PCIE
                if exchange:
                    kind = work.LinkKind.ALL_TO_ALL
                out[Method(channel.value)] = (work.Link(self.name, volume, count, kind, channel),)
            return out
        if src.cluster != dst.cluster or src.lane != dst.lane:
            return out
        if (
            src.slice == dst.slice
            and not has_padded_pair(src.slice)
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
