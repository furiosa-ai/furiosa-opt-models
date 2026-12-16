"""Physical hardware-block duration formulas over bounded rates and overheads."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..ir import work
from ..ir.mapping import DpePrecision
from ..machine import Compiler, Interval, Machine, MemoryContention, Rate

__all__ = ["Pricing", "duration"]


@dataclass(frozen=True, slots=True)
class Pricing:
    """Stateless physical duration model bound to one `Machine` and `MemoryContention` state."""

    machine: Machine
    contention: MemoryContention
    compiler: Compiler | None = None

    @staticmethod
    def pad(size: int, quantum: int) -> float:
        return (((size + quantum - 1) // quantum) * quantum) / size

    @staticmethod
    def saturate(active: float, capacity: float, half: float) -> float:
        return ((capacity + half) / capacity) * active / (active + half)

    def occupancy(self, item: work.Hbm) -> float:
        chip, pe = self.machine.chip, self.machine.chip.cluster.pe
        clusters = min(chip.clusters, max(1, item.active_clusters or chip.clusters))
        all_pes = chip.clusters * chip.cluster.pes
        pes_per_cluster = min(chip.cluster.pes, max(1.0, (item.active_pes or all_pes) / clusters))
        slices_per_pe = min(
            pe.slices,
            max(1.0, (item.active_slices or chip.slices) / (clusters * pes_per_cluster)),
        )
        return (
            (clusters / chip.clusters)
            * self.saturate(pes_per_cluster, chip.cluster.pes, chip.cluster.pes)
            * self.saturate(slices_per_pe, pe.slices, pe.slices / 4)
        )

    def stretch(self) -> float:
        if self.contention != MemoryContention.CONTENDED:
            return 1.0
        chip = self.machine.chip
        dm_bw = chip.slices * chip.cluster.pe.sram.slice_bw_bytes_per_cycle * chip.tcp_clock
        return 1.0 / max(0.5, 1.0 - chip.hbm.sequential.nominal / dm_bw)

    def fabric(self) -> float:
        if self.contention != MemoryContention.CONTENDED:
            return 1.0
        chip = self.machine.chip
        return 1.0 + chip.hbm.read_write.nominal / (2.0 * chip.cluster.switch.rate.nominal)

    def dpe(self, item: work.Dpe) -> Interval:
        chip, dpe = self.machine.chip, self.machine.chip.cluster.pe.tu.dpe
        is_fp8 = item.dtype.dpe_precision == DpePrecision.FP8
        rate = (dpe.fp8 if is_fp8 else dpe.bf16).capped(dpe.peak_fp8 if is_fp8 else dpe.peak_bf16)
        if item.active_slices is not None and 0 < item.active_slices < chip.slices:
            rate = rate * (item.active_slices / chip.slices)
        padding = self.pad(item.rows, dpe.mac_rows) if item.rows and item.rows > 0 else 1.0
        return ((item.macs * padding) / rate + dpe.launch.interval) * self.stretch()

    def ve(self, item: work.Ve) -> Interval:
        chip, clk = self.machine.chip, self.machine.chip.tcp_clock
        ve, tol = chip.cluster.pe.tu.ve, chip.clock_tolerance
        passes = max(1, (item.vrf_slots + ve.vrf_slots - 1) // ve.vrf_slots)
        inter = ve.inter_slice_overhead.interval if item.inter_slice else Interval.ZERO
        if item.slice_ops is None and item.sfu_ops == 0 and item.reduce_stages == 0:
            peak = chip.slices * ve.ways_for(item.dtype.bits) * clk
            return item.ops / Rate(peak, tol, peak) + ve.reduction_latency * passes + inter
        sl_ops = item.slice_ops if item.slice_ops is not None else max(1, item.ops // chip.slices)
        sr, sf, rr = (
            ve.ways_for(item.dtype.bits) * clk, ve.sfu_ops_per_cycle * clk,
            ve.reduce_ops_per_cycle * clk,
        )  # fmt: skip
        total = (sl_ops * item.linear_stages) / Rate(sr, tol, sr) + ve.reduction_latency * passes
        if item.sfu_ops > 0:
            sfu_iv = (sl_ops * item.sfu_ops) / Rate(sf, 0.05, sf)
            total = total + sfu_iv + ve.sfu_overhead * item.sfu_ops
        if item.reduce_stages > 0:
            red_iv = (sl_ops * item.reduce_stages) / Rate(rr, 0.05, rr)
            total = total + red_iv + ve.local_reduce_overhead * item.reduce_stages
        return total + inter

    def te(self, item: work.Te) -> Interval:
        chip, tu = self.machine.chip, self.machine.chip.cluster.pe.tu
        max_rows = tu.te.max_rows(item.dtype.bits)
        passes = max(1, (item.in_rows + max_rows - 1) // max_rows)
        lat, tol = tu.ve.reduction_latency * (passes - 1), chip.clock_tolerance
        if item.slice_bytes is not None:
            sr = tu.te.bytes_per_cycle * chip.tcp_clock
            return item.slice_bytes / Rate(sr, tol, sr) + tu.te.commit_overhead.interval + lat
        peak = chip.slices * tu.te.bytes_per_cycle * chip.tcp_clock
        return item.bytes_count / Rate(peak, tol, peak) + lat

    def hbm(self, item: work.Hbm) -> Interval:
        chip = self.machine.chip
        pe, hbm, dma = chip.cluster.pe, chip.hbm, chip.dma
        burst = max(1, item.burst)
        read_quantum = max(1, hbm.read_sector // 2)
        sector = hbm.write_sector if item.direction.is_write else read_quantum
        amplification = self.pad(burst, sector)
        unaligned_stride = item.stride is not None and item.stride % pe.sram.page != 0
        unaligned_burst = burst % hbm.write_sector != 0
        raw_rate = (
            hbm.read_write
            if self.contention == MemoryContention.CONTENDED
            else hbm.gather
            if (item.direction is work.HbmDirection.GATHER or unaligned_burst or unaligned_stride)
            else hbm.sequential
        )
        cap_lim = hbm.peak if raw_rate is hbm.sequential else min(hbm.peak, hbm.sequential.nominal)
        channel_rate = Rate(min(raw_rate.nominal, cap_lim), raw_rate.tolerance, hbm.peak)
        occ = self.occupancy(item)
        if (
            not item.direction.is_write
            and unaligned_burst
            and read_quantum < burst < 2 * hbm.read_sector
        ):
            cap = min(channel_rate.nominal, hbm.sub256_read_rate.nominal)
            channel_rate = Rate(cap, channel_rate.tolerance, hbm.peak)
        transfer = (item.bytes_count * amplification) / (channel_rate * occ)
        if item.direction.is_write and burst < hbm.write_sector:
            rmw = amplification**0.5 if item.replicas > 1 else 1.0
            transfer = transfer.max((item.bytes_count * rmw) / (hbm.sub256_write_rate * occ))
        if item.replicas > 1:
            write_bytes = item.bytes_count * item.replicas * self.pad(burst, hbm.write_sector)
            transfer = transfer.max(write_bytes / (hbm.sequential * occ))
        issue = dma.launch * (1.0 + math.log2(item.replicas) / chip.clusters)
        base = transfer + issue
        if item.direction is work.HbmDirection.GATHER and item.requests and item.requests > 0:
            clusters = min(chip.clusters, max(1, item.active_clusters or chip.clusters))
            reqs_per_cl = item.requests / clusters
            gather_floor = dma.gather_base.interval + dma.gather_per_req * reqs_per_cl
            base = base.max(gather_floor)
        bursts, wave = (item.bytes_count + burst - 1) // burst, chip.slices * dma.fifo_depth
        beat = max(1, hbm.bus_width // 8)
        if item.direction.is_write and unaligned_burst:
            pen = hbm.partial_burst_penalty * ((bursts / wave) * (amplification**0.5))
            if burst < beat:
                return transfer.max(pen) + issue
            return base if burst < hbm.write_sector else (base + pen)
        penalty = (
            dma.launch * min(max(0, bursts - 1), read_quantum / burst - 1.0)
            if burst < read_quantum
            else Interval.ZERO
        )
        return base + penalty

    def sram(self, item: work.Sram) -> Interval:
        chip = self.machine.chip
        pe, switch, hbm = chip.cluster.pe, chip.cluster.switch, chip.hbm
        single_fanout = (
            item.active_slices == 1
            and item.slice_bytes is not None
            and item.bytes_count > item.slice_bytes
        )
        if item.slice_bytes is not None and not single_fanout:
            # Local DM->TRF/VRF fills stream per slice in parallel at `te.bytes_per_cycle`.
            comp = self.compiler or Compiler()
            scale = comp.sub_trf_scale if item.unit is work.ComputeUnit.SUB else 1.0
            slice_rate = (pe.tu.te.bytes_per_cycle / scale) * chip.tcp_clock
            transfer = item.slice_bytes / Rate(slice_rate, chip.clock_tolerance, slice_rate)
            return (transfer + pe.tu.te.fill_overhead.interval) * self.stretch()
        source_slices = min(
            chip.slices,
            max(1, item.active_slices)
            if item.active_slices is not None
            else max(1, item.active_pes) * pe.slices,
        )
        volume = item.bytes_count * self.pad(max(1, item.burst), hbm.write_sector)
        sync = chip.dma.sync.interval if item.cross_cluster else Interval.ZERO
        if single_fanout or (source_slices == 1 and item.bytes_count > max(1, item.burst)):
            return (
                volume / switch.single_slice_fanout_rate + chip.dma.launch.interval + sync
            ) * self.fabric()
        cross_pe = item.cross_pe and not item.cross_cluster
        base_rate = switch.cross_pe_remap_rate if cross_pe else switch.rate
        s_lim = 0.5 if item.cross_cluster else 1.0
        fabric_scale = 1.0 if cross_pe else min(source_slices / chip.slices, s_lim)
        return (
            volume / (base_rate * fabric_scale) + chip.dma.launch.interval + sync
        ) * self.fabric()

    def switch(self, item: work.Switch) -> Interval:
        chip, switch = self.machine.chip, self.machine.chip.cluster.switch
        if item.slice0 is not None:
            pkt_b = switch.packet_bytes
            per_sl = (
                item.slice_bytes
                if item.slice_bytes is not None
                else max(pkt_b, item.bytes_count // max(1, chip.slices))
            )
            pkts = max(1, (per_sl + pkt_b - 1) // pkt_b)
            pkt_rate = chip.tcp_clock / (2 * item.slice0 + 3)
            base = pkts / Rate(pkt_rate, chip.clock_tolerance, pkt_rate) + chip.dma.launch.interval
        else:
            hops = max(0, item.ring_size - 1)
            bcast = item.config != "Transpose" and (
                item.unit is None or item.config == "CustomBroadcast"
            )
            ring_scale = 1.0 + min(hops, 2 * chip.clusters * chip.cluster.pes) if bcast else 1.0
            base = (
                (item.bytes_count * ring_scale) / switch.rate
                + switch.hop_latency * hops
                + chip.dma.sync.interval
            )
        comp = self.compiler or Compiler()
        if item.config == "TransposedBroadcast1" and item.unit is work.ComputeUnit.MAIN:
            return base * comp.main_transposed_bcast_scale
        return base * comp.sub_switch_scale if item.unit is work.ComputeUnit.SUB else base

    def link(self, item: work.Link) -> Interval:
        link = self.machine.interconnect
        extra = self.machine.chip.dma.sync.interval * max(0, item.chips - 2)
        return item.bytes_count / link.rate.capped(link.peak) + link.sync.interval + extra

    def price(self, item: work.Item) -> Interval:
        """Dispatches one hardware-block `item` to its physical pricing method."""
        match item:
            case work.Dpe():
                return self.dpe(item)
            case work.Ve():
                return self.ve(item)
            case work.Te():
                return self.te(item)
            case work.Hbm():
                return self.hbm(item)
            case work.Sram():
                return self.sram(item)
            case work.Switch():
                return self.switch(item)
            case work.Link():
                return self.link(item)


def duration(
    item: work.Item,
    contention: MemoryContention,
    machine: Machine,
    compiler: Compiler | None = None,
) -> Interval:
    """Computes the physical `[lower, upper]` duration of one hardware-block `item`."""
    return Pricing(machine, contention, compiler).price(item)
