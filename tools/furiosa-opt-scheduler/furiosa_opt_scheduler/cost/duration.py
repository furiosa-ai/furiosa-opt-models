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
        body, ft = (item.macs * padding) / rate, item.fetch
        if ft is not None and ft.config == "Broadcast1" and ft.slice0 is not None:
            pkt_b = chip.cluster.switch.packet_bytes
            per_sl = ft.slice_bytes or max(pkt_b, ft.bytes_count // max(1, chip.slices))
            ring = ft.slice1 * ft.slice0 if ft.slice1 is not None else ft.ring_size
            clk = Rate(chip.tcp_clock, chip.clock_tolerance, chip.tcp_clock)
            body = body.max((max(1, (per_sl + pkt_b - 1) // pkt_b) * max(1, ring)) / clk)
            return (body + dpe.launch.interval) * self.stretch()
        comp = body + dpe.launch.interval
        return comp.max(self.switch(ft)) if ft is not None else comp

    def ve(self, item: work.Ve) -> Interval:
        chip, clk = self.machine.chip, self.machine.chip.tcp_clock
        ve, tol = chip.cluster.pe.tu.ve, chip.clock_tolerance
        sub_s = (self.compiler or Compiler()).sub_ve_scale
        sc_u = sub_s if item.unit is work.ComputeUnit.SUB else 1.0
        passes = max(1, (item.vrf_slots + ve.vrf_slots - 1) // ve.vrf_slots)
        inter = ve.inter_slice_overhead.interval if item.inter_slice else Interval.ZERO
        if item.slice_ops is None and item.sfu_ops == 0 and item.reduce_stages == 0:
            peak = chip.slices * ve.ways_for(item.dtype.bits) * clk
            return (item.ops / Rate(peak, tol, peak) + ve.reduction_latency * passes + inter) * sc_u
        sl_ops = item.slice_ops if item.slice_ops is not None else max(1, item.ops // chip.slices)
        sr, sf = ve.ways_for(item.dtype.bits) * clk, ve.sfu_ops_per_cycle * clk
        rr = ve.reduce_ops_per_cycle * clk
        stages = max(1, item.linear_stages)
        comp, oh = (sl_ops * stages) / Rate(sr, tol, sr), ve.reduction_latency * passes + inter
        if item.sfu_ops > 0:
            comp = comp.max((sl_ops * item.sfu_ops) / Rate(sf, 0.05, sf))
            oh = oh + ve.sfu_overhead * item.sfu_ops
        if item.reduce_stages > 0:
            comp = comp.max((sl_ops * item.reduce_stages) / Rate(rr, 0.05, rr))
            oh = oh + ve.local_reduce_overhead * item.reduce_stages
        return (comp + oh) * sc_u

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
        if item.channel is work.Engine.PDMA:
            link = self.machine.interconnect
            hops = dma.pdma_hop_overhead_us * max(0, self.machine.chips - 2)
            if item.bytes_count <= dma.pdma_small_swap_threshold:
                return (item.bytes_count / dma.pdma_small_swap_bw).max(link.sync.interval) + hops
            return item.bytes_count / link.rate.capped(link.peak) + link.sync.interval + hops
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
        match item.cliff:
            case work.HbmCliff.DOUBLE_PADDED:
                cap = min(channel_rate.nominal, hbm.double_padded_read_rate.nominal)
                channel_rate = Rate(cap, channel_rate.tolerance, hbm.peak)
            case work.HbmCliff.STRIDED_CHUNK:
                cap = channel_rate.nominal / hbm.strided_chunk_penalty
                channel_rate = Rate(cap, channel_rate.tolerance, hbm.peak)
            case work.HbmCliff.ORDER_MISMATCH | work.HbmCliff.NONE:
                pass
        gather_mult = (
            item.replicas
            if item.direction is work.HbmDirection.GATHER
            or item.cliff is work.HbmCliff.ORDER_MISMATCH
            else 1
        )
        eff_bytes = item.bytes_count * gather_mult
        transfer = (eff_bytes * amplification) / (channel_rate * occ)
        if item.cliff is work.HbmCliff.ORDER_MISMATCH:
            transfer = transfer.max(eff_bytes / (hbm.order_mismatch_read_rate * occ))
        if item.direction.is_write and unaligned_burst:
            rmw = amplification**0.5 if item.replicas > 1 else 1.0
            transfer = transfer.max((eff_bytes * rmw) / (hbm.sub256_write_rate * occ))
        if item.replicas > 1 and gather_mult == 1:
            write_bytes = item.bytes_count * item.replicas * self.pad(burst, hbm.write_sector)
            transfer = transfer.max(write_bytes / (hbm.sequential * occ))
        issue = dma.launch * (1.0 + math.log2(item.replicas) / chip.clusters)
        base = transfer + issue
        if item.direction is work.HbmDirection.GATHER and item.requests and item.requests > 0:
            clusters = min(chip.clusters, max(1, item.active_clusters or chip.clusters))
            reqs_per_cl = (item.requests * item.replicas) / clusters
            gather_floor = dma.gather_base.interval + dma.gather_per_req * reqs_per_cl
            base = base.max(gather_floor)
        bursts, wave = (eff_bytes + burst - 1) // burst, chip.slices * dma.fifo_depth
        beat = max(1, hbm.bus_width // 8)
        if item.direction.is_write and unaligned_burst:
            act_sl = max(1, item.active_slices or chip.slices)
            rmw_floor = hbm.partial_burst_penalty * min(1.0, bursts / act_sl)
            pen = hbm.partial_burst_penalty * ((bursts / wave) * (amplification**0.5))
            if burst < beat:
                return transfer.max(pen).max(rmw_floor) + issue
            if burst < hbm.write_sector:
                return transfer.max(rmw_floor) + issue
            return (transfer.max(rmw_floor) + issue) + pen
        if burst < read_quantum:
            return base.max(dma.launch.interval + dma.gather_per_req * bursts)
        return base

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
        oh = chip.dma.launch.interval + sync
        bank_pen = 1.0 + switch.fanout_bank_contention * max(0.0, math.log2(item.fanout) - 2.0)
        if single_fanout or (source_slices == 1 and item.bytes_count > max(1, item.burst)):
            rate = switch.single_slice_fanout_rate * (1.0 / bank_pen)
            return (volume / rate + oh) * self.fabric()
        cross_pe = item.cross_pe and not item.cross_cluster
        base_rate = switch.cross_pe_remap_rate if cross_pe else switch.rate
        lim = 0.5 if item.cross_cluster else 1.0
        scale = 1.0 if cross_pe else min(source_slices / chip.slices, lim)
        if item.fanout > 1:
            if cross_pe:
                all_pes = max(1, chip.clusters * chip.cluster.pes)
                egress = min(1.0, (max(1, item.active_pes) * chip.clusters) / all_pes)
                scale = min(scale, egress) / bank_pen
            elif item.cross_cluster:
                per_cl = max(1.0, item.fanout / max(1, chip.clusters))
                scale = min(scale, 1.0 / per_cl) / bank_pen
            else:
                scale = min(scale, 1.0 / item.fanout) / bank_pen
        return (volume / (base_rate * scale) + oh) * self.fabric()

    def switch(self, item: work.Switch) -> Interval:
        chip, switch = self.machine.chip, self.machine.chip.cluster.switch
        if item.config in ("CustomBroadcast", "Transpose"):
            pkt_b = switch.packet_bytes
            per_sl = item.slice_bytes or max(pkt_b, item.bytes_count // max(1, chip.slices))
            flits = max(1, (per_sl + pkt_b - 1) // pkt_b)
            ring = (
                max(1, item.slice1 * item.slice0)
                if item.config == "Transpose"
                and item.slice1 is not None
                and item.slice0 is not None
                else max(1, item.ring_size)
            )
            clk = Rate(chip.core_clock, chip.clock_tolerance, chip.core_clock)
            oh = (
                chip.cluster.pe.tu.te.fill_overhead.interval
                if item.config == "CustomBroadcast"
                else chip.dma.launch.interval
            )
            base = (2 * flits * ring) / clk + oh
        elif item.slice0 is not None:
            pkt_b, s1 = switch.packet_bytes, item.slice1
            per_sl = item.slice_bytes or max(pkt_b, item.bytes_count // max(1, chip.slices))
            pkts = max(1, (per_sl + pkt_b - 1) // pkt_b)
            b1 = item.config == "Broadcast1" and s1 is not None and item.slice0 > 1
            b01 = item.config == "Broadcast01" and s1 is not None and s1 > 1
            if b1 and s1:
                cy = s1 * item.slice0
            elif b01 and s1:
                cy = s1 * max(item.slice0, item.time0)
            else:
                cy = 2 * item.slice0 + 3
            pkt_rate = chip.tcp_clock / cy
            base = pkts / Rate(pkt_rate, chip.clock_tolerance, pkt_rate) + chip.dma.launch.interval
        else:
            hops, cfg = max(0, item.ring_size - 1), item.config
            bcast = cfg != "Transpose" and (item.unit is None or cfg == "CustomBroadcast")
            ring_scale = 1.0 + min(hops, 2 * chip.clusters * chip.cluster.pes) if bcast else 1.0
            base = (
                (item.bytes_count * ring_scale) / switch.rate
                + switch.hop_latency * hops
                + chip.dma.sync.interval
            )
        comp = self.compiler or Compiler()
        if item.config == "TransposedBroadcast1" and item.unit is work.ComputeUnit.MAIN:
            return base * comp.main_transposed_bcast_scale
        sub_dm = item.unit is work.ComputeUnit.SUB and (
            item.config == "TransposedBroadcast1"
            or (item.config == "Broadcast1" and item.slice0 == 1)
        )
        scaled = base * comp.sub_switch_scale if sub_dm else base
        return scaled * self.stretch()

    def link(self, item: work.Link) -> Interval:
        dma, link = self.machine.chip.dma, self.machine.interconnect
        if item.channel is work.Engine.TDMA:
            body = (item.bytes_count / dma.tdma_peer_bw).max(
                dma.tdma_peer_small_burst_floor.interval
            )
            return body + dma.sync.interval * max(0, item.chips - 2)
        extra = dma.pdma_hop_overhead_us * max(0, item.chips - 2)
        if item.bytes_count <= dma.pdma_small_swap_threshold:
            return (item.bytes_count / dma.pdma_small_swap_bw).max(link.sync.interval) + extra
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
    item: work.Item, contention: MemoryContention,
    machine: Machine, compiler: Compiler | None = None,
) -> Interval:  # fmt: skip
    """Computes the physical `[lower, upper]` duration of one hardware-block `item`."""
    return Pricing(machine, contention, compiler).price(item)
