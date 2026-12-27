"""Physical hardware-block duration formulas over bounded rates and overheads."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..ir import work
from ..ir.mapping import DpePrecision, Scalar
from ..machine import Interval, Machine, MemoryContention, Overhead, Rate
from . import hbm

__all__ = ["Pricing", "duration"]


@dataclass(frozen=True, slots=True)
class Pricing:
    """Stateless physical duration model bound to one `Machine` and `MemoryContention` state."""

    machine: Machine
    contention: MemoryContention

    @staticmethod
    def pad(size: int, quantum: int) -> float:
        return (((size + quantum - 1) // quantum) * quantum) / size

    def dpe(self, item: work.Dpe) -> Interval:
        chip, dpe = self.machine.chip, self.machine.chip.cluster.pe.tu.dpe
        is_fp8 = item.dtype.dpe_precision == DpePrecision.FP8
        slices = min(item.active_slices or chip.slices, chip.slices)
        rate = (dpe.fp8 if is_fp8 else dpe.bf16).capped(dpe.peak_fp8 if is_fp8 else dpe.peak_bf16)
        rate = rate * (slices / chip.slices)
        tail = dpe.launch.nominal
        if item.read_bytes is not None:
            cols = dpe.fp8_cols if is_fp8 else dpe.bf16_cols
            peak = slices * dpe.mac_rows * cols * chip.tcp_clock
            rate = Rate(peak, chip.clock_tolerance, peak)
            if item.dtype is Scalar.F8E4M3 and item.inter_slice:
                tail = dpe.fp8_reduce_tail
            elif item.dtype is Scalar.BF16 and item.inter_slice:
                tail = dpe.reduce_tail if item.output is Scalar.F32 else dpe.narrow_tail
            elif item.dtype is Scalar.BF16 and item.fetch_packets and not item.occupies_ve:
                tail = dpe.broadcast_tail
        completion = Overhead(tail, dpe.launch.tolerance).interval
        rows = dpe.mac_rows * (dpe.fp8_cols // dpe.bf16_cols if is_fp8 else 1)
        padding = self.pad(item.rows, rows) if item.rows else 1.0
        body, ft = (item.macs * padding) / rate, item.fetch
        if ft is not None and ft.config == "Broadcast1" and ft.slice0 is not None:
            pkt_b = chip.cluster.switch.packet_bytes
            per_sl = ft.slice_bytes or max(pkt_b, ft.bytes_count // max(1, chip.slices))
            ring = ft.slice1 * ft.slice0 if ft.slice1 is not None else ft.ring_size
            clk = Rate(chip.tcp_clock, chip.clock_tolerance, chip.tcp_clock)
            body = body.max((max(1, (per_sl + pkt_b - 1) // pkt_b) * max(1, ring)) / clk)
            return body + completion
        comp = body + completion
        return comp.max(self.switch(ft)) if ft is not None else comp

    def ve(self, item: work.Ve) -> Interval:
        chip, clk = self.machine.chip, self.machine.chip.tcp_clock
        ve, tol = chip.cluster.pe.tu.ve, chip.clock_tolerance
        passes = max(1, (item.vrf_slots + ve.vrf_slots - 1) // ve.vrf_slots)
        inter = ve.inter_slice_overhead.interval if item.inter_slice else Interval.ZERO
        oh = ve.reduction_latency * passes + inter
        sl_ops = item.slice_ops or math.ceil(item.ops / chip.slices)
        packets = item.packets or (sl_ops + ve.ways - 1) // ve.ways
        core = Rate(chip.core_clock, tol, chip.core_clock)
        if item.run is not None:
            period = ve.period(item.run, item.scale_lines) if item.scale_lines is not None else None
            if period and not packets % item.run:
                return (packets // item.run * period) / core + oh
        elif item.inter_slice and item.route_first:
            cycles = 2 if item.interleaved_owner else 4
            return packets * (8 if item.unit is work.ComputeUnit.SUB else cycles) / core + oh
        elif (
            item.unit is work.ComputeUnit.MAIN
            and item.dtype in (Scalar.BF16, Scalar.F32)
            and item.linear_stages == 1
            and item.sfu_ops <= 1
        ):
            return packets * 4 / core + oh
        if item.slice_ops is None and item.sfu_ops == 0 and item.reduce_stages == 0:
            peak = chip.slices * ve.ways_for(item.dtype.bits) * clk
            return item.ops / Rate(peak, tol, peak) + ve.reduction_latency * passes + inter
        sr, sf = ve.ways_for(item.dtype.bits) * clk, ve.sfu_ops_per_cycle * clk
        rr = ve.reduce_ops_per_cycle * clk
        stages = max(1, item.linear_stages)
        comp = (sl_ops * stages) / Rate(sr, tol, sr)
        if item.sfu_ops > 0:
            comp = comp.max((sl_ops * item.sfu_ops) / Rate(sf, 0.05, sf))
            oh = oh + ve.sfu_overhead * item.sfu_ops
        if item.reduce_stages > 0:
            comp = comp.max((sl_ops * item.reduce_stages) / Rate(rr, 0.05, rr))
            oh = oh + ve.local_reduce_overhead * item.reduce_stages
        return comp + oh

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
        if item.channel is work.Engine.PDMA:
            return self.pdma(item.bytes_count, self.machine.chips, work.LinkKind.PCIE)
        return hbm.duration(item, self.machine, self.contention)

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
            slice_rate = (pe.tu.te.bytes_per_cycle) * chip.tcp_clock
            transfer = item.slice_bytes / Rate(slice_rate, chip.clock_tolerance, slice_rate)
            return transfer + pe.tu.te.fill_overhead.interval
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
            return volume / rate + oh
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
        return volume / (base_rate * scale) + oh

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
        return base

    def link(self, item: work.Link) -> Interval:
        dma = self.machine.chip.dma
        if item.channel is work.Engine.TDMA:
            body = (item.bytes_count / (dma.tdma_peer_bw * self.machine.link_share)).max(
                dma.tdma_peer_small_burst_floor.interval
            )
            return body + dma.sync.interval * max(0, item.chips - 2)
        return self.pdma(item.bytes_count, item.chips, item.kind)

    def pdma(self, size: int, chips: int, kind: work.LinkKind) -> Interval:
        dma, link = self.machine.chip.dma, self.machine.interconnect
        share = self.machine.link_share
        rate = (link.rate * share).capped(link.peak - self.machine.background)
        if kind in (work.LinkKind.ALL_TO_ALL, work.LinkKind.ALL_GATHER):
            return size / rate + link.sync.interval
        extra = dma.pdma_hop_overhead_us * max(0, chips - 2)
        if size <= dma.pdma_small_swap_threshold:
            return (size / (dma.pdma_small_swap_bw * share)).max(link.sync.interval) + extra
        return size / rate + link.sync.interval + extra

    def price(self, item: work.Item) -> Interval:
        """Dispatches one hardware-block `item` to its physical pricing method."""
        match item:
            case work.Dpe():
                return self.dpe(item)
            case work.Ve():
                chip = self.machine.chip
                sram = chip.cluster.pe.sram
                compute = self.ve(item)
                sub = item.unit is work.ComputeUnit.SUB
                if item.fetch_bytes and not (
                    item.inter_slice and item.interleaved_owner and not sub
                ):
                    packet = chip.cluster.switch.packet_bytes
                    volume = ((item.fetch_bytes + packet - 1) // packet) * packet
                    rate = (sram.sub_fetch if sub else sram.main_fetch) * chip.core_clock
                    compute = compute.max(volume / Rate(rate, chip.clock_tolerance, rate))
                if sub and item.commit_bytes:
                    rate = sram.sub_commit_bytes_per_cycle * chip.tcp_clock
                    return compute.max(item.commit_bytes / Rate(rate, chip.clock_tolerance, rate))
                return compute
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
    machine: Machine,
) -> Interval:  # fmt: skip
    """Computes the physical `[lower, upper]` duration of one hardware-block `item`."""
    return Pricing(machine, contention).price(item)
