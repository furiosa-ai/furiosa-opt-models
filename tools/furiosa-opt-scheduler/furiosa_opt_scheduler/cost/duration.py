"""Physical hardware-block duration formulas over bounded rates and overheads."""

from __future__ import annotations

from dataclasses import dataclass

from ..ir import work
from ..ir.mapping import DpePrecision
from ..machine import Duration, Interval, Machine, MemoryContention, Overhead, Rate

__all__ = ["Pricing", "duration"]

HBM_READ_SECTOR = 128
HBM_WRITE_SECTOR = 256
HBM_SUB256_READ_RATE = 450e9
HBM_SUB256_WRITE_RATE = 19e9
SWITCH_PACKET_BYTES = 32
CROSS_PE_REMAP_RATE = 0.38e12
SINGLE_SLICE_FANOUT_RATE = 70e9
SRAM_FILL_OVERHEAD = Overhead(Duration(0.131), Duration(0.01))
GATHER_BASE_OVERHEAD = Overhead(Duration(1.4), Duration(0.1))
GATHER_REQ_OVERHEAD = Overhead(Duration(0.00215), Duration(0.00015))


@dataclass(frozen=True, slots=True)
class Pricing:
    """Stateless physical duration model bound to one `Machine` and `MemoryContention` state."""

    machine: Machine
    contention: MemoryContention

    @staticmethod
    def pad(size: int, quantum: int) -> float:
        return (((size + quantum - 1) // quantum) * quantum) / size

    @staticmethod
    def saturate(active: float, capacity: float, half: float) -> float:
        return ((capacity + half) / capacity) * active / (active + half)

    def occupancy(self, item: work.Hbm) -> float:
        chip = self.machine.chip
        pe = chip.cluster.pe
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
            * self.saturate(slices_per_pe, pe.slices, pe.slices * 0.25)
        )

    def stretch(self) -> float:
        if self.contention != MemoryContention.CONTENDED:
            return 1.0
        chip = self.machine.chip
        dm_bw = chip.slices * chip.cluster.pe.tu.dpe.array_rows * chip.clock
        return 1.0 / max(0.5, 1.0 - chip.hbm.sequential.nominal / dm_bw)

    def fabric(self) -> float:
        if self.contention != MemoryContention.CONTENDED:
            return 1.0
        chip = self.machine.chip
        return 1.0 + chip.hbm.read_write.nominal / (2.0 * chip.cluster.switch.rate.nominal)

    def dpe(self, item: work.Dpe) -> Interval:
        dpe = self.machine.chip.cluster.pe.tu.dpe
        is_fp8 = item.dtype.dpe_precision == DpePrecision.FP8
        rate = (dpe.fp8 if is_fp8 else dpe.bf16).capped(dpe.peak_fp8 if is_fp8 else dpe.peak_bf16)
        padding = self.pad(item.rows, dpe.array_rows) if item.rows and item.rows > 0 else 1.0
        return ((item.macs * padding) / rate + dpe.launch.interval) * self.stretch()

    def ve(self, item: work.Ve) -> Interval:
        chip = self.machine.chip
        ve = chip.cluster.pe.tu.ve
        peak = chip.slices * ve.ops_per_cycle * chip.clock
        passes = max(1, (item.vrf_slots + ve.vrf_slots - 1) // ve.vrf_slots)
        return item.ops / Rate(peak, 0.03, peak) + ve.reduction_latency * passes

    def te(self, item: work.Te) -> Interval:
        chip = self.machine.chip
        tu = chip.cluster.pe.tu
        peak = chip.slices * tu.te.bytes_per_cycle * chip.clock
        max_rows = tu.te.max_rows(item.dtype.bits)
        passes = max(1, (item.in_rows + max_rows - 1) // max_rows)
        return item.bytes_count / Rate(peak, 0.03, peak) + tu.ve.reduction_latency * (passes - 1)

    def hbm(self, item: work.Hbm) -> Interval:
        chip = self.machine.chip
        pe, switch, hbm, dma = chip.cluster.pe, chip.cluster.switch, chip.hbm, chip.dma
        burst = max(1, item.burst)
        sector = HBM_WRITE_SECTOR if item.direction.is_write else HBM_READ_SECTOR
        amplification = self.pad(burst, sector)
        unaligned_stride = item.stride is not None and item.stride % pe.sram.page != 0
        unaligned_burst = burst % HBM_WRITE_SECTOR != 0
        channel_rate = (
            hbm.read_write
            if self.contention == MemoryContention.CONTENDED
            else hbm.gather
            if (item.direction is work.HbmDirection.GATHER or unaligned_burst or unaligned_stride)
            else hbm.sequential
        ).capped(hbm.peak)
        occ = self.occupancy(item)
        if not item.direction.is_write and unaligned_burst and HBM_READ_SECTOR < burst < 512:
            cap = min(channel_rate.nominal, HBM_SUB256_READ_RATE)
            channel_rate = Rate(cap, channel_rate.tolerance, hbm.peak)
        transfer = (item.bytes_count * amplification) / (channel_rate * occ)
        if item.direction.is_write and burst < HBM_WRITE_SECTOR:
            rmw_rate = Rate(HBM_SUB256_WRITE_RATE, hbm.gather.tolerance)
            transfer = transfer.max(item.bytes_count / (rmw_rate * occ))
        if item.replicas > 1:
            write_bytes = item.bytes_count * item.replicas * self.pad(burst, HBM_WRITE_SECTOR)
            transfer = transfer.max(write_bytes / (switch.rate * occ))
        issue = dma.launch * (1.0 + max(0, item.replicas - 1) / dma.fifo_depth)
        base = transfer + issue
        if item.direction is work.HbmDirection.GATHER and item.requests and item.requests > 0:
            clusters = min(chip.clusters, max(1, item.active_clusters or chip.clusters))
            reqs_per_cl = item.requests / clusters
            gather_floor = GATHER_BASE_OVERHEAD.interval + GATHER_REQ_OVERHEAD * reqs_per_cl
            base = base.max(gather_floor)
        bursts = (item.bytes_count + burst - 1) // burst
        wave = chip.slices * dma.fifo_depth
        penalty = (
            hbm.partial_burst_penalty * ((bursts / wave) * (amplification**0.5))
            if item.direction.is_write and unaligned_burst
            else dma.launch * min(max(0, bursts - 1), HBM_READ_SECTOR / burst - 1.0)
            if burst < HBM_READ_SECTOR
            else Interval.ZERO
        )
        return base + penalty

    def sram(self, item: work.Sram) -> Interval:
        chip = self.machine.chip
        pe, switch = chip.cluster.pe, chip.cluster.switch
        single_fanout = (
            item.active_slices == 1
            and item.slice_bytes is not None
            and item.bytes_count > item.slice_bytes
        )
        if item.slice_bytes is not None and not single_fanout:
            # Local DM->TRF/VRF fills stream per slice in parallel at 8 B/cy.
            slice_rate = pe.tu.te.bytes_per_cycle * chip.clock
            transfer = item.slice_bytes / Rate(slice_rate, 0.03, slice_rate)
            return (transfer + SRAM_FILL_OVERHEAD.interval) * self.stretch()
        source_slices = min(
            chip.slices,
            max(1, item.active_slices)
            if item.active_slices is not None
            else max(1, item.active_pes) * pe.slices,
        )
        volume = item.bytes_count * self.pad(max(1, item.burst), HBM_WRITE_SECTOR)
        sync = chip.dma.sync.interval if item.cross_cluster else Interval.ZERO
        if single_fanout or (source_slices == 1 and item.bytes_count > max(1, item.burst)):
            fanout_rate = Rate(SINGLE_SLICE_FANOUT_RATE, switch.rate.tolerance)
            return (volume / fanout_rate + chip.dma.launch.interval + sync) * self.fabric()
        fabric_scale = min(source_slices / chip.slices, 0.5 if item.cross_cluster else 1.0)
        base_rate = (
            Rate(CROSS_PE_REMAP_RATE, switch.rate.tolerance)
            if item.cross_pe and not item.cross_cluster
            else switch.rate
        )
        base = volume / (base_rate * fabric_scale) + chip.dma.launch.interval + sync
        return base * self.fabric()

    def switch(self, item: work.Switch) -> Interval:
        chip = self.machine.chip
        switch = chip.cluster.switch
        if item.slice0 is not None:
            per_slice = (
                item.slice_bytes
                if item.slice_bytes is not None
                else max(SWITCH_PACKET_BYTES, item.bytes_count // max(1, chip.slices))
            )
            pkts = max(1, (per_slice + SWITCH_PACKET_BYTES - 1) // SWITCH_PACKET_BYTES)
            pkt_rate = chip.clock / (2 * item.slice0 + 3)
            return pkts / Rate(pkt_rate, 0.03, pkt_rate) + chip.dma.launch.interval
        hops = max(0, item.ring_size - 1)
        lanes = 2 * chip.clusters * chip.cluster.pes
        ring_scale = 1.0 + min(hops, lanes)
        return (
            (item.bytes_count * ring_scale) / switch.rate
            + switch.hop_latency * hops
            + chip.dma.sync.interval
        )

    def link(self, item: work.Link) -> Interval:
        link = self.machine.interconnect
        extra_hops = max(0, item.chips - 2)
        return (
            item.bytes_count / link.rate.capped(link.peak)
            + link.sync.interval
            + self.machine.chip.dma.sync.interval * extra_hops
        )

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


def duration(item: work.Item, contention: MemoryContention, machine: Machine) -> Interval:
    """Computes the physical `[lower, upper]` duration of one hardware-block `item`."""
    return Pricing(machine, contention).price(item)
