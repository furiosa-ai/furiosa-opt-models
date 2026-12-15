"""Physical hardware-block duration formulas over bounded rates and overheads."""

from __future__ import annotations

from ..ir import work
from ..ir.mapping import DpePrecision
from ..machine import Duration, Interval, Machine, MemoryContention, Overhead, Rate

__all__ = ["duration"]

HBM_READ_SECTOR = 128
HBM_WRITE_SECTOR = 256
SRAM_FILL_OVERHEAD = Overhead(Duration(0.131), Duration(0.01))


def duration(item: work.Item, contention: MemoryContention, machine: Machine) -> Interval:
    """Computes the physical `[lower, upper]` duration of one hardware-block `item`."""
    chip = machine.chip
    pe = chip.cluster.pe
    switch = chip.cluster.switch

    def pad_ratio(size: int, quantum: int) -> float:
        return (((size + quantum - 1) // quantum) * quantum) / size

    def saturate(active: float, capacity: float, half: float) -> float:
        return ((capacity + half) / capacity) * active / (active + half)

    def hbm_occupancy(hbm_item: work.Hbm) -> float:
        clusters = min(chip.clusters, max(1, hbm_item.active_clusters or chip.clusters))
        all_pes = chip.clusters * chip.cluster.pes
        pes_per_cluster = min(
            chip.cluster.pes, max(1.0, (hbm_item.active_pes or all_pes) / clusters)
        )
        slices_per_pe = min(
            pe.slices,
            max(1.0, (hbm_item.active_slices or chip.slices) / (clusters * pes_per_cluster)),
        )
        return (
            (clusters / chip.clusters)
            * saturate(pes_per_cluster, chip.cluster.pes, chip.cluster.pes)
            * saturate(slices_per_pe, pe.slices, pe.slices * 0.25)
        )

    def dm_port_stretch() -> float:
        if contention != MemoryContention.CONTENDED:
            return 1.0
        dm_bw = chip.slices * pe.tu.dpe.array_rows * chip.clock
        return 1.0 / max(0.5, 1.0 - chip.hbm.sequential.nominal / dm_bw)

    def sram_port_stretch() -> float:
        if contention != MemoryContention.CONTENDED:
            return 1.0
        return 1.0 + chip.hbm.read_write.nominal / (2.0 * switch.rate.nominal)

    match item:
        case work.Dpe():
            dpe = pe.tu.dpe
            is_fp8 = item.dtype.dpe_precision == DpePrecision.FP8
            rate = (dpe.fp8 if is_fp8 else dpe.bf16).capped(
                dpe.peak_fp8 if is_fp8 else dpe.peak_bf16
            )
            padding = pad_ratio(item.rows, dpe.array_rows) if item.rows and item.rows > 0 else 1.0
            return ((item.macs * padding) / rate + dpe.launch.interval) * dm_port_stretch()

        case work.Ve():
            ve = pe.tu.ve
            peak = chip.slices * ve.ops_per_cycle * chip.clock
            passes = max(1, (item.vrf_slots + ve.vrf_slots - 1) // ve.vrf_slots)
            return item.ops / Rate(peak, 0.03, peak) + ve.reduction_latency * passes

        case work.Te():
            te = pe.tu.te
            peak = chip.slices * te.bytes_per_cycle * chip.clock
            max_rows = te.max_rows(item.dtype.bits)
            passes = max(1, (item.in_rows + max_rows - 1) // max_rows)
            return item.bytes_count / Rate(peak, 0.03, peak) + pe.tu.ve.reduction_latency * (
                passes - 1
            )

        case work.Hbm():
            hbm, dma = chip.hbm, chip.dma
            burst = max(1, item.burst)
            sector = HBM_WRITE_SECTOR if item.direction.is_write else HBM_READ_SECTOR
            amplification = pad_ratio(burst, sector)
            unaligned_stride = item.stride is not None and item.stride % pe.sram.page != 0
            unaligned_burst = burst % HBM_WRITE_SECTOR != 0
            channel_rate = (
                hbm.read_write
                if contention == MemoryContention.CONTENDED
                else hbm.gather
                if (
                    item.direction is work.HbmDirection.GATHER
                    or unaligned_burst
                    or unaligned_stride
                )
                else hbm.sequential
            ).capped(hbm.peak)
            occupancy = hbm_occupancy(item)
            transfer = (item.bytes_count * amplification) / (channel_rate * occupancy)
            if item.replicas > 1:
                write_bytes = item.bytes_count * item.replicas * pad_ratio(burst, HBM_WRITE_SECTOR)
                transfer = transfer.max(write_bytes / (switch.rate * occupancy))
            issue = dma.launch * (1.0 + max(0, item.replicas - 1) / dma.fifo_depth)
            bursts = (item.bytes_count + burst - 1) // burst
            wave = chip.slices * dma.fifo_depth
            penalty = (
                hbm.partial_burst_penalty * ((bursts / wave) * (amplification**0.5))
                if item.direction.is_write and unaligned_burst
                else dma.launch * min(max(0, bursts - 1), HBM_READ_SECTOR / burst - 1.0)
                if burst < HBM_READ_SECTOR
                else Interval.ZERO
            )
            return transfer + issue + penalty

        case work.Sram():
            if item.slice_bytes is not None:
                # Local DM->TRF/VRF fills stream per slice in parallel at 8 B/cy.
                slice_rate = pe.tu.te.bytes_per_cycle * chip.clock
                transfer = item.slice_bytes / Rate(slice_rate, 0.03, slice_rate)
                return (transfer + SRAM_FILL_OVERHEAD.interval) * dm_port_stretch()
            source_slices = min(
                chip.slices,
                max(1, item.active_slices)
                if item.active_slices is not None
                else max(1, item.active_pes) * pe.slices,
            )
            # Source slice read ports and the inter-cluster bridge sit in series.
            fabric_scale = min(source_slices / chip.slices, 0.5 if item.cross_cluster else 1.0)
            volume = item.bytes_count * pad_ratio(max(1, item.burst), HBM_WRITE_SECTOR)
            sync = chip.dma.sync.interval if item.cross_cluster else Interval.ZERO
            base = volume / (switch.rate * fabric_scale) + chip.dma.launch.interval + sync
            return base * sram_port_stretch()

        case work.Switch():
            hops = max(0, item.ring_size - 1)
            lanes = 2 * chip.clusters * chip.cluster.pes
            ring_scale = 1.0 + min(hops, lanes)
            return (
                (item.bytes_count * ring_scale) / switch.rate
                + switch.hop_latency * hops
                + chip.dma.sync.interval
            )

        case work.Link():
            link = machine.interconnect
            extra_hops = max(0, item.chips - 2)
            return (
                item.bytes_count / link.rate.capped(link.peak)
                + link.sync.interval
                + chip.dma.sync.interval * extra_hops
            )
