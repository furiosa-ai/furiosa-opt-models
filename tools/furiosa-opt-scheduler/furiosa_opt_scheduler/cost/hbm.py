"""Sector traffic and service time for tensor DMA."""

import math

from ..ir.work import Hbm, HbmCliff, HbmDirection
from ..machine import Interval, Machine, MemoryContention, Rate

__all__ = ["duration", "hold", "payload", "traffic"]


def payload(item: Hbm) -> int:
    if item.direction is HbmDirection.GATHER or item.cliff is HbmCliff.ORDER_MISMATCH:
        return item.bytes_count * item.replicas
    return item.bytes_count


def traffic(item: Hbm, machine: Machine) -> float:
    hbm = machine.chip.hbm
    size, burst = payload(item), item.burst
    if item.direction.is_write and burst >= hbm.write_sector:
        sector = hbm.write_sector

        def volume(length: int) -> int:
            full, tail = divmod(length, sector)
            # A partial sector needs its previous contents as well as the merged write.
            return (full + (2 if tail else 0)) * sector

        count, last = divmod(size, burst)
        return count * volume(burst) + volume(last)
    if not item.direction.is_write and burst % hbm.read_sector and hbm.read_sector % burst:
        sector = hbm.read_sector
        return size * ((burst + sector - math.gcd(burst, sector)) / burst)
    quantum = hbm.write_sector if item.direction.is_write else max(1, hbm.read_sector // 2)
    return size * (((burst + quantum - 1) // quantum) * quantum / burst)


def hold(item: Hbm, machine: Machine) -> Interval:
    dma = machine.chip.dma
    if not item.requests:
        return dma.launch.interval
    if item.lists > 0:
        return dma.launch.interval.max(
            dma.gather_per_list * item.lists + dma.gather_list_entry * item.requests
        )
    clusters = min(machine.chip.clusters, max(1, item.active_clusters or machine.chip.clusters))
    requests = item.requests * item.replicas / clusters
    return dma.launch.interval.max(dma.gather_base.interval + dma.gather_per_req * requests)


def duration(item: Hbm, machine: Machine, contention: MemoryContention) -> Interval:
    def saturate(active: float, capacity: float, half: float) -> float:
        return ((capacity + half) / capacity) * active / (active + half)

    chip, pe = machine.chip, machine.chip.cluster.pe
    clusters = min(chip.clusters, max(1, item.active_clusters or chip.clusters))
    all_pes = chip.clusters * chip.cluster.pes
    pes_per_cluster = min(chip.cluster.pes, max(1.0, (item.active_pes or all_pes) / clusters))
    slices_per_pe = min(
        pe.slices,
        max(1.0, (item.active_slices or chip.slices) / (clusters * pes_per_cluster)),
    )
    occ = (
        (clusters / chip.clusters)
        * saturate(pes_per_cluster, chip.cluster.pes, chip.cluster.pes)
        * saturate(slices_per_pe, pe.slices, pe.slices / 4)
    )

    burst = item.burst
    hbm, dma = chip.hbm, chip.dma
    short_write = item.direction.is_write and burst < hbm.write_sector
    partial_read = not item.direction.is_write and burst % hbm.write_sector != 0
    unaligned_stride = item.stride is not None and item.stride % chip.cluster.pe.sram.page != 0
    raw_rate = hbm.sequential
    if contention == MemoryContention.CONTENDED:
        raw_rate = hbm.gather_write if item.direction is HbmDirection.GATHER else hbm.read_write
    elif item.direction is HbmDirection.GATHER or partial_read or short_write or unaligned_stride:
        raw_rate = hbm.gather
    cap = min(raw_rate.nominal, hbm.peak, hbm.sequential.nominal)
    if partial_read and burst < hbm.bus_width // 8:
        cap = min(cap, hbm.sub256_read_rate.nominal)
    elif partial_read and hbm.read_sector % burst != 0:
        cap = min(cap, hbm.unaligned_read_rate.nominal)
    match item.cliff:
        case HbmCliff.DOUBLE_PADDED:
            cap = min(cap, hbm.double_padded_read_rate.nominal)
        case HbmCliff.STRIDED_CHUNK:
            cap /= hbm.strided_chunk_penalty
        case HbmCliff.ORDER_MISMATCH | HbmCliff.NONE:
            pass
    size = payload(item)
    transfer = traffic(item, machine) / (Rate(cap, raw_rate.tolerance, hbm.peak) * occ)
    if item.cliff is HbmCliff.ORDER_MISMATCH:
        transfer = transfer.max(size / (hbm.order_mismatch_read_rate * occ))
    if item.replicas > 1 and size == item.bytes_count:
        padded = ((burst + hbm.write_sector - 1) // hbm.write_sector) * hbm.write_sector
        write_bytes = size * item.replicas * (padded / burst)
        if item.replicas > all_pes:
            active_sl = item.active_slices or chip.slices
            streams = min(pes_per_cluster, max(0.5, active_sl / (clusters * item.replicas)))
            mcast_occ = occ * saturate(streams, pes_per_cluster, 1.0)
            transfer = transfer.max(write_bytes / (hbm.multicast_rate * mcast_occ))
        else:
            transfer = transfer.max(write_bytes / (hbm.sequential * occ))
    if short_write:
        root = math.sqrt(hbm.write_sector / burst)
        transfer = transfer.max((size * root) / (hbm.sub256_write_rate * occ))
        if burst < hbm.bus_width // 8:
            bursts = (size + burst - 1) // burst
            waves = bursts / (chip.slices * dma.fifo_depth)
            transfer = transfer.max(hbm.partial_burst_penalty * (waves * root))
    return (transfer + dma.launch.interval).max(hold(item, machine))
