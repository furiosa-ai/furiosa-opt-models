"""Single-chip RNGD physical hierarchy from HBM and DMA down to tensor units."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar

from .time import Duration, Overhead, Rate

__all__ = [
    "Chip",
    "Cluster",
    "ComputeUnit",
    "Dma",
    "Dpe",
    "Drain",
    "Engine",
    "Hbm",
    "MemoryContention",
    "Pe",
    "Sram",
    "Switch",
    "Te",
    "TensorUnit",
    "Ve",
]


@dataclass(frozen=True, slots=True)
class Chip:
    """One RNGD chip composed from HBM, DMA, and clusters."""

    core_clock: float = 2.0e9
    tcp_clock: float = 1.0e9
    clock_tolerance: float = 0.03
    hbm: Hbm = field(default_factory=lambda: Hbm())
    dma: Dma = field(default_factory=lambda: Dma())
    clusters: int = 2
    cluster: Cluster = field(default_factory=lambda: Cluster())

    @property
    def clock(self) -> float:
        return self.tcp_clock

    @property
    def slices(self) -> int:
        return self.clusters * self.cluster.pes * self.cluster.pe.slices

    @property
    def dm(self) -> int:
        return self.slices * self.cluster.pe.sram.dm


@dataclass(frozen=True, slots=True)
class Cluster:
    """One cluster of PEs joined by an on-chip switch."""

    pes: int = 4
    switch: Switch = field(default_factory=lambda: Switch())
    pe: Pe = field(default_factory=lambda: Pe())


@dataclass(frozen=True, slots=True)
class Pe:
    """One processing element owning slices, data SRAM, and tensor units."""

    slices: int = 64
    sram: Sram = field(default_factory=lambda: Sram())
    tu: TensorUnit = field(default_factory=lambda: TensorUnit())


@dataclass(frozen=True, slots=True)
class TensorUnit:
    """Compute engines inside one processing element (`Main` / `Sub`)."""

    dpe: Dpe = field(default_factory=lambda: Dpe())
    ve: Ve = field(default_factory=lambda: Ve())
    te: Te = field(default_factory=lambda: Te())


class Engine(StrEnum):
    MAIN, SUB, TDMA, PDMA, PCIE = "Main", "Sub", "Tdma", "Pdma", "Pcie"


class ComputeUnit(StrEnum):
    MAIN, SUB = "Main", "Sub"

    @property
    def engine(self) -> Engine:
        return Engine(self.value)


@dataclass(frozen=True, slots=True)
class Drain:
    ring: int = 1
    columns: int = 2
    interleave: int = 1
    transposed: bool = False
    scaled: bool = False


@dataclass(frozen=True, slots=True)
class Dpe:
    """Dot-product engine physical rates and systolic array tile minimums."""

    unit: ClassVar[ComputeUnit] = ComputeUnit.MAIN
    fp8: Rate = field(default_factory=lambda: Rate(256e12, 0.03))
    bf16: Rate = field(default_factory=lambda: Rate(128e12, 0.03))
    peak_fp8: float = 256e12
    peak_bf16: float = 128e12
    launch: Overhead = field(default_factory=lambda: Overhead(Duration(0.25), Duration(0.05)))
    half_clock: int = 870
    mac_rows: int = 8
    fp8_cols: int = 64
    bf16_cols: int = 32

    def tail(self, drain: Drain) -> int:
        reduce = {1: 0, 2: 42, 4: 79, 8: 151, 16: 295, 32: 505, 64: 1073}[drain.ring]
        release = 2 * (drain.columns - 1) * drain.interleave
        return 171 + reduce + release + 6 * drain.transposed + 40 * drain.scaled + self.half_clock

    @property
    def array_rows(self) -> int:
        return self.mac_rows

    @property
    def array_cols(self) -> int:
        return self.bf16_cols


@dataclass(frozen=True, slots=True)
class Ve:
    """Vector engine lane widths (`ways` int8/bf16, `fp_ways` fp32), VRF slots, and latency."""

    ways: int = 8
    fp_ways: int = 4
    sfu_ops_per_cycle: float = 4.0
    reduce_ops_per_cycle: float = 16.0
    vrf_slots: int = 2
    vrf_banks: int = 8
    vrf_bank_conflict_cycles: float = 4.09
    register_cache_lines: int = 32
    register_overflow_cycles: float = 11.5
    reduction_latency: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.19), Duration(0.03))
    )
    sfu_overhead: Overhead = field(default_factory=lambda: Overhead(Duration(0.0), Duration(0.0)))
    local_reduce_overhead: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.0), Duration(0.0))
    )
    inter_slice_overhead: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.15), Duration(0.03))
    )

    def ways_for(self, elem_bits: int) -> int:
        """Returns per-slice SIMD lane count for element bit-width `elem_bits`."""
        return self.fp_ways if elem_bits >= 32 else self.ways

    @staticmethod
    def period(run: int, misses: int = 0) -> int:
        hit = {1: 20, 2: 26, 3: 32}.get(run, 8 * run + 4)
        return max(hit, 8 * run + 6 * misses)

    def cycles(
        self, packets: int, run: int, registers: tuple[range, ...], scratch: int | None
    ) -> int:
        active = tuple(lines for lines in registers if lines)
        if not active:
            return packets // run * self.period(run)
        cache = self.register_cache_lines
        tags: dict[int, int] = {}
        kept = {(scratch + i) % cache for i in range(run)} if scratch is not None else set[int]()
        total = all_misses = 0
        for start in range(0, packets, run):
            misses = 0
            conflicts: set[int] = set()
            for lines in active:
                for i in range(start, start + run):
                    line = lines[i % len(lines)]
                    index = line % cache
                    misses += tags.get(index) != line
                    tags[index] = line
                    if index in kept:
                        conflicts.add(index)
            all_misses += misses
            if conflicts:
                total += 30 if run == 1 else 8 * run + 20 * len(conflicts) + 8
                for index in conflicts:
                    del tags[index]
            else:
                total += self.period(run, misses)
        if len({line for lines in active for line in lines}) > cache:
            total = max(total, round(all_misses * self.register_overflow_cycles))
        return total

    def overflow(self, packets: int, registers: tuple[range, ...]) -> int:
        cache = self.register_cache_lines
        active = tuple(lines for lines in registers if lines)
        if not active or len({line for lines in active for line in lines}) <= cache:
            return 0
        tags: dict[int, int] = {}
        misses = 0
        for i in range(packets):
            for lines in active:
                line = lines[i % len(lines)]
                index = line % cache
                misses += tags.get(index) != line
                tags[index] = line
        return round(misses * self.register_overflow_cycles)


@dataclass(frozen=True, slots=True)
class Te:
    """Transpose engine throughput, fill overhead, and input-row cap by element bit-width."""

    bytes_per_cycle: int = 8
    narrow_rows: int = 8
    wide_rows: int = 2
    fill_overhead: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.131), Duration(0.01))
    )
    commit_overhead: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.5), Duration(0.05))
    )

    def max_rows(self, elem_bits: int) -> int:
        """Returns input-row cap for one transpose pass at element bit-width `elem_bits`."""
        return self.narrow_rows if elem_bits <= 8 else self.wide_rows


@dataclass(frozen=True, slots=True)
class Sram:
    """Per-slice physical on-chip memory capacities and aggregate port bandwidth."""

    dm: int = 512 * 1024
    trf: int = 64 * 1024
    vrf: int = 8 * 1024
    vrf_cache: int = 1024
    page: int = 32 * 1024
    slice_bw_bytes_per_cycle: int = 32
    banks: int = 16
    bank_bytes: int = 8
    main_fetch: int = 16
    sub_fetch: int = 4
    sub_commit_bytes_per_cycle: int = 8

    @property
    def vrf_usable(self) -> int:
        return max(0, self.vrf - self.vrf_cache)


class MemoryContention(StrEnum):
    """HBM bus contention state for concurrent DMA traffic."""

    UNCONTENDED = "Uncontended"
    CONTENDED = "Contended"


@dataclass(frozen=True, slots=True)
class Hbm:
    """Off-chip HBM3 subsystem; peak pin bandwidth derives from physical clock, width, refresh."""

    clock: float = 5.2e9
    bus_width: int = 256
    refresh_fraction: float = 0.05
    read_sector: int = 256
    write_sector: int = 256
    sequential: Rate = field(default_factory=lambda: Rate(1.24e12, 0.05))
    gather: Rate = field(default_factory=lambda: Rate(1.18e12, 0.05))
    read_write: Rate = field(default_factory=lambda: Rate(0.67e12, 0.05))
    gather_write: Rate = field(default_factory=lambda: Rate(0.42e12, 0.05))
    multicast_rate: Rate = field(default_factory=lambda: Rate(0.84e12, 0.10))
    unaligned_read_rate: Rate = field(default_factory=lambda: Rate(1.07e12, 0.05))
    sub256_read_rate: Rate = field(default_factory=lambda: Rate(450e9, 0.05))
    sub256_write_rate: Rate = field(default_factory=lambda: Rate(19e9, 0.05))
    double_padded_read_rate: Rate = field(default_factory=lambda: Rate(9.0e9, 0.05))
    strided_chunk_penalty: float = 4.8
    order_mismatch_read_rate: Rate = field(default_factory=lambda: Rate(30.0e9, 0.05))
    partial_burst_penalty: Overhead = field(
        default_factory=lambda: Overhead(Duration(17.5), Duration(2.0))
    )

    @property
    def peak(self) -> float:
        return self.clock * self.bus_width * (1.0 - self.refresh_fraction)


@dataclass(frozen=True, slots=True)
class Dma:
    """Tensor and PCIe DMA fixed overheads, wave factor, and verified tag/queue capacities."""

    launch: Overhead = field(default_factory=lambda: Overhead(Duration(0.9), Duration(0.1)))
    sync: Overhead = field(default_factory=lambda: Overhead(Duration(1.2), Duration(0.1)))
    gather_base: Overhead = field(default_factory=lambda: Overhead(Duration(1.4), Duration(0.1)))
    gather_per_req: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.00215), Duration(0.00015))
    )
    gather_per_list: Overhead = Overhead(Duration(0.9), Duration(0.1))
    gather_list_entry: Overhead = Overhead(Duration(0.022), Duration(0.002))
    fifo_depth: int = 4
    pdma_small_swap_threshold: int = 1_363_149
    pdma_small_swap_bw: Rate = field(default_factory=lambda: Rate(5.7e9, 0.05))
    pdma_hop_overhead_us: Overhead = field(
        default_factory=lambda: Overhead(Duration(37.5), Duration(3.0))
    )
    tdma_peer_bw: Rate = field(default_factory=lambda: Rate(36.6e9, 0.05))
    tdma_peer_small_burst_floor: Overhead = field(
        default_factory=lambda: Overhead(Duration(12.0), Duration(1.0))
    )


@dataclass(frozen=True, slots=True)
class Switch:
    """Intra-cluster on-chip switch fabric."""

    rate: Rate = field(default_factory=lambda: Rate(0.81e12, 0.05))
    packet_bytes: int = 32
    cross_pe_remap_rate: Rate = field(default_factory=lambda: Rate(0.38e12, 0.05))
    fanout_rate: Rate = field(default_factory=lambda: Rate(192e9, 0.10))
    single_slice_fanout_rate: Rate = field(default_factory=lambda: Rate(70e9, 0.05))
    hop_latency: Overhead = field(
        default_factory=lambda: Overhead(Duration(0.00404), Duration(0.0005))
    )
