"""Multi-engine contention, Sub switch ring-hop, and HBM3 burst/multicast floor laws."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from ..machine.dma_laws import xcluster_bcast_us
from ..machine.spec import Machine
from .clock import SpanBuffers, StreamInterval

SUB_BCAST1_HOP_US: Final[float] = 0.06582
HBM3_BANK_GROUPS: Final[int] = 16
GATHER_DM_STRETCH: Final[float] = 0.14
SUB_MAIN_DM_STRETCH: Final[float] = 0.25
STOS_STOVRF_STRETCH: Final[float] = 9.73
MCAST_DM_CONTEND_TBPS: Final[float] = 1.60
MCAST_DM_MIN_BYTES: Final[int] = 16_777_216
MCAST_SMALL_MAX_BYTES: Final[int] = 1_024
MCAST_SLICE_SETUP_US: Final[float] = 0.019
INTER_HOP_US: Final[float] = 0.0085
INTER_PRUNE_HOPS: Final[int] = 256
WRITE_64B_SLICE_US: Final[float] = 0.022
WRITE_64B_MIN_SLICES: Final[int] = 128
READ_SUB64B_ROW_US: Final[float] = 0.16


@dataclass(frozen=True, slots=True)
class BurstFloor:
    """Per-step hardware transfer floors: small multicast, InterTranspose, 64B write, 32B read."""

    mcast_slices: int = 0
    inter_hops: int = 0
    write_run: int = 0
    write_slices: int = 0
    read_run: int = 0
    read_rows: int = 0
    pcie_slice_bytes: int = 0


def pcie_dma_contention(
    pcie_spans: Sequence[StreamInterval],
    dma_spans: Sequence[StreamInterval],
    us_per_mib: float,
) -> float:
    """Two-pointer O(P + D) PCIe/HBM overlap contention over disjoint engine streams."""
    if not pcie_spans or not dma_spans or us_per_mib <= 0.0:
        return 0.0
    cont, j, m = 0.0, 0, len(dma_spans)
    for p in pcie_spans:
        if (pdur := p.end_us - p.start_us) <= 0.0:
            continue
        while j < m and dma_spans[j].end_us <= p.start_us:
            j += 1
        ov, k = 0.0, j
        while k < m and dma_spans[k].start_us < p.end_us:
            d = dma_spans[k]
            if (delta := min(p.end_us, d.end_us) - max(p.start_us, d.start_us)) > 0.0:
                ov += delta
            k += 1
        if ov > 0.0:
            cont += us_per_mib * (p.nbytes / 1_048_576.0) * min(1.0, ov / pdur)
    return cont


def pair_overlap_penalty(
    lhs: Sequence[StreamInterval],
    rhs: Sequence[StreamInterval],
    penalty_us: float,
    *,
    match_trf_half: bool = False,
) -> float:
    if not lhs or not rhs or penalty_us <= 0.0:
        return 0.0
    total = 0.0
    for a in lhs:
        adur = a.end_us - a.start_us
        if adur <= 0.0:
            continue
        for b in rhs:
            bdur = b.end_us - b.start_us
            if bdur <= 0.0:
                continue
            if match_trf_half and not (
                a.trf_half == b.trf_half or a.trf_half == 2 or b.trf_half == 2
            ):
                continue
            ov = min(a.end_us, b.end_us) - max(a.start_us, b.start_us)
            if ov > 0.0:
                total += penalty_us * min(1.0, ov / min(adur, bdur))
    return total


def stovrf_stretch_us(
    sub_vrf: Sequence[StreamInterval],
    sram_xc: Sequence[StreamInterval],
    stretch_mult: float,
) -> float:
    """Price Sub StoVrf stretch when concurrent StoS DMA contends on the DM read port."""
    if not sub_vrf or not sram_xc or stretch_mult <= 0.0:
        return 0.0
    total = 0.0
    for sv in sub_vrf:
        sdur = sv.end_us - sv.start_us
        if sdur <= 0.0:
            continue
        ov = sum(
            max(0.0, min(sv.end_us, xs.end_us) - max(sv.start_us, xs.start_us)) for xs in sram_xc
        )
        if ov > 0.0:
            total += stretch_mult * min(ov, sdur)
    return total


def gather_dm_penalty(
    main_all: Sequence[StreamInterval],
    gather_dm: Sequence[StreamInterval],
    stretch: float,
) -> float:
    """Price DM-port read/write overlap stretch against concurrent Main execution."""
    if not main_all or not gather_dm or stretch <= 0.0:
        return 0.0
    total = 0.0
    for gs in gather_dm:
        ov = sum(
            max(0.0, min(ms.end_us, gs.end_us) - max(ms.start_us, gs.start_us)) for ms in main_all
        )
        if ov > 0.0:
            total += stretch * min(ov, gs.end_us - gs.start_us)
    return total


def mcast_dm_penalty(
    main_all: Sequence[StreamInterval],
    mcast_dm: Sequence[StreamInterval],
    tbps: float,
    min_bytes: int,
) -> float:
    """Price concurrent multicast DM-write port contention floor max(T_comp + B/BW, T_dma)."""
    if not main_all or not mcast_dm or tbps <= 0.0:
        return 0.0
    total = 0.0
    for ds in mcast_dm:
        ddur = ds.end_us - ds.start_us
        if ddur <= 0.0 or ds.nbytes < min_bytes:
            continue
        pen_full = ds.nbytes / (tbps * 1e6)
        for ms in main_all:
            ov = min(ms.end_us, ds.end_us) - max(ms.start_us, ds.start_us)
            if ov > 0.0:
                pen = pen_full * min(1.0, ov / ddur)
                extra = pen - max(0.0, ds.end_us - ms.end_us)
                if extra > 0.0:
                    total += extra
    return total


def sram_xc_penalty(
    main_all: Sequence[StreamInterval],
    sram_xc: Sequence[StreamInterval],
    stretch: Callable[[float, float], float],
) -> float:
    """Price Main-vs-cross-cluster SRAM DMA overlap contention via provided stretch model."""
    if not main_all or not sram_xc:
        return 0.0
    total = 0.0
    for ms in main_all:
        mdur = ms.end_us - ms.start_us
        for xs in sram_xc:
            ov = min(ms.end_us, xs.end_us) - max(ms.start_us, xs.start_us)
            if ov > 0.0:
                total += max(0.0, stretch(mdur, ov) - mdur)
    return total


def sub_bcast_us(hops: int, start_us: float, clock_ghz: float) -> float:
    """Price Sub Broadcast1 switch latency linearly in slice0 * slice1 ring hops."""
    if hops <= 0:
        return 0.0
    return (start_us + hops * SUB_BCAST1_HOP_US) * (2.0 / clock_ghz)


def scatter_bank_us(dur_us: float, unique_addrs: int, active_slices: int) -> float:
    """Stretch HBM3 scatter DMA when dummy/padding slices collide on too few addresses."""
    if dur_us <= 0.0 or active_slices <= 1 or unique_addrs <= 0:
        return dur_us
    eff = min(active_slices, HBM3_BANK_GROUPS)
    return dur_us if unique_addrs >= eff else dur_us * (eff / unique_addrs)


def small_mcast_us(nbytes: int, target_slices: int, clock_ghz: float) -> float:
    """Price small-payload (<=1 KB) HBM->DM TDMA multicast setup (~19 ns per target slice)."""
    if nbytes <= 0 or nbytes > MCAST_SMALL_MAX_BYTES or target_slices <= 0:
        return 0.0
    return target_slices * MCAST_SLICE_SETUP_US * (2.0 / clock_ghz)


def inter_hop_us(hops: int, clock_ghz: float) -> float:
    """Price Sub InterTranspose switch duration linearly in flits * slice0 (~8.5 ns/hop)."""
    if hops <= 0:
        return 0.0
    return hops * INTER_HOP_US * (2.0 / clock_ghz)


def prune_inter_repack(kept_bytes: int, flits: int, slice0: int) -> bool:
    """Prune InterTranspose output repacking when 256-B-multiple HBM beats high ring hops."""
    return kept_bytes >= 256 and kept_bytes % 256 == 0 and flits * slice0 >= INTER_PRUNE_HOPS


def write_64b_us(run_bytes: int, slices: int, stream_tbps: float) -> float:
    """Price sub-256B direct HBM3 write burst penalty (~0.022 us/slice at 64B, >=128 slices)."""
    if run_bytes <= 0 or run_bytes >= 256 or slices < WRITE_64B_MIN_SLICES:
        return 0.0
    return slices * WRITE_64B_SLICE_US * (64.0 / run_bytes) * (1.40 / stream_tbps)


def strided_read_us(run_bytes: int, rows: int, stream_tbps: float) -> float:
    """Price sub-64B strided HBM->DM read cliff (~0.16 us/row at 32B contiguous run)."""
    if run_bytes <= 0 or run_bytes >= 64 or rows <= 0:
        return 0.0
    return rows * READ_SUB64B_ROW_US * (32.0 / run_bytes) * (1.40 / stream_tbps)


def dma_burst_us(burst: BurstFloor | None, hbm_bytes: int, m: Machine) -> float:
    """Return active DMA transfer floor from small multicast, 64B write, and 32B read cliffs."""
    if burst is None:
        return 0.0
    return max(
        small_mcast_us(hbm_bytes, burst.mcast_slices, m.clock_ghz),
        write_64b_us(burst.write_run, burst.write_slices, m.stream_tbps),
        strided_read_us(burst.read_run, burst.read_rows, m.stream_tbps),
    )


def pcie_burst_us(burst: BurstFloor | None, pcie_bytes: int, m: Machine) -> float:
    """Price PCIe Broadcast<2> per-slice burst cliff (80B/slice ~10 GB/s vs >=320B ~38 GB/s)."""
    if burst is None or burst.pcie_slice_bytes <= 0 or pcie_bytes <= 0:
        return 0.0
    sc_p = m.pcie_upstream_gbps / 45.90
    if burst.pcie_slice_bytes < 320:
        return 2.4 + pcie_bytes / (10.0 * sc_p * 1_000.0)
    return 1.05 + pcie_bytes / (38.0 * sc_p * 1_000.0)


def sub_step_us(ring_hops: int, burst: BurstFloor | None, m: Machine) -> float:
    """Return active Sub switch duration floor from Broadcast1 and InterTranspose ring hops."""
    bc_u = sub_bcast_us(ring_hops, m.broadcast1_start_us, m.clock_ghz) if ring_hops > 0 else 0.0
    it_u = inter_hop_us(burst.inter_hops, m.clock_ghz) if burst is not None else 0.0
    return max(bc_u, it_u)


def grouped_jensen_us(main_groups: Sequence[float], hbm_groups: Sequence[float]) -> float:
    """Exact per-group floor sum_g max(Main_g, HBM_g) >= max(sum Main, sum HBM) on skewed loads."""
    return sum(
        max(max(0.0, float(mg)), max(0.0, float(hg)))
        for mg, hg in zip(main_groups, hbm_groups, strict=True)
    )


def sync_hoist_gain(p_taken: float, overlap_saved_us: float, sync_cost_us: float) -> float:
    """Net gain of hoisting a live cross-branch sync vs sinking it into the taken arm."""
    p = min(1.0, max(0.0, float(p_taken)))
    return p * max(0.0, float(overlap_saved_us)) - (1.0 - p) * max(0.0, float(sync_cost_us))


def xcluster_pcie_pen(
    pcie: Sequence[StreamInterval], sram_xc: Sequence[StreamInterval], m: Machine
) -> float:
    """Price cross-cluster slice-repartitioning DM copy serialized against Broadcast<2>."""
    tot = 0.0
    for xs in sram_xc:
        xd = xs.end_us - xs.start_us
        if xd <= 0.0 or xs.nbytes <= 0:
            continue
        ov = sum(max(0.0, min(xs.end_us, p.end_us) - max(xs.start_us, p.start_us)) for p in pcie)
        tot += xcluster_bcast_us(m, xs.nbytes) * min(1.0, ov / xd) if ov > 0.0 else 0.0
    return tot


def total_contention(
    sb: SpanBuffers, m: Machine, stretch: Callable[[float, float], float]
) -> float:
    """Aggregate PCIe, switch, TRF, StoVrf, cross-cluster DM, gather, Sub-DM, and mcast stretch."""
    cont = pcie_dma_contention(sb.pcie, sb.dma, m.pcie_hbm_contention_us_per_mib)
    cont += pair_overlap_penalty(sb.main_sw, sb.sub_sw, m.switch_ring_contention_us)
    cont += pair_overlap_penalty(
        sb.main_trf, sb.sub_trf, m.trf_write_contention_us, match_trf_half=True
    )
    cont += stovrf_stretch_us(sb.sub_vrf, sb.sram_xc, STOS_STOVRF_STRETCH)
    cont += sram_xc_penalty(sb.main_all, sb.sram_xc, stretch) + xcluster_pcie_pen(
        sb.pcie, sb.sram_xc, m
    )
    cont += gather_dm_penalty(sb.main_all, sb.gather_dm, GATHER_DM_STRETCH)
    cont += gather_dm_penalty(sb.main_all, sb.sub_dm, SUB_MAIN_DM_STRETCH)
    bw = MCAST_DM_CONTEND_TBPS * (m.stream_tbps / 1.40)
    return cont + mcast_dm_penalty(sb.main_all, sb.mcast_dm, bw, MCAST_DM_MIN_BYTES)
