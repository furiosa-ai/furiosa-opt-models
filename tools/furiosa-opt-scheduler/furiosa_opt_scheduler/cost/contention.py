"""Multi-engine contention, Sub Broadcast1 ring-hop, and HBM3 scatter bank collision laws."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

from ..machine.spec import Machine
from .clock import SpanBuffers, StreamInterval

SUB_BCAST1_HOP_US: Final[float] = 0.06582
HBM3_BANK_GROUPS: Final[int] = 16
GATHER_DM_STRETCH: Final[float] = 0.14
SUB_MAIN_DM_STRETCH: Final[float] = 0.25
STOS_STOVRF_STRETCH: Final[float] = 9.73
MCAST_DM_CONTEND_TBPS: Final[float] = 1.60
MCAST_DM_MIN_BYTES: Final[int] = 16_777_216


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
    cont += sram_xc_penalty(sb.main_all, sb.sram_xc, stretch)
    cont += gather_dm_penalty(sb.main_all, sb.gather_dm, GATHER_DM_STRETCH)
    cont += gather_dm_penalty(sb.main_all, sb.sub_dm, SUB_MAIN_DM_STRETCH)
    return cont + mcast_dm_penalty(
        sb.main_all, sb.mcast_dm, MCAST_DM_CONTEND_TBPS * (m.stream_tbps / 1.40), MCAST_DM_MIN_BYTES
    )
