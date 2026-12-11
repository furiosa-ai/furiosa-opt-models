"""Multi-engine overlap event timeline, DMA/link contention, and peak SRAM liveness."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

from ..ir.program import Engine, FrozenMapping
from ..machine.redistribute_laws import sram_to_sram_main_contention_us
from ..machine.spec import Machine
from .clock import ZERO_CLOCK

PCIE_UNIDIR_4CHIP_GBPS: Final[float] = 34.0
PCIE_UNIDIR_SETUP_US: Final[float] = 5.0


class FifoShare(StrEnum):
    NONE = "none"
    TDMA_SHARED = "tdma_shared"


class BarrierKind(StrEnum):
    NONE = "none"
    GATHER_DRAIN = "gather_drain"


class DmPortMode(StrEnum):
    NONE = "none"
    SRAM_XCLUSTER = "sram_xcluster"


class PcieFloorMode(StrEnum):
    NONE = "none"
    UNIDIR_4CHIP = "unidir_4chip"


@dataclass(frozen=True, slots=True)
class TimelineStep:
    name: str
    engine: Engine
    us: float
    deps: tuple[int, ...] = ()
    pcie_bytes: int = 0
    hbm_bytes: int = 0
    sram_pages: int = 0
    op_index: int = -1
    switch_active: bool = False
    trf_half: int = -1
    fifo_share: FifoShare = FifoShare.NONE
    barrier: BarrierKind = BarrierKind.NONE
    dm_port: DmPortMode = DmPortMode.NONE
    pcie_floor: PcieFloorMode = PcieFloorMode.NONE


@dataclass(frozen=True, slots=True)
class StreamInterval:
    start_us: float
    end_us: float
    nbytes: int = 0
    trf_half: int = -1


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


@dataclass(frozen=True, slots=True)
class TimelineResult:
    makespan_us: float
    engine_busy_us: FrozenMapping[str, float]
    contention_us: float
    peak_sram_pages: int
    step_start_us: tuple[float, ...]
    step_end_us: tuple[float, ...]


def step_fifo(st: TimelineStep) -> FifoShare:
    if st.fifo_share != FifoShare.NONE:
        return st.fifo_share
    low = st.name.lower()
    if st.engine == Engine.COLLECTIVE and any(
        tok in low for tok in ("chip_shuffle", "tdma_shuffle", "tdma_dm")
    ):
        return FifoShare.TDMA_SHARED
    return FifoShare.NONE


def step_dm_port(st: TimelineStep) -> DmPortMode:
    if st.dm_port != DmPortMode.NONE:
        return st.dm_port
    if st.engine == Engine.DMA and "dm_slice_repack" in st.name.lower():
        return DmPortMode.SRAM_XCLUSTER
    return DmPortMode.NONE


def simulate_timeline(
    steps: Sequence[TimelineStep], machine: Machine, *, in_order: bool = False
) -> TimelineResult:
    n = len(steps)
    if n == 0:
        return TimelineResult(0.0, ZERO_CLOCK.to_mapping(), 0.0, 0, (), ())
    starts, ends = [0.0] * n, [0.0] * n
    free, busy, prev_issue = ZERO_CLOCK, ZERO_CLOCK, 0.0
    dma_spans: list[StreamInterval] = []
    pcie_spans: list[StreamInterval] = []
    main_sw: list[StreamInterval] = []
    sub_sw: list[StreamInterval] = []
    main_trf: list[StreamInterval] = []
    sub_trf: list[StreamInterval] = []
    main_all: list[StreamInterval] = []
    sram_xc: list[StreamInterval] = []
    for i, st in enumerate(steps):
        fifo = step_fifo(st)
        ready = max(free.at(st.engine), prev_issue) if in_order else free.at(st.engine)
        match fifo:
            case FifoShare.NONE:
                pass
            case FifoShare.TDMA_SHARED:
                ready = max(ready, free.at(Engine.DMA), free.at(Engine.COLLECTIVE))
            case unreachable:
                assert_never(unreachable)
        if in_order:
            match st.barrier:
                case BarrierKind.NONE:
                    pass
                case BarrierKind.GATHER_DRAIN:
                    ready = max(ready, free.at(Engine.DMA), free.at(Engine.MAIN))
                case unreachable:
                    assert_never(unreachable)
        for dep in st.deps:
            if 0 <= dep < i and ends[dep] > ready:
                ready = ends[dep]
        dur = max(0.0, st.us)
        if st.engine == Engine.COLLECTIVE and st.pcie_bytes > 0:
            match st.pcie_floor:
                case PcieFloorMode.NONE:
                    pass
                case PcieFloorMode.UNIDIR_4CHIP:
                    bw_gbps = PCIE_UNIDIR_4CHIP_GBPS * (machine.pcie_upstream_gbps / 45.90)
                    dur = max(dur, PCIE_UNIDIR_SETUP_US + st.pcie_bytes / (bw_gbps * 1_000.0))
                case unreachable:
                    assert_never(unreachable)
        end = ready + dur
        starts[i], ends[i] = ready, end
        free, busy = free.with_engine(st.engine, end), busy.add(st.engine, dur)
        match fifo:
            case FifoShare.NONE:
                pass
            case FifoShare.TDMA_SHARED:
                free = free.with_engine(Engine.DMA, end).with_engine(Engine.COLLECTIVE, end)
            case unreachable:
                assert_never(unreachable)
        if in_order:
            prev_issue = ready
        if dur <= 0.0:
            continue
        if st.engine == Engine.DMA:
            if st.hbm_bytes > 0:
                dma_spans.append(StreamInterval(ready, end, st.hbm_bytes))
            match step_dm_port(st):
                case DmPortMode.NONE:
                    pass
                case DmPortMode.SRAM_XCLUSTER:
                    sram_xc.append(StreamInterval(ready, end))
                case unreachable:
                    assert_never(unreachable)
        elif st.engine == Engine.COLLECTIVE and st.pcie_bytes > 0:
            pcie_spans.append(StreamInterval(ready, end, st.pcie_bytes))
        elif st.engine == Engine.MAIN:
            main_all.append(StreamInterval(ready, end))
            if st.switch_active:
                main_sw.append(StreamInterval(ready, end))
            if st.trf_half >= 0:
                main_trf.append(StreamInterval(ready, end, 0, st.trf_half))
        elif st.engine == Engine.SUB:
            if st.switch_active:
                sub_sw.append(StreamInterval(ready, end))
            if st.trf_half >= 0:
                sub_trf.append(StreamInterval(ready, end, 0, st.trf_half))
    cont = 0.0
    if dma_spans and pcie_spans and machine.pcie_hbm_contention_us_per_mib > 0.0:
        for p in pcie_spans:
            if (pdur := p.end_us - p.start_us) <= 0.0:
                continue
            ov = sum(
                max(0.0, min(p.end_us, d.end_us) - max(p.start_us, d.start_us)) for d in dma_spans
            )
            if ov > 0.0:
                cont += (
                    machine.pcie_hbm_contention_us_per_mib
                    * (p.nbytes / 1_048_576.0)
                    * min(1.0, ov / pdur)
                )
    cont += pair_overlap_penalty(main_sw, sub_sw, machine.switch_ring_contention_us)
    cont += pair_overlap_penalty(
        main_trf, sub_trf, machine.trf_write_contention_us, match_trf_half=True
    )
    if main_all and sram_xc:
        for ms in main_all:
            for xs in sram_xc:
                ov = min(ms.end_us, xs.end_us) - max(ms.start_us, xs.start_us)
                if ov > 0.0:
                    sc = sram_to_sram_main_contention_us(machine, ms.end_us - ms.start_us, ov)
                    cont += max(0.0, sc.stretched_main_us - (ms.end_us - ms.start_us))
    peak_sram = max((s.sram_pages for s in steps), default=0)
    return TimelineResult(
        max(ends) + cont, busy.to_mapping(), cont, peak_sram, tuple(starts), tuple(ends)
    )


def peak_sram_liveness(
    op_working_pages: Sequence[int],
    op_inputs: Sequence[tuple[int, ...]],
    op_outputs: Sequence[tuple[int, ...]],
    tensor_pages: Mapping[int, int],
    *,
    external_outputs: Iterable[int] = (),
    cross_stage_pairs: Sequence[tuple[int, int]] = (),
) -> int:
    n = len(op_working_pages)
    if n == 0:
        return 0
    ext_out = set(external_outputs)
    last_use = {v: i for i, ins in enumerate(op_inputs) for v in ins}
    for v in ext_out:
        last_use[v] = n
    produced = {v for outs in op_outputs for v in outs}
    live = {v for ins in op_inputs for v in ins if v not in produced and tensor_pages.get(v, 0) > 0}
    snaps: list[set[int]] = []
    peak = sum(tensor_pages.get(v, 0) for v in live)
    for i in range(n):
        live.update(v for v in op_outputs[i] if tensor_pages.get(v, 0) > 0)
        snaps.append(set(live))
        peak = max(peak, op_working_pages[i] + sum(tensor_pages.get(v, 0) for v in live))
        live = {v for v in live if last_use.get(v, -1) > i or v in ext_out}
    for a, b in cross_stage_pairs:
        if 0 <= a < n and 0 <= b < n:
            u = snaps[a] | snaps[b]
            peak = max(
                peak,
                op_working_pages[a] + op_working_pages[b] + sum(tensor_pages.get(v, 0) for v in u),
            )
    return peak
