"""Multi-engine overlap event timeline, DMA/link contention, and peak SRAM liveness."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

from ..ir.program import Engine, FrozenMapping
from ..machine.redistribute_laws import sram_to_sram_main_contention_us
from ..machine.spec import Machine
from .clock import ZERO_CLOCK, SpanBuffers, StreamInterval as StreamInterval
from .contention import (
    BurstFloor as BurstFloor,
    dma_burst_us,
    pair_overlap_penalty as pair_overlap_penalty,
    scatter_bank_us,
    sub_step_us,
    total_contention,
)

PCIE_UNIDIR_4CHIP_GBPS: Final[float] = 34.0
PCIE_UNIDIR_SETUP_US: Final[float] = 5.0
SRAM_WRITE_TBPS: Final[float] = 1.22
SUB_VRF_SYNC_US: Final[float] = 2.25
IF_DRAINED_BARRIER_US: Final[float] = 11.0


class FifoShare(StrEnum):
    NONE = "none"
    TDMA_SHARED = "tdma_shared"
    PCIE_DMA_QUEUE = "pcie_dma_queue"


class BarrierKind(StrEnum):
    NONE = "none"
    GATHER_DRAIN = "gather_drain"
    MULTICHIP_ACQUIRE = "multichip_acquire"
    MULTICHIP_TDMA_LOCK = "multichip_tdma_lock"
    SUB_VRF_SYNC = "sub_vrf_sync"
    IF_DRAINED = "if_drained"


class DmPortMode(StrEnum):
    NONE = "none"
    SRAM_XCLUSTER = "sram_xcluster"
    GATHER_DM_CONTEND = "gather_dm_contend"
    STOS_STOVRF_CONTEND = "stos_stovrf_contend"
    MCAST_DM_CONTEND = "mcast_dm_contend"
    SCATTER_BANK_COLLIDE = "scatter_bank_collide"
    SUB_MAIN_DM_READ = "sub_main_dm_read"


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
    sram_write_bytes: int = 0
    ring_hops: int = 0
    burst: BurstFloor | None = None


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
    free, busy, prev_issue, mc_fence = ZERO_CLOCK, ZERO_CLOCK, 0.0, 0.0
    sb = SpanBuffers()
    for i, st in enumerate(steps):
        fifo = step_fifo(st)
        ready = max(free.at(st.engine), prev_issue) if in_order else free.at(st.engine)
        if mc_fence > ready and st.engine in (Engine.MAIN, Engine.SUB, Engine.DMA):
            ready = mc_fence
        match fifo:
            case FifoShare.NONE:
                pass
            case FifoShare.TDMA_SHARED | FifoShare.PCIE_DMA_QUEUE:
                ready = max(ready, free.at(Engine.DMA), free.at(Engine.COLLECTIVE))
            case unreachable:
                assert_never(unreachable)
        sync_tax = 0.0
        match st.barrier:
            case BarrierKind.NONE:
                pass
            case BarrierKind.GATHER_DRAIN:
                if in_order:
                    ready = max(ready, free.at(Engine.DMA), free.at(Engine.MAIN))
            case BarrierKind.MULTICHIP_ACQUIRE:
                ready = max(ready, free.at(Engine.COLLECTIVE))
            case BarrierKind.MULTICHIP_TDMA_LOCK:
                ready = max(ready, free.at(Engine.DMA), free.at(Engine.MAIN), free.at(Engine.SUB))
            case BarrierKind.SUB_VRF_SYNC:
                ready = max(ready, free.at(Engine.MAIN), free.at(Engine.SUB))
                sync_tax = SUB_VRF_SYNC_US * (2.0 / machine.clock_ghz)
            case BarrierKind.IF_DRAINED:
                sync_tax = IF_DRAINED_BARRIER_US * (2.0 / machine.clock_ghz)
            case unreachable:
                assert_never(unreachable)
        for dep in st.deps:
            if 0 <= dep < i and ends[dep] > ready:
                ready = ends[dep]
        dur = max(0.0, st.us) + sync_tax
        if st.engine == Engine.DMA:
            sw_u = (
                st.sram_write_bytes / (SRAM_WRITE_TBPS * (machine.stream_tbps / 1.40) * 1e6)
                if st.sram_write_bytes > 0
                else 0.0
            )
            dur = max(dur, sw_u, dma_burst_us(st.burst, st.hbm_bytes, machine))
            if st.dm_port == DmPortMode.SCATTER_BANK_COLLIDE:
                dur = scatter_bank_us(dur, 1, machine.slices_per_chip)
        elif st.engine == Engine.SUB:
            dur = max(dur, sub_step_us(st.ring_hops, st.burst, machine))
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
        if st.barrier in (BarrierKind.MULTICHIP_ACQUIRE, BarrierKind.MULTICHIP_TDMA_LOCK):
            mc_fence = max(mc_fence, end)
        match fifo:
            case FifoShare.NONE:
                pass
            case FifoShare.TDMA_SHARED | FifoShare.PCIE_DMA_QUEUE:
                free = free.with_engine(Engine.DMA, end).with_engine(Engine.COLLECTIVE, end)
            case unreachable:
                assert_never(unreachable)
        if in_order:
            prev_issue = ready
        if dur <= 0.0:
            continue
        if st.engine == Engine.DMA:
            if st.hbm_bytes > 0:
                sb.dma.append(StreamInterval(ready, end, st.hbm_bytes))
            match step_dm_port(st):
                case (
                    DmPortMode.NONE | DmPortMode.SCATTER_BANK_COLLIDE | DmPortMode.SUB_MAIN_DM_READ
                ):
                    pass
                case DmPortMode.SRAM_XCLUSTER | DmPortMode.STOS_STOVRF_CONTEND:
                    sb.sram_xc.append(StreamInterval(ready, end))
                case DmPortMode.GATHER_DM_CONTEND:
                    sb.gather_dm.append(StreamInterval(ready, end))
                case DmPortMode.MCAST_DM_CONTEND:
                    sb.mcast_dm.append(
                        StreamInterval(ready, end, st.sram_write_bytes or st.hbm_bytes)
                    )
                case unreachable:
                    assert_never(unreachable)
        elif st.engine == Engine.COLLECTIVE and st.pcie_bytes > 0:
            sb.pcie.append(StreamInterval(ready, end, st.pcie_bytes))
        elif st.engine == Engine.MAIN:
            sb.main_all.append(StreamInterval(ready, end))
            if st.switch_active:
                sb.main_sw.append(StreamInterval(ready, end))
            if st.trf_half >= 0:
                sb.main_trf.append(StreamInterval(ready, end, 0, st.trf_half))
        elif st.engine == Engine.SUB:
            if st.switch_active:
                sb.sub_sw.append(StreamInterval(ready, end))
            if st.trf_half >= 0:
                sb.sub_trf.append(StreamInterval(ready, end, 0, st.trf_half))
            if st.dm_port == DmPortMode.STOS_STOVRF_CONTEND or "stovrf" in st.name.lower():
                sb.sub_vrf.append(StreamInterval(ready, end))
            if st.dm_port == DmPortMode.SUB_MAIN_DM_READ:
                sb.sub_dm.append(StreamInterval(ready, end))
    cont = total_contention(
        sb, machine, lambda d, ov: sram_to_sram_main_contention_us(machine, d, ov).stretched_main_us
    )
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
    external_inputs: Iterable[int] | None = None,
) -> int:
    n = len(op_working_pages)
    if n == 0:
        return 0
    ext_out = set(external_outputs)
    ext_in = set(external_inputs) if external_inputs is not None else None
    last_use = {v: i for i, ins in enumerate(op_inputs) for v in ins}
    for v in ext_out:
        last_use[v] = n
    produced = {v for outs in op_outputs for v in outs}
    live = {
        v
        for ins in op_inputs
        for v in ins
        if v not in produced and tensor_pages.get(v, 0) > 0 and (ext_in is None or v in ext_in)
    }
    snaps: list[set[int]] = []
    peak = sum(tensor_pages.get(v, 0) for v in live)
    for i in range(n):
        if ext_in is not None:
            live.update(v for v in op_inputs[i] if v not in produced and tensor_pages.get(v, 0) > 0)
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
