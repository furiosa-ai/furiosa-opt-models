"""Multi-engine overlap event timeline, m12 contention, and peak SRAM liveness."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..ir.program import Engine, FrozenMapping
from ..machine.spec import Machine
from .clock import ZERO_CLOCK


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


@dataclass(frozen=True, slots=True)
class StreamInterval:
    start_us: float
    end_us: float
    nbytes: int = 0


@dataclass(frozen=True, slots=True)
class TimelineResult:
    makespan_us: float
    engine_busy_us: FrozenMapping[str, float]
    contention_us: float
    peak_sram_pages: int
    step_start_us: tuple[float, ...]
    step_end_us: tuple[float, ...]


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
    for i, st in enumerate(steps):
        ready = max(free.at(st.engine), prev_issue) if in_order else free.at(st.engine)
        for dep in st.deps:
            if 0 <= dep < i and ends[dep] > ready:
                ready = ends[dep]
        dur = max(0.0, st.us)
        end = ready + dur
        starts[i], ends[i] = ready, end
        free, busy = free.with_engine(st.engine, end), busy.add(st.engine, dur)
        if in_order:
            prev_issue = ready
        if st.engine == Engine.DMA and dur > 0.0 and st.hbm_bytes > 0:
            dma_spans.append(StreamInterval(ready, end, st.hbm_bytes))
        elif st.engine == Engine.COLLECTIVE and dur > 0.0 and st.pcie_bytes > 0:
            pcie_spans.append(StreamInterval(ready, end, st.pcie_bytes))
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
