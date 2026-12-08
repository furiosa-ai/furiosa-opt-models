"""Multi-engine overlap event timeline, m12 contention, and peak SRAM liveness."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..ir.program import Engine, FrozenMapping
from ..machine.spec import Machine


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
class TimelineResult:
    makespan_us: float
    engine_busy_us: FrozenMapping[str, float]
    contention_us: float
    peak_sram_pages: int
    step_start_us: tuple[float, ...]
    step_end_us: tuple[float, ...]


def simulate_timeline(
    steps: Sequence[TimelineStep],
    machine: Machine,
    *,
    in_order: bool = False,
) -> TimelineResult:
    """Evaluate multi-engine overlap makespan with m12 PCIe/HBM bandwidth contention."""
    n = len(steps)
    if n == 0:
        return TimelineResult(0.0, FrozenMapping({e.value: 0.0 for e in Engine}), 0.0, 0, (), ())

    starts = [0.0] * n
    ends = [0.0] * n
    engine_free: dict[Engine, float] = {e: 0.0 for e in Engine}
    engine_busy: dict[str, float] = {e.value: 0.0 for e in Engine}
    dma_intervals: list[tuple[float, float]] = []
    pcie_intervals: list[tuple[float, float, int]] = []
    prev_issue = 0.0

    for i, step in enumerate(steps):
        ready = engine_free[step.engine]
        if in_order and prev_issue > ready:
            ready = prev_issue
        for d in step.deps:
            if 0 <= d < i and ends[d] > ready:
                ready = ends[d]
        dur = max(0.0, step.us)
        end = ready + dur
        starts[i] = ready
        ends[i] = end
        engine_free[step.engine] = end
        engine_busy[step.engine.value] += dur
        if in_order:
            prev_issue = ready
        if step.engine == Engine.DMA and dur > 0.0 and step.hbm_bytes > 0:
            dma_intervals.append((ready, end))
        elif step.engine == Engine.COLLECTIVE and dur > 0.0 and step.pcie_bytes > 0:
            pcie_intervals.append((ready, end, step.pcie_bytes))

    # m12 contention law: concurrent PCIe and HBM DMA streams contend on the HBM controller.
    contention_us = 0.0
    if dma_intervals and pcie_intervals and machine.pcie_hbm_contention_us_per_mib > 0.0:
        for ps, pe, pbytes in pcie_intervals:
            pdur = pe - ps
            if pdur <= 0.0:
                continue
            ov = 0.0
            for ds, de in dma_intervals:
                lo = ps if ps > ds else ds
                hi = pe if pe < de else de
                if hi > lo:
                    ov += hi - lo
            frac = min(1.0, ov / pdur)
            if frac > 0.0:
                contention_us += (
                    machine.pcie_hbm_contention_us_per_mib * (pbytes / 1_048_576.0) * frac
                )

    base_makespan = max(ends)
    peak_sram = max((s.sram_pages for s in steps), default=0)
    return TimelineResult(
        base_makespan + contention_us,
        FrozenMapping(engine_busy),
        contention_us,
        peak_sram,
        tuple(starts),
        tuple(ends),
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
    """Compute exact peak live SRAM pages across a DAG plus optional Window cross-stage overlap."""
    n = len(op_working_pages)
    if n == 0:
        return 0
    ext_out = set(external_outputs)
    last_use: dict[int, int] = {}
    for i, ins in enumerate(op_inputs):
        for vid in ins:
            last_use[vid] = i
    for vid in ext_out:
        last_use[vid] = n

    live: set[int] = set()
    # External DM inputs are live before op 0.
    produced = {vid for outs in op_outputs for vid in outs}
    for ins in op_inputs:
        for vid in ins:
            if vid not in produced and tensor_pages.get(vid, 0) > 0:
                live.add(vid)

    per_op_live: list[set[int]] = []
    peak = sum(tensor_pages.get(v, 0) for v in live)
    for i in range(n):
        for vid in op_outputs[i]:
            if tensor_pages.get(vid, 0) > 0:
                live.add(vid)
        snap = set(live)
        per_op_live.append(snap)
        cur = op_working_pages[i] + sum(tensor_pages.get(v, 0) for v in snap)
        if cur > peak:
            peak = cur
        for vid in list(live):
            if last_use.get(vid, -1) <= i and vid not in ext_out:
                live.discard(vid)

    # Window cross-stage liveness (L>=2 pro|body): union live buffers across overlapped stages.
    for a, b in cross_stage_pairs:
        if 0 <= a < n and 0 <= b < n:
            union_live = per_op_live[a] | per_op_live[b]
            overlap_pages = (
                op_working_pages[a]
                + op_working_pages[b]
                + sum(tensor_pages.get(v, 0) for v in union_live)
            )
            if overlap_pages > peak:
                peak = overlap_pages
    return peak
