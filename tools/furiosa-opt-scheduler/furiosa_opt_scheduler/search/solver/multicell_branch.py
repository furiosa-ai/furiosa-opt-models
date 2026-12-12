"""Hardware-constraint evidence and §2a leaf-branch gating for multicell splits."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple, Protocol

from ...ir.program import Engine, FrozenMapping, Program, Space
from ...machine.spec import Machine
from ..space.cuts import CutCandidate, infer_rows


class HardwareConstraint(StrEnum):
    SRAM = "SRAM"
    TRF = "TRF"
    PCIE = "PCIe"
    COLLECT_FLIT = "collect-flit"
    COMPUTE_DMA = "compute-dma"
    SLICE_UTIL = "slice-util"


@dataclass(frozen=True, slots=True)
class BranchEvidence:
    constraint: HardwareConstraint
    single_ub_us: float
    two_regime_ub_us: float
    drain_penalty_us: float
    net_gain_us: float
    low_regime_ub_us: float
    high_regime_ub_us: float
    low_regime_cells: Sequence[str]
    high_regime_cells: Sequence[str]


@dataclass(frozen=True, slots=True)
class LeafBranchSpec:
    threshold_rows: int
    cond: str
    diff_ops: Sequence[str]
    low_policy: FrozenMapping[str, str]
    high_policy: FrozenMapping[str, str]
    evidence: BranchEvidence


def cell_rows(cell: Program) -> int:
    for op in cell.all_ops():
        raw = op.attrs.get("live_rows")
        if isinstance(raw, (int, float)) and int(raw) > 0:
            return int(raw)
    return infer_rows(cell.tensors.get(cell.inputs[0])) if cell.inputs else 0


def branch_spans(op_names: Sequence[str], diff_set: frozenset[str]) -> int:
    spans, inside = 0, False
    for nm in op_names:
        hit = nm in diff_set
        if hit and not inside:
            spans += 1
        inside = hit
    return spans


def branch_constraint(
    diff_ops: Sequence[str],
    lo_dom: Mapping[str, Sequence[CutCandidate]],
    hi_dom: Mapping[str, Sequence[CutCandidate]],
    lo_chosen: Mapping[str, str],
    hi_chosen: Mapping[str, str],
    machine: Machine,
    *,
    single_infeasible: bool,
) -> HardwareConstraint:
    if single_infeasible:
        return HardwareConstraint.SRAM
    pairs: list[list[CutCandidate]] = []
    for op in diff_ops:
        c_lo = next((c for c in lo_dom[op] if c.name == lo_chosen[op]), None)
        c_hi = next((c for c in hi_dom[op] if c.name == hi_chosen[op]), None)
        if c_lo is not None and c_hi is not None:
            pairs.append([c_lo, c_hi])
    for c_lo, c_hi in pairs:
        lo_sp = c_lo.out_cuts[0].space if c_lo.out_cuts else Space.DM
        hi_sp = c_hi.out_cuts[0].space if c_hi.out_cuts else Space.DM
        if lo_sp != hi_sp or max(c_lo.sram_pages, c_hi.sram_pages) >= machine.sram_pages // 2:
            if c_lo.sram_pages != c_hi.sram_pages or lo_sp != hi_sp:
                return HardwareConstraint.SRAM
    for c_lo, c_hi in pairs:
        steps = (*c_lo.steps, *c_hi.steps)
        if any(s.engine == Engine.COLLECTIVE or s.pcie_bytes > 0 for s in steps):
            lo_b = sum(s.pcie_bytes for s in c_lo.steps)
            if c_lo.topology != c_hi.topology or 0 < lo_b <= 256 * 1024:
                return HardwareConstraint.COLLECT_FLIT
            return HardwareConstraint.PCIE
    for c_lo, c_hi in pairs:
        lo_sl = c_lo.out_cuts[0].active_slices if c_lo.out_cuts else 0
        hi_sl = c_hi.out_cuts[0].active_slices if c_hi.out_cuts else 0
        if (
            lo_sl != hi_sl
            and c_lo.trf_kib == c_hi.trf_kib
            and c_lo.sram_pages == c_hi.sram_pages
            and max(c_lo.tile_rows, c_hi.tile_rows) < machine.tu_min_m_rows
        ):
            return HardwareConstraint.SLICE_UTIL
    for c_lo, c_hi in pairs:
        if c_lo.sram_pages != c_hi.sram_pages and c_lo.trf_kib == c_hi.trf_kib:
            return HardwareConstraint.SRAM
    for c_lo, c_hi in pairs:
        if (c_lo.trf_kib > 0.0 or c_hi.trf_kib > 0.0) and (
            c_lo.trf_kib != c_hi.trf_kib
            or c_lo.tile_rows != c_hi.tile_rows
            or c_lo.buffering != c_hi.buffering
            or c_lo.name[:4] != c_hi.name[:4]
        ):
            return HardwareConstraint.TRF
    if any(c_lo.sram_pages != c_hi.sram_pages for c_lo, c_hi in pairs):
        return HardwareConstraint.SRAM
    for c_lo, c_hi in pairs:
        lo_sl = c_lo.out_cuts[0].active_slices if c_lo.out_cuts else 0
        hi_sl = c_hi.out_cuts[0].active_slices if c_hi.out_cuts else 0
        if lo_sl != hi_sl:
            return HardwareConstraint.SLICE_UTIL
    return HardwareConstraint.COMPUTE_DMA


class RegimeSeg(Protocol):
    @property
    def policy_chosen(self) -> FrozenMapping[str, str]: ...
    @property
    def per_cell_chosen(self) -> FrozenMapping[str, FrozenMapping[str, str]]: ...
    @property
    def weighted_ub_us(self) -> float: ...
    @property
    def weighted_lb_us(self) -> float: ...
    @property
    def regimes(self) -> tuple[tuple[str, ...], ...]: ...


class RegimePlan(NamedTuple):
    eff_ub: float
    raw_ub: float
    total_lb: float
    starts: Sequence[int]
    segs: Sequence[RegimeSeg]
    branches: Sequence[LeafBranchSpec]


def run_regime_dp(
    order: Sequence[int],
    cells: Sequence[Program],
    domains_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]],
    op_names: Sequence[str],
    machine: Machine,
    w_total: float,
    drain_pen: float,
    max_regimes: int,
    solve_seg: Callable[[Sequence[int]], RegimeSeg | None],
) -> RegimePlan | None:
    """Exact 1D DP partitioning sorted live_rows cells into 1..=max_regimes §2a regimes."""
    n = len(order)
    limit = min(max_regimes, n)
    cache: dict[tuple[int, int], RegimeSeg | None] = {}

    def seg(a: int, b: int) -> RegimeSeg | None:
        key = (a, b)
        if key not in cache:
            cache[key] = solve_seg(order[a:b])
        return cache[key]

    dp: list[dict[int, RegimePlan]] = [{} for _ in range(limit + 1)]
    for b in range(1, n + 1):
        if (s := seg(0, b)) is not None:
            ub, lb = s.weighted_ub_us, s.weighted_lb_us
            dp[1][b] = RegimePlan(ub, ub, lb, (0,), (s,), ())

    for r in range(2, limit + 1):
        for b in range(r, n + 1):
            for k in range(r - 1, b):
                if (prev := dp[r - 1].get(k)) is None:
                    continue
                lo_rows = cell_rows(cells[order[k - 1]])
                hi_rows = cell_rows(cells[order[k]])
                if lo_rows >= hi_rows or (right := seg(k, b)) is None:
                    continue
                left = prev.segs[-1]
                lp, rp = left.policy_chosen, right.policy_chosen
                diff_ops = tuple(op for op in op_names if lp[op] != rp[op])
                spans = branch_spans(op_names, frozenset(diff_ops))
                if not diff_ops or spans > 1:
                    continue
                pen = w_total * drain_pen * spans
                merged = seg(prev.starts[-1], b)
                m_ub = merged.weighted_ub_us if merged is not None else float("inf")
                l_ub, r_ub = left.weighted_ub_us, right.weighted_ub_us
                local_raw = l_ub + r_ub
                net_gain = m_ub - (local_raw + pen)
                if net_gain <= 1e-6:
                    continue
                eff_ub = prev.eff_ub + r_ub + pen
                cur = dp[r].get(b)
                if cur is not None and eff_ub >= cur.eff_ub - 1e-6:
                    continue
                lo_c, hi_c = cells[order[k - 1]].name, cells[order[k]].name
                cstr = branch_constraint(
                    diff_ops,
                    domains_per_cell[order[k - 1]],
                    domains_per_cell[order[k]],
                    left.per_cell_chosen[lo_c],
                    right.per_cell_chosen[hi_c],
                    machine,
                    single_infeasible=merged is None,
                )
                ev = BranchEvidence(
                    cstr,
                    m_ub,
                    local_raw,
                    pen,
                    net_gain,
                    l_ub,
                    r_ub,
                    left.regimes[0],
                    right.regimes[0],
                )
                spec = LeafBranchSpec(lo_rows, f"live_rows <= {lo_rows}", diff_ops, lp, rp, ev)
                dp[r][b] = RegimePlan(
                    eff_ub,
                    prev.raw_ub + r_ub,
                    prev.total_lb + right.weighted_lb_us,
                    (*prev.starts, k),
                    (*prev.segs, right),
                    (*prev.branches, spec),
                )

    best: RegimePlan | None = None
    for r in range(1, limit + 1):
        if (cand := dp[r].get(n)) is not None:
            if best is None or cand.eff_ub < best.eff_ub - 1e-6:
                best = cand
    return best
