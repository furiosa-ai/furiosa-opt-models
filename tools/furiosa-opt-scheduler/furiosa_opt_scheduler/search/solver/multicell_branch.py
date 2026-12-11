"""Hardware-constraint evidence and §2a leaf-branch gating for multicell splits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ...ir.program import Engine, FrozenMapping, Program, Space
from ...machine.spec import Machine
from ..space.cuts import CutCandidate, infer_rows


class HardwareConstraint(StrEnum):
    SRAM = "SRAM"
    TRF = "TRF"
    PCIE = "PCIe"
    COLLECT_FLIT = "collect-flit"
    COMPUTE_DMA = "compute-dma"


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
        if (c_lo.trf_kib > 0.0 or c_hi.trf_kib > 0.0) and (
            c_lo.trf_kib != c_hi.trf_kib
            or c_lo.tile_rows != c_hi.tile_rows
            or c_lo.buffering != c_hi.buffering
            or c_lo.name[:4] != c_hi.name[:4]
        ):
            return HardwareConstraint.TRF
    if any(c_lo.sram_pages != c_hi.sram_pages for c_lo, c_hi in pairs):
        return HardwareConstraint.SRAM
    return HardwareConstraint.COMPUTE_DMA
