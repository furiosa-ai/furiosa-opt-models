"""Four-way CEGIS counterexample classifier for edited @generated configs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir.program import Program, SsaError, StrEnum
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space.cuts import CutCandidate
from .emit import ParsedEdit
from .parse import parse_generated_rust


class RefinementVerdict(StrEnum):
    OVER_CONSTRAINED = "over_constrained"
    MISSING_COVERAGE = "missing_coverage"
    COST_MODEL_MISRANK = "cost_model_misrank"
    ALREADY_OPTIMAL = "already_optimal"


@dataclass(frozen=True, slots=True)
class Refinement:
    verdict: RefinementVerdict
    baseline_us: float
    edited_us: float | None
    changed_ops: tuple[str, ...]
    violated_guards: tuple[str, ...]
    missing_ops: tuple[str, ...]
    guidance: str


def edit_matches(e: ParsedEdit, c: CutCandidate) -> bool:
    return (
        e.candidate == c.name
        and e.tile_rows == c.tile_rows
        and e.buffering == c.buffering
        and e.sram_pages == c.sram_pages
        and abs(e.trf_kib - c.trf_kib) <= 0.05
        and abs(e.vrf_kib - c.vrf_kib) <= 0.05
    )


def synthetic_guards(e: ParsedEdit, m: Machine) -> list[str]:
    checks = (
        (e.tile_rows < 1, f"{e.op_name}: TILE_ROWS={e.tile_rows} < 1"),
        (not (1 <= e.buffering <= 4), f"{e.op_name}: BUFFERING={e.buffering} outside [1, 4]"),
        (
            not (0 <= e.sram_pages <= m.sram_pages),
            f"{e.op_name}: SRAM_PAGES={e.sram_pages} > {m.sram_pages}",
        ),
        (
            not (0.0 <= e.trf_kib <= m.trf_total_kib + 1e-6),
            f"{e.op_name}: TRF_KIB={e.trf_kib} > {m.trf_total_kib}",
        ),
        (
            not (0.0 <= e.vrf_kib <= m.vrf_kib + 1e-6),
            f"{e.op_name}: VRF_KIB={e.vrf_kib} > {m.vrf_kib}",
        ),
    )
    return [msg for bad, msg in checks if bad]


def classify_counterexample(
    program: Program,
    baseline_chosen: Mapping[str, str],
    edited_config_text: str,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    baseline_op_order: Sequence[str] | None = None,
    baseline_edge_bridges: Mapping[str, str] | None = None,
) -> Refinement:
    parsed = parse_generated_rust(edited_config_text)
    edits = parsed.edits
    known = {op.name for op in program.all_ops()}
    if unk := [e.op_name for e in edits if e.op_name not in known]:
        raise SsaError(f"edited config references unknown op(s): {', '.join(unk)}")
    for ch in parsed.chains:
        if unk_c := [nm for nm in ch.ops if nm not in known]:
            raise SsaError(f"chain {ch.mode!r} references unknown op(s): {', '.join(unk_c)}")
    base_res = replay_program_primal(
        program,
        baseline_chosen,
        domains,
        machine,
        op_order=baseline_op_order,
        edge_bridges=baseline_edge_bridges,
    )
    if base_res.timeline is None or base_res.errors:
        raise SsaError(f"baseline schedule is illegal: {'; '.join(base_res.errors)}")
    base_us = base_res.timeline.makespan_us
    by_op = {op: {c.name: c for c in cs} for op, cs in domains.items()}
    merged, changed, violated, missing = dict(baseline_chosen), [], [], []

    for edit in edits:
        base_c = by_op.get(edit.op_name, {}).get(baseline_chosen.get(edit.op_name, ""))
        cand = by_op.get(edit.op_name, {}).get(edit.candidate)
        if base_c is None or not edit_matches(edit, base_c):
            changed.append(edit.op_name)
        if cand is not None and edit_matches(edit, cand):
            merged[edit.op_name] = cand.name
        elif g := synthetic_guards(edit, machine):
            violated.extend(g)
        else:
            missing.append(
                f"{edit.op_name} ({edit.candidate}, r={edit.tile_rows}, b={edit.buffering})"
            )

    chg = tuple(changed)
    if violated:
        msg = "Relax or recalibrate the violated hardware capacity/liveness guard."
        return Refinement(
            RefinementVerdict.OVER_CONSTRAINED,
            base_us,
            None,
            chg,
            tuple(violated),
            tuple(missing),
            msg,
        )
    if missing:
        msg = "Extend the candidate generator to emit the missing cut/tiling family."
        return Refinement(
            RefinementVerdict.MISSING_COVERAGE, base_us, None, chg, (), tuple(missing), msg
        )
    ed_order = parsed.op_order if parsed.op_order is not None else baseline_op_order
    raw_edges = parsed.edge_bridges or baseline_edge_bridges
    if raw_edges and changed:
        chg_set = set(changed)
        ed_edges: Mapping[str, str] | None = {
            ek: md
            for ek, md in raw_edges.items()
            if ek.rsplit(":", 1)[0] not in chg_set
            or (baseline_edge_bridges is not None and baseline_edge_bridges.get(ek) != md)
        }
    else:
        ed_edges = raw_edges
    edit_res = replay_program_primal(
        program, merged, domains, machine, op_order=ed_order, edge_bridges=ed_edges
    )
    if edit_res.timeline is None or edit_res.errors:
        msg = "Edited schedule violates a whole-program SRAM/fetch/carry guard."
        return Refinement(
            RefinementVerdict.OVER_CONSTRAINED, base_us, None, chg, tuple(edit_res.errors), (), msg
        )
    eu = edit_res.timeline.makespan_us
    if eu <= base_us + 1e-4:
        msg = "Edited schedule matches or improves modeled latency; retain or adopt it."
        return Refinement(RefinementVerdict.ALREADY_OPTIMAL, base_us, eu, chg, (), (), msg)
    msg = (
        f"Edited schedule is legal and in-domain but modeled {eu:.2f} us > baseline "
        f"{base_us:.2f} us; recalibrate the differing engine law against silicon."
    )
    return Refinement(RefinementVerdict.COST_MODEL_MISRANK, base_us, eu, chg, (), (), msg)
