"""Four-way CEGIS counterexample classifier for edited @generated configs (S6 fix)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir.program import Program, SsaError, StrEnum
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space.cuts import CutCandidate
from .emit import ParsedEdit, parse_rust_config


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


def _matches_candidate(edit: ParsedEdit, cand: CutCandidate) -> bool:
    return (
        edit.candidate == cand.name
        and edit.tile_rows == cand.tile_rows
        and edit.buffering == cand.buffering
        and edit.sram_pages == cand.sram_pages
        and abs(edit.trf_kib - cand.trf_kib) <= 0.05
        and abs(edit.vrf_kib - cand.vrf_kib) <= 0.05
    )


def _check_synthetic_guards(edit: ParsedEdit, machine: Machine) -> list[str]:
    guards: list[str] = []
    if edit.tile_rows < 1:
        guards.append(f"{edit.op_name}: TILE_ROWS={edit.tile_rows} < 1")
    if edit.buffering < 1 or edit.buffering > 4:
        guards.append(f"{edit.op_name}: BUFFERING={edit.buffering} outside [1, 4]")
    if edit.sram_pages < 0 or edit.sram_pages > machine.sram_pages:
        guards.append(f"{edit.op_name}: SRAM_PAGES={edit.sram_pages} > {machine.sram_pages}")
    if edit.trf_kib < 0.0 or edit.trf_kib > machine.trf_total_kib + 1e-6:
        guards.append(f"{edit.op_name}: TRF_KIB={edit.trf_kib} > {machine.trf_total_kib}")
    if edit.vrf_kib < 0.0 or edit.vrf_kib > machine.vrf_kib + 1e-6:
        guards.append(f"{edit.op_name}: VRF_KIB={edit.vrf_kib} > {machine.vrf_kib}")
    return guards


def classify_counterexample(
    program: Program,
    baseline_chosen: Mapping[str, str],
    edited_config_text: str,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
) -> Refinement:
    """Classify an edited @generated config into one of four exhaustive CEGIS verdicts."""
    edits = parse_rust_config(edited_config_text)
    known_ops = {op.name for op in program.all_ops()}
    unknown_ops = [e.op_name for e in edits if e.op_name not in known_ops]
    if unknown_ops:
        raise SsaError(f"edited config references unknown op(s): {', '.join(unknown_ops)}")

    base_tl, _, base_errs = replay_program_primal(program, baseline_chosen, domains, machine)
    if base_tl is None or base_errs:
        raise SsaError(f"baseline schedule is illegal: {'; '.join(base_errs)}")
    base_us = base_tl.makespan_us

    by_op = {op: {c.name: c for c in cs} for op, cs in domains.items()}
    merged_chosen = dict(baseline_chosen)
    changed_ops: list[str] = []
    violated_guards: list[str] = []
    missing_ops: list[str] = []

    for edit in edits:
        base_name = baseline_chosen.get(edit.op_name, "")
        base_cand = by_op.get(edit.op_name, {}).get(base_name)
        cand = by_op.get(edit.op_name, {}).get(edit.candidate)

        if base_cand is None or not _matches_candidate(edit, base_cand):
            changed_ops.append(edit.op_name)

        if cand is not None and _matches_candidate(edit, cand):
            merged_chosen[edit.op_name] = cand.name
            continue

        # S6 invariant: well-formed custom CANDIDATE name or modified numeric fields route cleanly
        # to OVER_CONSTRAINED (if a hardware guard fails) or MISSING_COVERAGE (if guards pass).
        guards = _check_synthetic_guards(edit, machine)
        if guards:
            violated_guards.extend(guards)
        else:
            missing_ops.append(
                f"{edit.op_name} ({edit.candidate}, r={edit.tile_rows}, b={edit.buffering})"
            )

    if violated_guards:
        return Refinement(
            RefinementVerdict.OVER_CONSTRAINED,
            base_us,
            None,
            tuple(changed_ops),
            tuple(violated_guards),
            tuple(missing_ops),
            "Relax or recalibrate the violated hardware capacity/liveness guard.",
        )
    if missing_ops:
        return Refinement(
            RefinementVerdict.MISSING_COVERAGE,
            base_us,
            None,
            tuple(changed_ops),
            (),
            tuple(missing_ops),
            "Extend the candidate generator to emit the missing cut/tiling family.",
        )
    edit_tl, _, edit_errs = replay_program_primal(program, merged_chosen, domains, machine)
    if edit_tl is None or edit_errs:
        return Refinement(
            RefinementVerdict.OVER_CONSTRAINED,
            base_us,
            None,
            tuple(changed_ops),
            tuple(edit_errs),
            (),
            "Edited schedule violates a whole-program SRAM/fetch/carry guard.",
        )
    if edit_tl.makespan_us <= base_us + 1e-4:
        return Refinement(
            RefinementVerdict.ALREADY_OPTIMAL,
            base_us,
            edit_tl.makespan_us,
            tuple(changed_ops),
            (),
            (),
            "Edited schedule matches or improves modeled latency; retain or adopt it.",
        )
    msg = (
        f"Edited schedule is legal and in-domain but modeled {edit_tl.makespan_us:.2f} us > "
        f"baseline {base_us:.2f} us; recalibrate the differing engine law against silicon."
    )
    return Refinement(
        RefinementVerdict.COST_MODEL_MISRANK,
        base_us,
        edit_tl.makespan_us,
        tuple(changed_ops),
        (),
        (),
        msg,
    )
