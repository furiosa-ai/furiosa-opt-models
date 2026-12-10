"""Four-way CEGIS counterexample classifier for edited @generated configs and schedules."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ...ir.program import Program, SsaError
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space.cuts import CutCandidate
from . import parse as pr

MSG_G = "Relax or recalibrate the violated hardware capacity/compiler guard."
MSG_M = "Extend the candidate generator to emit the missing cut/tiling family."
MSG_R = "Edited schedule violates a whole-program SRAM/fetch/carry guard."
MSG_O = "Edited schedule matches or improves modeled latency; retain or adopt it."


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
    changed_ops: Sequence[str]
    violated_guards: Sequence[str]
    missing_ops: Sequence[str]
    guidance: str


@dataclass(frozen=True, slots=True)
class RefineContext:
    program: Program
    baseline: Mapping[str, str]
    domains: Mapping[str, Sequence[CutCandidate]]
    machine: Machine
    base_us: float


def edit_matches(e: pr.ParsedEdit, c: CutCandidate) -> bool:
    same_i = (e.tile_rows, e.buffering, e.sram_pages) == (c.tile_rows, c.buffering, c.sram_pages)
    ok_f = abs(e.trf_kib - c.trf_kib) <= 0.05 and abs(e.vrf_kib - c.vrf_kib) <= 0.05
    return e.candidate == c.name and same_i and ok_f


def synthetic_guards(e: pr.ParsedEdit, m: Machine) -> list[str]:
    op, tr, bf, pg, tk, vk = e.op_name, e.tile_rows, e.buffering, e.sram_pages, e.trf_kib, e.vrf_kib
    checks = (
        (tr < 1, f"{op}: TILE_ROWS={tr} < 1"),
        (not (1 <= bf <= 4), f"{op}: BUFFERING={bf} outside [1, 4]"),
        (not (0 <= pg <= m.sram_pages), f"{op}: SRAM_PAGES={pg} > {m.sram_pages}"),
        (not (0.0 <= tk <= m.trf_total_kib + 1e-6), f"{op}: TRF_KIB={tk} > {m.trf_total_kib}"),
        (not (0.0 <= vk <= m.vrf_kib + 1e-6), f"{op}: VRF_KIB={vk} > {m.vrf_kib}"),
    )
    return [msg for bad, msg in checks if bad]


def finalize_refinement(
    ctx: RefineContext,
    merged: Mapping[str, str],
    changed: Sequence[str],
    violated: Sequence[str],
    missing: Sequence[str],
    ed_order: Sequence[str] | None,
    ed_edges: Mapping[str, str] | None,
) -> Refinement:
    c, v, m, b, rv = tuple(changed), tuple(violated), tuple(missing), ctx.base_us, RefinementVerdict
    if v:
        return Refinement(rv.OVER_CONSTRAINED, b, None, c, v, m, MSG_G)
    if m:
        return Refinement(rv.MISSING_COVERAGE, b, None, c, (), m, MSG_M)
    p, d, mc = ctx.program, ctx.domains, ctx.machine
    res = replay_program_primal(p, merged, d, mc, op_order=ed_order, edge_bridges=ed_edges)
    if res.timeline is None or res.errors:
        return Refinement(rv.OVER_CONSTRAINED, b, None, c, tuple(res.errors), (), MSG_R)
    eu = res.timeline.makespan_us
    if eu <= b + 1e-4:
        return Refinement(rv.ALREADY_OPTIMAL, b, eu, c, (), (), MSG_O)
    msg = f"Edited legal schedule modeled {eu:.2f} us > baseline {b:.2f} us; recalibrate law."
    return Refinement(rv.COST_MODEL_MISRANK, b, eu, c, (), (), msg)


def classify_counterexample(
    program: Program,
    baseline_chosen: Mapping[str, str],
    edited_config_text: str,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    baseline_op_order: Sequence[str] | None = None,
    baseline_edge_bridges: Mapping[str, str] | None = None,
    compile_check: Callable[[str], Sequence[str]] | None = None,
) -> Refinement:
    bo, be, txt = baseline_op_order, baseline_edge_bridges, edited_config_text
    base_res = replay_program_primal(
        program, baseline_chosen, domains, machine, op_order=bo, edge_bridges=be
    )
    if base_res.timeline is None or base_res.errors:
        raise SsaError(f"baseline schedule is illegal: {'; '.join(base_res.errors)}")
    ctx = RefineContext(program, baseline_chosen, domains, machine, base_res.timeline.makespan_us)
    comp = [e for e in compile_check(txt) if e and e.strip()] if compile_check else []
    parsed = pr.parse_generated_rust(txt)
    known = {op.name for op in program.all_ops()}
    if unk := [e.op_name for e in parsed.edits if e.op_name not in known]:
        raise SsaError(f"edited config references unknown op(s): {', '.join(unk)}")
    for ch in parsed.chains:
        if unk_c := [nm for nm in ch.ops if nm not in known]:
            raise SsaError(f"chain {ch.mode!r} references unknown op(s): {', '.join(unk_c)}")
    by_op = {op: {c.name: c for c in cs} for op, cs in domains.items()}
    merged, changed, violated, missing = dict(baseline_chosen), [], list(comp), []
    for e in parsed.edits:
        op_d = by_op.get(e.op_name, {})
        base_c, cand = op_d.get(baseline_chosen.get(e.op_name, "")), op_d.get(e.candidate)
        if base_c is None or not edit_matches(e, base_c):
            changed.append(e.op_name)
        if cand is not None and edit_matches(e, cand):
            merged[e.op_name] = cand.name
        elif g := synthetic_guards(e, machine):
            violated.extend(g)
        else:
            missing.append(f"{e.op_name} ({e.candidate}, r={e.tile_rows}, b={e.buffering})")
    ed_ord = parsed.op_order if parsed.op_order is not None else bo
    raw_e, chg_s = parsed.edge_bridges or be, set(changed)
    ed_e = (
        {
            k: v
            for k, v in raw_e.items()
            if k.rsplit(":", 1)[0] not in chg_s or (be is not None and be.get(k) != v)
        }
        if (raw_e and changed)
        else raw_e
    )
    return finalize_refinement(ctx, merged, changed, violated, missing, ed_ord, ed_e)
