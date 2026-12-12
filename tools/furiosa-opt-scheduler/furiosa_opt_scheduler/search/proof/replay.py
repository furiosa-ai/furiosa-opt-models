"""Exact original-IR primal legality, translayout checks, and replay (TCB)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from ...cost.timeline import TimelineResult, TimelineStep, peak_sram_liveness, simulate_timeline
from ...ir.program import Program, ShapeKey, ShapeTemplate, Space
from ...ir.unroll import (
    CarryConstraint,
    UnrolledOp,
    UnrollTrace,
    reorder_nodes,
    unroll_program,
    validate_op_order,
)
from ...machine.spec import Machine
from ..space import bridge as br, translayout
from ..space.cuts import CutCandidate
from .bound_fold import lb_branch_assignments
from .replay_checks import check_duplicate_names, check_nested_carry, push_bridge

__all__ = [
    "CarryConstraint",
    "ReplayOutcome",
    "UnrolledOp",
    "UnrollTrace",
    "check_duplicate_names",
    "check_nested_carry",
    "reorder_nodes",
    "replay_program_primal",
    "unroll_program",
    "validate_op_order",
]


class ReplayOutcome(NamedTuple):
    timeline: TimelineResult | None
    peak_sram: int
    errors: list[str]


def replay_program_primal(
    program: Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
) -> ReplayOutcome:
    if errs := check_duplicate_names(domains):
        return ReplayOutcome(None, 0, errs)
    by_name = {op: {c.name: c for c in cs} for op, cs in domains.items()}
    check_nested_carry(program.nodes, chosen, by_name, machine, None, errs)
    choices = lb_branch_assignments(program, for_lb=False, chosen=chosen, by_name=by_name)
    if choices is None:
        return ReplayOutcome(None, 0, [*errs, "unbounded unknown branch replay"])
    nodes = reorder_nodes(program.nodes, op_order) if op_order is not None else program.nodes
    eff = [o.name for o in program.all_ops() if o.effectful] if op_order is not None else []
    all_vkeys: set[str] = set()

    def run_trace(ch: Mapping[str, int] | None, single: bool) -> ReplayOutcome:
        loc_errs: list[str] = list(errs) if single else []
        tr = unroll_program(program, nodes, branch_choices=ch)
        if op_order is not None:
            if single:
                arm_ord: Sequence[str] = op_order
            else:
                if len(op_order) != len(set(op_order)):
                    return ReplayOutcome(None, 0, ["invalid op_order: duplicate op names"])
                act = {u.op_name for u in tr.ops}
                if miss := sorted(act - set(op_order)):
                    return ReplayOutcome(None, 0, [f"invalid op_order: missing={miss[:4]}"])
                arm_ord = [nm for nm in op_order if nm in act]
            if o_errs := validate_op_order(nodes, tr.ops, arm_ord, eff):
                return ReplayOutcome(None, 0, o_errs)
        op_cands: list[CutCandidate] = []
        vkeys: set[str] = set()
        for uo in tr.ops:
            cn = chosen.get(uo.op_name)
            if (cand := by_name.get(uo.op_name, {}).get(cn or "")) is None:
                return ReplayOutcome(
                    None, 0, [*loc_errs, f"missing candidate for op {uo.op_name!r}"]
                )
            if cand.trf_kib > machine.trf_total_kib + 1e-6:
                loc_errs.append(f"{uo.op_name}:{cn} exceeds TRF")
            if cand.vrf_kib > machine.vrf_kib + 1e-6:
                loc_errs.append(f"{uo.op_name}:{cn} exceeds VRF")
            if cand.sram_pages > machine.sram_pages:
                loc_errs.append(f"{uo.op_name}:{cn} exceeds SRAM")
            op_cands.append(cand)
            vkeys.update(
                f"{uo.op_name}:{p}" for p in range(min(len(uo.op.inputs), len(cand.in_cuts)))
            )
        all_vkeys.update(vkeys)
        if single and edge_bridges and (unk := sorted(set(edge_bridges) - vkeys)):
            return ReplayOutcome(None, 0, [*loc_errs, f"unknown edge_bridges key(s): {unk[:4]}"])

        steps: list[TimelineStep] = []
        prod: dict[int, tuple[int, ShapeTemplate]] = {}
        t_pg: dict[int, int] = {}
        internal = {v for uo in tr.ops for v in uo.op.outputs}
        ext_ld: dict[tuple[int, ShapeKey], int] = {}
        ext_dm: dict[int, tuple[int, ShapeTemplate]] = {}

        for idx, (uo, cand) in enumerate(zip(tr.ops, op_cands, strict=True)):
            op, pr = uo.op, {}
            ein = br.dedup_external_input_bridges(op, cand.in_cuts, internal, tr.tensors, machine)
            if ein is None:
                return ReplayOutcome(
                    None, 0, [*loc_errs, f"{op.name}:{cand.name} INVALID external input"]
                )
            for p, vid in enumerate(op.inputs):
                if p >= len(cand.in_cuts):
                    continue
                dst, ek = cand.in_cuts[p], f"{uo.op_name}:{p}"
                req = edge_bridges.get(ek) if edge_bridges else None
                if vid in prod:
                    si, sc = prod[vid]
                    opt = translayout.resolve(
                        sc, dst, machine, mode=req, name=f"edge:{vid}:{op.name}"
                    )
                    if opt is None:
                        return ReplayOutcome(
                            None, 0, [*loc_errs, f"{op.name} illegal mode={req!r}"]
                        )
                    pr[p] = push_bridge(steps, opt.steps, si, idx)
                else:
                    key = (vid, dst.canonical_key())
                    if key in ext_ld:
                        pr[p] = ext_ld[key]
                    else:
                        stpl = br.external_input_template(tr.tensors.get(vid), dst)
                        es = br.resolve_external_bridge(
                            stpl,
                            dst,
                            ext_dm.get(vid),
                            machine,
                            mode=req,
                            name=f"ext:{op.name}:{vid}",
                        )
                        if es is None:
                            return ReplayOutcome(
                                None, 0, [*loc_errs, f"{op.name} illegal ext mode={req!r}"]
                            )
                        if es.option.steps:
                            si_e = push_bridge(steps, es.option.steps, es.dep_step, idx)
                            ext_ld[key] = pr[p] = si_e
                            if dst.space == Space.DM and vid not in ext_dm:
                                ext_dm[vid] = (si_e, dst)
                        elif es.dep_step >= 0:
                            ext_ld[key] = pr[p] = es.dep_step
                if dst.space == Space.DM:
                    t_pg[vid] = max(t_pg.get(vid, 0), translayout.tensor_sram_pages(dst, machine))
            base = len(steps)
            for si, st in enumerate(cand.steps):
                pts = st.input_ports or (() if st.deps else (0,))
                d_i = [base + d for d in st.deps if 0 <= d < si] + [pr[p] for p in pts if p in pr]
                steps.append(
                    TimelineStep(
                        f"{op.name}.{st.name}",
                        st.engine,
                        st.us,
                        tuple(d_i),
                        st.pcie_bytes,
                        st.hbm_bytes,
                        cand.sram_pages,
                        idx,
                        st.switch_active,
                        st.trf_half,
                    )
                )
            for oi, ov in enumerate(op.outputs):
                if oi < len(cand.out_cuts):
                    oc = cand.out_cuts[oi]
                    si_o = base + cand.output_steps[oi] if cand.steps else max(0, len(steps) - 1)
                    prod[ov] = (si_o, oc)
                    if oc.space == Space.DM:
                        t_pg[ov] = max(t_pg.get(ov, 0), translayout.tensor_sram_pages(oc, machine))
            eout = br.dedup_external_output_bridges(
                op, cand.out_cuts, tr.ext_outputs, tr.tensors, machine
            )
            if eout is None:
                return ReplayOutcome(
                    None, 0, [*loc_errs, f"{op.name}:{cand.name} INVALID external output"]
                )
            for eb in eout:
                push_bridge(steps, eb.option.steps, prod[eb.vid][0], idx)

        for cc in tr.carries:
            if (
                cc.vid in prod
                and translayout.tensor_sram_pages(prod[cc.vid][1], machine) > cc.max_pages
            ):
                loc_errs.append(
                    f"Fold {cc.fold_name!r} carry back-edge exceeds {cc.max_pages} DM pages"
                )
        for uo, cand in zip(tr.ops, op_cands, strict=True):
            if cand.buffering >= 3 and cand.loop_mode == "rotated_pipe":
                dm_in = sum(1 for t in cand.in_cuts if t.space == Space.DM and t.nbytes > 0)
                dm_out = sum(1 for t in cand.out_cuts if t.space == Space.DM and t.nbytes > 0)
                if max(cand.sram_pages, (dm_in + dm_out) * cand.buffering + 1) > machine.sram_pages:
                    loc_errs.append(f"{uo.op_name}:{cand.name} exceeds rotated SRAM slot cap")
        peak = peak_sram_liveness(
            [c.sram_pages for c in op_cands],
            [u.op.inputs for u in tr.ops],
            [u.op.outputs for u in tr.ops],
            t_pg,
            external_outputs=tr.ext_outputs,
            cross_stage_pairs=tr.cross_pairs,
            external_inputs=program.inputs,
            carry_aliases={e.next_vid: e.prev_vid for e in tr.carry_edges},
        )
        if peak > machine.sram_pages:
            loc_errs.append(f"peak SRAM liveness {peak} exceeds {machine.sram_pages} pages")
        code_by_op = {
            uo.op_name: cand.code_bytes for uo, cand in zip(tr.ops, op_cands, strict=True)
        }
        if (tot_code := sum(code_by_op.values())) > machine.pe_code_budget_bytes:
            loc_errs.append(
                f"PE code size {tot_code} exceeds budget {machine.pe_code_budget_bytes}"
            )
        return ReplayOutcome(simulate_timeline(steps, machine), peak, loc_errs)

    if len(choices) == 1:
        return run_trace(choices[0] or None, True)
    worst_tl: TimelineResult | None = None
    max_peak, any_none, all_errs = 0, False, list(errs)
    for ch in choices:
        res = run_trace(ch or None, False)
        max_peak = max(max_peak, res.peak_sram)
        all_errs.extend(res.errors)
        if res.timeline is None:
            any_none = True
        elif worst_tl is None or res.timeline.makespan_us > worst_tl.makespan_us:
            worst_tl = res.timeline
    if edge_bridges and (unk := sorted(set(edge_bridges) - all_vkeys)):
        all_errs.append(f"unknown edge_bridges key(s): {unk[:4]}")
    return ReplayOutcome(None if any_none else worst_tl, max_peak, all_errs)
