"""Independent TCB inductive `Proof` checker (ZERO imports from `solver`, catalog, or `ortools`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..cost.floor import FloorScope, floor
from ..ir.schedule import ir as sc
from ..ir.schedule import rewrite as rw
from ..ir.visa.ir import OpWork, VisaIr
from ..machine import Machine
from ..result import Err, Ok, Result, collect
from .branch import compose_branch
from .certificate import (
    Bounded,
    LeafProof,
    Optimal,
    Proof,
    RegretBound,
    SplitProof,
    Target,
    Violations,
    envelope_bounds,
    resolve_target,
    slice_envelope,
)
from .certify_bind import CertifyCtx, check_replay_binding, reconstruct_selected_program
from .check import check_solution
from .check_edges import resolve_edges
from .program.law import ObjectiveMetric
from .space.proof import Envelope, uncovered_launch_witnesses
from .space.sequence import collect_folds, hoistable_ops

__all__ = ["Certified", "certify"]

NEST_RULES = (rw.Fuse, rw.Fission, rw.Interchange, rw.Split)


@dataclass(frozen=True, slots=True)
class Certified:
    """Verified schedule carrying inductive `Proof`, solver regret bounds, and physical floor."""

    schedule: sc.ScheduleIr
    proof: Proof
    solver_bound: RegretBound
    floor_ratio: float
    optimal: bool
    floor_scope: FloorScope = FloorScope.REALIZED

    @property
    def objective(self) -> RegretBound:
        return self.solver_bound


def certify(
    outcome: Optimal | Bounded,
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
) -> Result[Certified, Violations]:
    """Independently verifies inductive `Proof` tree, SSA replay, selected laws, and exact cost."""
    resolved = resolve_target(target)
    machine, compiler = resolved.machine, resolved.compiler
    cert = outcome.certificate

    def chk(ok: bool, rule: str, reason: str) -> Result[None, Violations]:
        return Ok(None) if ok else Err(Violations.one(rule, reason))

    dual_ok = (
        math.isfinite(cert.dual_lower)
        and math.isfinite(cert.primal_upper)
        and 0.0 <= cert.dual_lower <= cert.primal_upper + 1e-6
    )
    opt_ok = not isinstance(outcome, Optimal) or abs(cert.dual_lower - cert.primal_upper) <= 1e-4
    out_obj_upper = outcome.objective if isinstance(outcome, Optimal) else outcome.objective.upper
    out_match_ok = math.isfinite(out_obj_upper) and abs(out_obj_upper - cert.primal_upper) <= 1e-4
    sched_chk = outcome.schedule.check().map(lambda _: None)
    sched_res: Result[None, Violations] = (
        Ok(None) if isinstance(sched_chk, Ok) else Err(Violations((sched_chk.error,)))
    )
    hdr = collect(
        (
            chk(dual_ok, "Certificate", "invalid dual_lower/primal_upper bounds"),
            chk(opt_ok, "Certificate", "Optimal outcome has nonzero duality gap"),
            chk(out_match_ok, "Certificate", "outcome objective contradicts certificate primal"),
            sched_res,
        ),
        Violations(),
    )
    if isinstance(hdr, Err):
        return hdr

    hoisted_src = source
    src_folds = {f.fold_id: f for f in collect_folds(hoisted_src)}
    src_fold_of = {oid: f.fold_id for f in src_folds.values() for oid in f.direct_op_ids}
    for h_oid in sorted(hoistable_ops(hoisted_src)):
        if (h_fid := src_fold_of.get(h_oid)) is not None and isinstance(
            h_nxt := rw.apply(hoisted_src, rw.Hoist(h_oid, src_folds[h_fid].axis)), Ok
        ):
            hoisted_src = h_nxt.value

    def verify_proof(
        proof: Proof, expected_env: Envelope, depth: int = 0
    ) -> Result[tuple[sc.ScheduleIr, float, float, FloorScope, bool], Violations]:
        match proof:
            case LeafProof(
                envelope=leaf_env,
                derivation=deriv,
                solution=sol,
                corner_targets=ct,
                primal_upper=leaf_p_claim,
                metric=metric,
                layers=layers,
                scale=scale,
            ):
                if leaf_env != expected_env:
                    return Err(
                        Violations.one("LeafProof", "leaf envelope does not match partition")
                    )
                if uncov := uncovered_launch_witnesses(leaf_env):
                    msg = f"launch rule at {uncov[0]} not covered by leaf corners"
                    return Err(Violations.one("LaunchCoverage", msg))
                expected_corners = leaf_env.corners()
                trusted_targets = tuple(
                    floor(hoisted_src, visa, sh, machine, single_period=True).duration
                    for sh in expected_corners
                )
                if ct:
                    if len(ct) != len(expected_corners):
                        msg = f"corner_targets count {len(ct)} != {len(expected_corners)}"
                        return Err(Violations.one("CornerTarget", msg))
                    for idx, ((sh_c, dur_c), (sh_e, dur_e)) in enumerate(
                        zip(ct, zip(expected_corners, trusted_targets, strict=True), strict=True)
                    ):
                        if sh_c != sh_e:
                            msg = f"corner s{idx} shape {sh_c} != expected {sh_e}"
                            return Err(Violations.one("CornerTarget", msg))
                        if dur_c.to_ticks() != dur_e.to_ticks():
                            msg = (
                                f"corner s{idx} target {dur_c.to_ticks()}ns "
                                f"!= trusted floor {dur_e.to_ticks()}ns"
                            )
                            return Err(Violations.one("CornerTarget", msg))

                bounds = envelope_bounds(leaf_env)
                nest_end = 0
                while nest_end < len(deriv):
                    step = deriv[nest_end]
                    if isinstance(step, NEST_RULES) or (isinstance(step, rw.Tile) and step.span):
                        nest_end += 1
                    else:
                        break
                nest_rep = rw.replay(source, deriv[:nest_end], machine, bounds)
                if isinstance(nest_rep, Err):
                    return Err(Violations((nest_rep.error,)))
                nest_sched = nest_rep.value.value
                if isinstance(nc := nest_sched.check(), Err):
                    return Err(Violations((nc.error,)))

                pre_end = len(deriv)
                while pre_end > nest_end and isinstance(deriv[pre_end - 1], rw.Shift | rw.Reorder):
                    pre_end -= 1
                pre_rep = rw.replay(source, deriv[:pre_end], machine, bounds)
                if isinstance(pre_rep, Err):
                    return Err(Violations((pre_rep.error,)))
                pre_sched = pre_rep.value.value
                if isinstance(pc := pre_sched.check(), Err):
                    return Err(Violations((pc.error,)))

                full_rep = rw.replay(source, deriv, machine, bounds)
                if isinstance(full_rep, Err):
                    return Err(Violations((full_rep.error,)))
                leaf_sched = full_rep.value.value
                if isinstance(lc := leaf_sched.check(), Err):
                    return Err(Violations((lc.error,)))

                cert_ctx = CertifyCtx(
                    leaf_env, machine, compiler, trusted_targets, deriv, metric, layers, scale
                )
                rec_res = reconstruct_selected_program(nest_sched, pre_sched, sol, visa, cert_ctx)
                if isinstance(rec_res, Err):
                    return rec_res
                rec = rec_res.value
                prog = rec.program
                if isinstance(sol_chk := check_solution(prog, sol), Err):
                    return sol_chk
                if isinstance(
                    bind_chk := check_replay_binding(rec, sol, deriv, pre_sched, leaf_sched),
                    Err,
                ):
                    return bind_chk

                real_ops: dict[sc.OpId, OpWork] = {}
                for oid in prog.variables.op_ids:
                    lchoice = prog.variables.tensor.layouts[oid][0]
                    orig_ow = visa.ops.get(oid)
                    if lchoice.elided:
                        real_ops[oid] = OpWork()
                    elif lchoice.work is not None:
                        scr = orig_ow.scratch if orig_ow is not None else OpWork().scratch
                        real_ops[oid] = OpWork(items=lchoice.work, scratch=scr)
                    elif orig_ow is not None:
                        real_ops[oid] = orig_ow
                real_visa = VisaIr(visa.function, visa.chips, real_ops, visa.static)

                leaf_floor = 1.0
                leaf_primal = 0.0
                path_primal = 0.0
                disp_ticks = compiler.branch_dispatch.nominal.to_ticks() * depth
                scopes: set[FloorScope] = set()
                eff_scale = max(1, prog.objective.scale)
                finite = prog.objective.metric is ObjectiveMetric.FINITE_EXECUTION_LATENCY
                eff_layers = max(1, prog.objective.layers) if finite else 1
                inner_sh = prog.variables.sequence.inner_shift
                active_e_res = resolve_edges(prog, sol, sol.sequence.shifts)
                if isinstance(active_e_res, Err):
                    return active_e_res
                active_by_s = active_e_res.value
                for s_idx, (sh, tm) in enumerate(
                    zip(prog.parameters.shapes, sol.sequence.timings, strict=True)
                ):
                    fl = floor(pre_sched, real_visa, sh, machine, single_period=True)
                    scopes.add(fl.scope)
                    f_ns = fl.duration.nanoseconds
                    f_min = math.floor(f_ns)
                    if tm.period < f_min:
                        return Err(
                            Violations.one(
                                "Floor", f"corner s{s_idx} period {tm.period}ns < {f_min}ns"
                            )
                        )
                    tgt_ticks = prog.objective.target_ticks[s_idx]
                    ratio = (
                        (tm.period + disp_ticks) / f_ns
                        if f_ns > 0.0
                        else (math.inf if (tm.period + disp_ticks) else 1.0)
                    )
                    leaf_floor = max(leaf_floor, ratio)
                    if (
                        finite
                        and eff_layers <= 1
                        and any(
                            sol.sequence.shifts.get(int(oid), 0) > 0
                            for oid in prog.variables.op_ids
                            if oid not in inner_sh
                        )
                    ):
                        return Err(
                            Violations.one("FinitePeel", "outer shift illegal when layers <= 1")
                        )
                    if finite and eff_layers > 1:
                        outer_sh = {
                            int(oid): (0 if oid in inner_sh else sol.sequence.shifts[int(oid)])
                            for oid in prog.variables.op_ids
                        }
                        s_edges = active_by_s[s_idx] if s_idx < len(active_by_s) else ()
                        for ae in s_edges:
                            if ae.producer is None:
                                cons_ae = ae.consumers or ((ae.consumer, ae.wrap_k),)
                                for c_id, _ in cons_ae:
                                    if outer_sh.get(c_id, 0) > 0:
                                        msg = (
                                            f"unshifted external edge:{ae.edge_id} "
                                            f"feeds shifted op:{c_id} in finite peel"
                                        )
                                        return Err(Violations.one("FinitePeel", msg))
                        if any(v > 0 for v in outer_sh.values()):
                            pro = max(
                                (sh_v * tm.period - tm.starts[oi] for oi, sh_v in outer_sh.items()),
                                default=0,
                            )
                            epi = max(
                                (tm.ends[oi] - sh_v * tm.period for oi, sh_v in outer_sh.items()),
                                default=0,
                            )
                            for ae in s_edges:
                                e_sh = 0 if ae.producer is None else outer_sh[ae.producer]
                                pro = max(pro, e_sh * tm.period - ae.start)
                                epi = max(epi, ae.start + ae.dur - e_sh * tm.period)
                            pro = max(0, pro)
                            epi = max(0, min(tm.period, epi))
                            num = pro + (eff_layers - 1) * tm.period + epi
                        else:
                            num = eff_layers * tm.period
                        denom = max(1, eff_layers * tgt_ticks)
                        reg = math.ceil((num * eff_scale) / denom)
                        reg_path = math.ceil(((num + disp_ticks) * eff_scale) / denom)
                    else:
                        denom = max(1, tgt_ticks)
                        reg = math.ceil((tm.period * eff_scale) / denom)
                        reg_path = math.ceil(((tm.period + disp_ticks) * eff_scale) / denom)
                    leaf_primal = max(leaf_primal, reg / eff_scale)
                    path_primal = max(path_primal, reg_path / eff_scale)

                if leaf_p_claim is not None and abs(leaf_p_claim - leaf_primal) > 1e-3:
                    msg = f"LeafProof primal_upper {leaf_p_claim} != realized {leaf_primal}"
                    return Err(Violations.one("Bound", msg))
                f_scope = (
                    FloorScope.LOGICAL if scopes == {FloorScope.LOGICAL} else FloorScope.REALIZED
                )
                is_single = all(len(a.span) <= 1 for a in leaf_env.axes)
                return Ok((leaf_sched, path_primal, leaf_floor, f_scope, is_single))

            case SplitProof(axis=ax, threshold=th, then_proof=tp, else_proof=ep):
                ax_i = next(
                    (i for i, entry in enumerate(expected_env.axes) if entry.axis == ax), None
                )
                if ax_i is None:
                    return Err(Violations.one("SplitProof", f"unknown split axis {ax!r}"))
                span = expected_env.axes[ax_i].span
                lo, hi = span.start, span.stop - 1
                if not (lo <= th < hi):
                    return Err(Violations.one("SplitProof", f"threshold {th} outside [{lo}, {hi})"))
                t_env = slice_envelope(expected_env, ax_i, range(lo, th + 1))
                e_env = slice_envelope(expected_env, ax_i, range(th + 1, hi + 1))
                t_res = verify_proof(tp, t_env, depth + 1)
                e_res = verify_proof(ep, e_env, depth + 1)
                both = collect((t_res, e_res), Violations())
                if isinstance(both, Err):
                    return both
                (t_sched, t_p, t_f, t_sc, t_sg), (e_sched, e_p, e_f, e_sc, e_sg) = both.value
                comp = compose_branch(ax, th, t_sched, e_sched)
                if isinstance(comp, Err):
                    return Err(Violations((comp.error,)))
                sc_out = (
                    FloorScope.LOGICAL
                    if t_sc is FloorScope.LOGICAL and e_sc is FloorScope.LOGICAL
                    else FloorScope.REALIZED
                )
                return Ok((comp.value, max(t_p, e_p), max(t_f, e_f), sc_out, t_sg and e_sg))

    verified = verify_proof(cert.proof, envelope)
    if isinstance(verified, Err):
        return verified
    reconstructed, realized_primal, realized_floor, floor_scope, all_single = verified.value
    if reconstructed != outcome.schedule:
        return Err(
            Violations.one("Replay", "replayed schedule does not match emitted outcome.schedule")
        )
    if abs(cert.primal_upper - realized_primal) > 1e-3:
        msg = f"certificate primal_upper {cert.primal_upper} != realized {realized_primal}"
        return Err(Violations.one("Bound", msg))
    if cert.dual_lower > realized_primal + 1e-6:
        return Err(Violations.one("Bound", "certificate dual_lower above realized regret"))
    if isinstance(outcome, Optimal) and not all_single:
        return Err(Violations.one("Certificate", "Optimal requires proved singleton leaves"))
    if isinstance(outcome, Optimal) and abs(cert.dual_lower - realized_primal) > 1e-4:
        return Err(Violations.one("Bound", "Optimal dual_lower does not equal realized regret"))
    bound = RegretBound(cert.dual_lower, realized_primal)
    return Ok(
        Certified(
            schedule=outcome.schedule,
            proof=cert.proof,
            solver_bound=bound,
            floor_ratio=realized_floor,
            optimal=isinstance(outcome, Optimal),
            floor_scope=floor_scope,
        )
    )
