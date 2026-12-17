"""Independent TCB inductive `Proof` checker (ZERO imports from `solver` or `ortools`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...cost.clean_floor import FloorScope, floor
from ...ir.schedule import ir as sc
from ...ir.schedule import rewrites as rw
from ...ir.visa.ir import OpWork, VisaIr
from ...machine import Machine
from ...result import Err, Ok, Result, collect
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
    to_clean_shape,
)
from .check import check_solution
from .program import BuildConfig, ObjectiveMetric, build_program
from .space.proof import Envelope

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
    """Independently verifies inductive `Proof` tree, SSA replay, all `Program` laws, and floors."""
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
    sched_chk = outcome.schedule.check().map(lambda _: None)
    sched_res: Result[None, Violations] = (
        Ok(None) if isinstance(sched_chk, Ok) else Err(Violations((sched_chk.error,)))
    )
    hdr = collect(
        (
            chk(dual_ok, "Certificate", "invalid dual_lower/primal_upper bounds"),
            chk(opt_ok, "Certificate", "Optimal outcome has nonzero duality gap"),
            sched_res,
        ),
        Violations(),
    )
    if isinstance(hdr, Err):
        return hdr

    def verify_proof(
        proof: Proof, expected_env: Envelope
    ) -> Result[tuple[sc.ScheduleIr, float, float, FloorScope], Violations]:
        match proof:
            case LeafProof(envelope=leaf_env, derivation=deriv, solution=sol, corner_targets=ct):
                if leaf_env != expected_env:
                    return Err(
                        Violations.one("LeafProof", "leaf envelope does not match partition")
                    )
                bounds = envelope_bounds(leaf_env)
                nest_end = 0
                while nest_end < len(deriv) and isinstance(deriv[nest_end], NEST_RULES):
                    nest_end += 1
                nest_rep = rw.replay(source, deriv[:nest_end], machine, bounds)
                if isinstance(nest_rep, Err):
                    return Err(Violations((nest_rep.error,)))
                nest_sched = nest_rep.value.value
                if isinstance(nc := nest_sched.check(), Err):
                    return Err(Violations((nc.error,)))

                full_rep = rw.replay(source, deriv, machine, bounds)
                if isinstance(full_rep, Err):
                    return Err(Violations((full_rep.error,)))
                leaf_sched = full_rep.value.value
                if isinstance(lc := leaf_sched.check(), Err):
                    return Err(Violations((lc.error,)))

                pre_end = len(deriv)
                while pre_end > nest_end and isinstance(deriv[pre_end - 1], rw.Shift | rw.Reorder):
                    pre_end -= 1
                pre_rep = rw.replay(source, deriv[:pre_end], machine, bounds)
                pre_sched = pre_rep.value.value if isinstance(pre_rep, Ok) else nest_sched

                targets = tuple(dur for _, dur in ct)
                cfg = BuildConfig(compiler=compiler, targets=targets)
                prog = build_program(nest_sched, visa, leaf_env, machine, cfg)
                if isinstance(sol_chk := check_solution(prog, sol), Err):
                    return sol_chk

                real_ops: dict[sc.OpId, OpWork] = {}
                for oid in prog.variables.op_ids:
                    lu = sol.tensor.layouts.get(int(oid), 0)
                    lchoice = prog.variables.tensor.layouts[oid][lu]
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
                scopes: set[FloorScope] = set()
                scale = max(1, prog.objective.scale)
                finite = prog.objective.metric is ObjectiveMetric.FINITE_EXECUTION_LATENCY
                layers = max(1, prog.objective.layers) if finite else 1
                for s_idx, (sh, tm) in enumerate(
                    zip(prog.parameters.shapes, sol.sequence.timings, strict=True)
                ):
                    fl = floor(
                        pre_sched, real_visa, to_clean_shape(sh), machine, single_period=True
                    )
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
                    if tgt_ticks < f_min and not ct:
                        return Err(
                            Violations.one(
                                "CornerTarget", f"corner s{s_idx} target {tgt_ticks}ns < {f_min}ns"
                            )
                        )
                    ratio = tm.period / f_ns if f_ns > 0.0 else (math.inf if tm.period else 1.0)
                    leaf_floor = max(leaf_floor, ratio)
                    reg = math.ceil((layers * tm.period * scale) / max(1, layers * tgt_ticks))
                    leaf_primal = max(leaf_primal, reg / scale)
                f_scope = (
                    FloorScope.LOGICAL if scopes == {FloorScope.LOGICAL} else FloorScope.REALIZED
                )
                return Ok((leaf_sched, leaf_primal, leaf_floor, f_scope))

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
                t_res = verify_proof(tp, t_env)
                e_res = verify_proof(ep, e_env)
                both = collect((t_res, e_res), Violations())
                if isinstance(both, Err):
                    return both
                (t_sched, t_p, t_f, t_sc), (e_sched, e_p, e_f, e_sc) = both.value
                comp = compose_branch(ax, th, t_sched, e_sched)
                if isinstance(comp, Err):
                    return Err(Violations((comp.error,)))
                sc_out = (
                    FloorScope.LOGICAL
                    if t_sc is FloorScope.LOGICAL and e_sc is FloorScope.LOGICAL
                    else FloorScope.REALIZED
                )
                return Ok((comp.value, max(t_p, e_p), max(t_f, e_f), sc_out))

    verified = verify_proof(cert.proof, envelope)
    if isinstance(verified, Err):
        return verified
    reconstructed, realized_primal, realized_floor, floor_scope = verified.value
    if reconstructed != outcome.schedule:
        return Err(
            Violations.one("Replay", "replayed schedule does not match emitted outcome.schedule")
        )
    if cert.primal_upper + 1e-3 < realized_primal:
        return Err(Violations.one("Bound", "certificate primal_upper below realized regret"))
    if cert.dual_lower > realized_primal + 1e-3:
        return Err(Violations.one("Bound", "certificate dual_lower above realized regret"))
    bound = RegretBound(min(cert.dual_lower, cert.primal_upper), cert.primal_upper)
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
