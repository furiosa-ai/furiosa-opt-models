"""Independent proof checker producing `Certified` schedules or `Violation` diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..ir.schedule import ScheduleIr
from ..ir.visa import VisaIr
from ..machine import Machine
from ..result import Err, Ok, Result
from ..structures.interval import DemandSpan, peak_load
from . import program as pg
from .cover import Violation, verify_cover
from .program.assignment import modulo_bounds
from .solver import Bounded, Optimal, RegretBound

__all__ = ["Certified", "Violation", "check_assignment", "verify"]


@dataclass(frozen=True, slots=True)
class Certified:
    """Verified schedule carrying solver-reported regret bounds and proven physical floor ratio."""

    schedule: ScheduleIr
    solver_bound: RegretBound
    floor_ratio: float
    optimal: bool

    @property
    def objective(self) -> RegretBound:
        return self.solver_bound


def verify(
    outcome: Optimal | Bounded,
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: pg.Envelope,
    target: Machine | pg.Target,
) -> Result[Certified, Violation]:
    """Independently proves legality and physical floors while reporting solver regret bounds."""
    resolved = pg.resolve_target(target)
    cert = outcome.certificate
    if not cert.cover_complete:
        return Err(Violation("envelope cover is incomplete", "certificate.cover_complete"))
    if cert.dual_lower < 0.0 or cert.dual_lower > cert.primal_upper + 1e-6:
        return Err(Violation("invalid dual_lower bound", "certificate.dual_lower"))
    if isinstance(outcome, Optimal) and abs(cert.dual_lower - cert.primal_upper) > 1e-4:
        return Err(Violation("optimal outcome has nonzero duality gap", "certificate.dual_lower"))
    if (cov_err := verify_cover(outcome.schedule, envelope, cert.regimes)) is not None:
        return Err(cov_err)

    layouts = {t.name: t for t in schedule.tensors}
    orig_sites, _, _ = pg.loops.collect_sites(schedule.body, schedule.counts, layouts)
    joined_visa = visa.join([site.run for site in orig_sites])
    worst_primal, worst_floor = 0.0, 1.0
    for reg in cert.regimes:
        eff: ScheduleIr | None = schedule
        if reg.splits:
            eff = pg.spacetime.apply_splits(eff, reg.splits)
            if eff is None:
                return Err(Violation(f"illegal axis split {reg.splits}", "regime.splits"))
        if reg.interchange:
            eff = pg.spacetime.apply_interchange(eff, reg.interchange)
            if eff is None:
                msg = f"illegal interchange {reg.interchange}"
                return Err(Violation(msg, "regime.interchange"))
        if reg.fission:
            eff = pg.fission.apply_fission(eff, reg.fission)
            if eff is None:
                return Err(Violation(f"illegal fission cut {reg.fission}", "regime.fission"))
        opts = pg.BuildOptions(floor_schedule=schedule, corner_targets=reg.corner_targets)
        prog = pg.build(eff, joined_visa, reg.envelope, resolved, opts)
        if (err := check_assignment(prog, reg.assignment)) is not None:
            return Err(err)
        for s, st in enumerate(reg.assignment.shapes):
            fl_d = prog.objective.shape_floors[s][1].duration
            floor_min, period = math.floor(fl_d.nanoseconds), st.period.to_ticks()
            if period < floor_min:
                msg = f"period {period}ns below floor {floor_min}ns"
                return Err(Violation(msg, f"physical_floor.s{s}"))
            if prog.objective.target_duration(s).to_ticks() < floor_min:
                return Err(Violation("corner target below physical floor", f"corner_target.s{s}"))
            fl_ns = fl_d.nanoseconds
            ratio = period / fl_ns if fl_ns > 0.0 else (math.inf if period else 1.0)
            worst_floor = max(worst_floor, ratio)
        finite = prog.objective.metric == pg.ObjectiveMetric.FINITE_EXECUTION_LATENCY
        layers = max(1, prog.objective.layers) if finite else 1
        scale = prog.objective.scale
        reg_primal = max(
            (
                math.ceil(
                    (st.total_time(layers) if finite else st.period).to_ticks()
                    * scale
                    / max(1, layers * prog.objective.target_duration(s).to_ticks())
                )
                / scale
                for s, st in enumerate(reg.assignment.shapes)
            ),
            default=0.0,
        )
        worst_primal = max(worst_primal, reg_primal)

    if cert.primal_upper + 1e-3 < worst_primal:
        return Err(Violation("primal_upper below realized regret", "certificate.primal_upper"))
    if cert.dual_lower > worst_primal + 1e-3:
        return Err(Violation("dual_lower above realized regret", "certificate.dual_lower"))
    bound = RegretBound(min(cert.dual_lower, cert.primal_upper), cert.primal_upper)
    return Ok(Certified(outcome.schedule, bound, worst_floor, isinstance(outcome, Optimal)))


def check_assignment(prog: pg.Program, assign: pg.Assignment) -> Violation | None:
    """Checks domains, interval bounds, modulo bounds, and every law in `prog`."""
    n_ops, n_shapes = len(prog.parameters.operations), len(prog.parameters.shapes)
    if len(assign.operations) != n_ops:
        return Violation("operation assignment length mismatch", "assignment.operations")
    if len(assign.shapes) != n_shapes:
        return Violation("shape timing length mismatch", "assignment.shapes")
    op_choice: dict[int, int] = {}
    op_shift: dict[int, int] = {}
    for dec in assign.operations:
        chs = prog.parameters.choices[dec.operation]
        cid = int(dec.choice)
        if cid < 0 or cid >= len(chs):
            return Violation(f"choice {cid} out of range", f"op.{dec.operation}")
        if dec.shift < 0 or dec.shift > chs[cid].shift_max:
            return Violation(f"shift {dec.shift} out of range", f"op.{dec.operation}")
        op_choice[dec.operation] = cid
        op_shift[dec.operation] = dec.shift
    outer_shifts = [
        0 if prog.parameters.operations[i].inner_shift else op_shift[i] for i in range(n_ops)
    ]
    outer_map = {i: outer_shifts[i] for i in range(n_ops)}
    for s, st in enumerate(assign.shapes):
        if st.shape != s or len(st.starts) != n_ops or len(st.ends) != n_ops:
            return Violation("malformed shape timing", f"shape.{s}")
        period = st.period.to_ticks()
        starts = [v.to_ticks() for v in st.starts]
        ends = [v.to_ticks() for v in st.ends]
        for i in range(n_ops):
            if starts[i] < 0 or ends[i] < starts[i] or ends[i] > period:
                return Violation(f"interval [{starts[i]}, {ends[i]}] vs {period}", f"op.{i}.s{s}")
        prologue, epilogue = st.prologue.to_ticks(), st.epilogue.to_ticks()
        exp_pro, exp_epi = modulo_bounds(period, starts, ends, outer_shifts)
        if prologue != exp_pro or epilogue != exp_epi:
            msg = f"modulo bounds ({prologue}, {epilogue}) != ({exp_pro}, {exp_epi})"
            return Violation(msg, f"shape.{s}.modulo")
    for entry in prog.laws:
        match entry:
            case pg.law.Duration():
                st, table = assign.shapes[entry.shape], dict(entry.table)
                cid = op_choice[entry.operation]
                if cid not in table:
                    return Violation(f"choice {cid} absent from duration table", entry.name)
                iv = table[cid]
                dur = st.ends[entry.operation].to_ticks() - st.starts[entry.operation].to_ticks()
                lo, hi = math.floor(iv.lower.nanoseconds), math.ceil(iv.upper.nanoseconds)
                if dur < lo or dur > hi:
                    return Violation(f"duration {dur}ns outside [{lo}, {hi}]ns", entry.name)
            case pg.law.Allowed():
                vals = tuple(op_choice[o] for o in entry.operations)
                if vals not in entry.tuples:
                    return Violation(f"disallowed tuple {vals}", entry.name)
            case pg.law.Precedence():
                st = assign.shapes[entry.shape]
                lhs = st.ends[entry.producer].to_ticks() - st.starts[entry.consumer].to_ticks()
                match entry.shift_scope:
                    case pg.law.ShiftScope.BOTH:
                        sh_d = op_shift[entry.producer] - op_shift[entry.consumer] + entry.distance
                        if sh_d < 0:
                            return Violation(f"illegal shift cut: {sh_d} < 0", entry.name)
                    case pg.law.ShiftScope.PRODUCER:
                        sh_d = op_shift[entry.producer] + entry.distance
                    case pg.law.ShiftScope.NONE:
                        sh_d = entry.distance
                rhs = sh_d * st.period.to_ticks()
                if lhs > rhs:
                    return Violation(f"precedence violated: {lhs} > {rhs}", entry.name)
            case pg.law.Capacity():
                st = assign.shapes[entry.shape]
                period, base, spans = st.period.to_ticks(), 0, list[DemandSpan]()
                for d in entry.demands:
                    owner = d.owner
                    if d.amount <= 0 or (
                        d.choice is not None and (owner is None or op_choice[owner] != d.choice)
                    ):
                        continue
                    if d.begin is None and not d.ends:
                        base += d.amount
                        continue
                    begin = 0 if d.begin is None else st.starts[d.begin].to_ticks()
                    end = d.end_tick(st, outer_map, period, begin)
                    if end > begin:
                        spans.append(DemandSpan(begin=begin, end=end, amount=d.amount))
                if base > entry.limit:
                    return Violation(f"full-period demand {base} > limit {entry.limit}", entry.name)
                peak = base + peak_load(spans, period=period if period > 0 else None)
                if peak > entry.limit:
                    return Violation(f"peak demand {peak} > limit {entry.limit}", entry.name)
    return None
