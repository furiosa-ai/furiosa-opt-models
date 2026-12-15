"""Independent proof checker producing `Certified` schedules or `Violation` diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..ir.schedule import ScheduleIr, Step
from ..ir.visa import VisaIr
from ..machine import Machine
from ..result import Err, Ok, Result, collect
from ..structures.interval import DemandSpan, peak_load
from . import program as pg
from .cover import Violation, Violations, check_realization, regime_bodies, verify_cover
from .program.assignment import modulo_bounds
from .scope import check_scope
from .solver import Bounded, Optimal, RegimeProof, RegretBound

__all__ = [
    "Certified", "Violation", "Violations", "check_assignment",
    "check_realization", "check_scope", "verify",
]  # fmt: skip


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
    resolved, cert = pg.resolve_target(target), outcome.certificate

    def chk(ok: bool, reason: str, site: str) -> Result[None, Violations]:
        return Ok(None) if ok else Err(Violations.one(reason, site))

    cov_err = verify_cover(outcome.schedule, envelope, cert.regimes)
    scope_viols = check_scope(outcome.schedule, schedule)
    header_checks = (
        chk(cert.cover_complete, "envelope cover is incomplete", "certificate.cover_complete"),
        chk(
            0.0 <= cert.dual_lower <= cert.primal_upper + 1e-6,
            "invalid dual_lower bound",
            "certificate.dual_lower",
        ),
        chk(
            not isinstance(outcome, Optimal) or abs(cert.dual_lower - cert.primal_upper) <= 1e-4,
            "optimal outcome has nonzero duality gap",
            "certificate.dual_lower",
        ),  # fmt: skip
        Ok(None) if cov_err is None else Err(Violations((cov_err,))),
        Ok(None) if not scope_viols.items else Err(scope_viols),
    )
    if isinstance(hdr := collect(header_checks, Violations()), Err):
        return Err(hdr.error.items[0])

    layouts = {t.name: t for t in schedule.tensors}
    orig_sites, _, _ = pg.loops.collect_sites(schedule.body, schedule.counts, layouts)
    joined_visa = visa.join([site.run for site in orig_sites])
    bodies = regime_bodies(outcome.schedule.body)

    def check_regime(
        reg: RegimeProof, reg_body: tuple[Step, ...]
    ) -> Result[tuple[float, float], Violations]:
        eff: ScheduleIr | None = schedule
        if reg.splits and (eff := pg.spacetime.apply_splits(eff, reg.splits)) is None:
            return Err(Violations.one(f"illegal axis split {reg.splits}", "regime.splits"))
        if (
            reg.interchange
            and (eff := pg.spacetime.apply_interchange(eff, reg.interchange)) is None
        ):
            return Err(
                Violations.one(f"illegal interchange {reg.interchange}", "regime.interchange")
            )
        if reg.fission and (eff := pg.fission.apply_fission(eff, reg.fission)) is None:
            return Err(Violations.one(f"illegal fission cut {reg.fission}", "regime.fission"))
        prog = pg.build(
            eff, joined_visa, reg.envelope, resolved,
            pg.BuildOptions(floor_schedule=schedule, corner_targets=reg.corner_targets),
        )  # fmt: skip
        if (err := check_assignment(prog, reg.assignment)) is not None:
            return Err(Violations((err,)))
        emitted_reg = (
            outcome.schedule if len(bodies) == 1
            else outcome.schedule.model_copy(update={"body": reg_body})
        )  # fmt: skip
        if (real_v := check_realization(prog, reg.assignment, emitted_reg)).items:
            return Err(real_v)
        reg_floor = 1.0
        for s, st in enumerate(reg.assignment.shapes):
            fl_d = prog.objective.shape_floors[s][1].duration
            floor_min, period = math.floor(fl_d.nanoseconds), st.period.to_ticks()
            if period < floor_min:
                msg = f"period {period}ns below floor {floor_min}ns"
                return Err(Violations.one(msg, f"physical_floor.s{s}"))
            if prog.objective.target_duration(s).to_ticks() < floor_min:
                return Err(
                    Violations.one("corner target below physical floor", f"corner_target.s{s}")
                )
            fl_ns = fl_d.nanoseconds
            ratio = period / fl_ns if fl_ns > 0.0 else (math.inf if period else 1.0)
            reg_floor = max(reg_floor, ratio)
        finite = prog.objective.metric == pg.ObjectiveMetric.FINITE_EXECUTION_LATENCY
        layers, scale = (max(1, prog.objective.layers) if finite else 1), prog.objective.scale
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
        return Ok((reg_primal, reg_floor))

    match collect(
        (check_regime(reg, body) for reg, body in zip(cert.regimes, bodies, strict=True)),
        Violations(),
    ):
        case Err(viols):
            return Err(viols.items[0])
        case Ok(pairs):
            worst_primal = max((p for p, _ in pairs), default=0.0)
            worst_floor = max((f for _, f in pairs), default=1.0)

    if cert.primal_upper + 1e-3 < worst_primal:
        return Err(Violation("primal_upper below realized regret", "certificate.primal_upper"))
    if cert.dual_lower > worst_primal + 1e-3:
        return Err(Violation("dual_lower above realized regret", "certificate.dual_lower"))
    bound = RegretBound(min(cert.dual_lower, cert.primal_upper), cert.primal_upper)
    return Ok(Certified(outcome.schedule, bound, worst_floor, isinstance(outcome, Optimal)))


def check_assignment(prog: pg.Program, assign: pg.Assignment) -> Violation | None:
    """Checks domains, interval bounds, modulo bounds, and every law via `result.collect`."""
    n_ops, n_shapes = len(prog.parameters.operations), len(prog.parameters.shapes)
    if len(assign.operations) != n_ops:
        return Violation("operation assignment length mismatch", "assignment.operations")
    if len(assign.shapes) != n_shapes:
        return Violation("shape timing length mismatch", "assignment.shapes")
    op_choice, op_shift = dict[int, int](), dict[int, int]()
    for dec in assign.operations:
        chs, cid = prog.parameters.choices[dec.operation], int(dec.choice)
        if cid < 0 or cid >= len(chs):
            return Violation(f"choice {cid} out of range", f"op.{dec.operation}")
        if dec.shift < 0 or dec.shift > chs[cid].shift_max:
            return Violation(f"shift {dec.shift} out of range", f"op.{dec.operation}")
        op_choice[dec.operation], op_shift[dec.operation] = cid, dec.shift
    outer_shifts = [
        0 if prog.parameters.operations[i].inner_shift else op_shift[i] for i in range(n_ops)
    ]
    outer_map = {i: outer_shifts[i] for i in range(n_ops)}
    for s, st in enumerate(assign.shapes):
        if st.shape != s or len(st.starts) != n_ops or len(st.ends) != n_ops:
            return Violation("malformed shape timing", f"shape.{s}")
        period = st.period.to_ticks()
        starts, ends = [v.to_ticks() for v in st.starts], [v.to_ticks() for v in st.ends]
        for i in range(n_ops):
            if starts[i] < 0 or ends[i] < starts[i] or ends[i] > period:
                return Violation(f"interval [{starts[i]}, {ends[i]}] vs {period}", f"op.{i}.s{s}")
        pro, epi = st.prologue.to_ticks(), st.epilogue.to_ticks()
        exp_pro, exp_epi = modulo_bounds(period, starts, ends, outer_shifts)
        if (pro, epi) != (exp_pro, exp_epi):
            return Violation(
                f"modulo bounds ({pro}, {epi}) != ({exp_pro}, {exp_epi})", f"shape.{s}.modulo"
            )

    def fail(msg: str, site: str) -> Result[None, Violations]:
        return Err(Violations.one(msg, site))

    def check_law(entry: pg.law.Law) -> Result[None, Violations]:
        match entry:
            case pg.law.Duration():
                st, table = assign.shapes[entry.shape], dict(entry.table)
                cid = op_choice[entry.operation]
                if cid not in table:
                    return fail(f"choice {cid} absent from duration table", entry.name)
                iv = table[cid]
                dur = st.ends[entry.operation].to_ticks() - st.starts[entry.operation].to_ticks()
                lo, hi = math.floor(iv.lower.nanoseconds), math.ceil(iv.upper.nanoseconds)
                if dur < lo or dur > hi:
                    return fail(f"duration {dur}ns outside [{lo}, {hi}]ns", entry.name)
            case pg.law.Allowed():
                vals = tuple(op_choice[o] for o in entry.operations)
                if vals not in entry.tuples:
                    return fail(f"disallowed tuple {vals}", entry.name)
            case pg.law.Precedence():
                st = assign.shapes[entry.shape]
                lhs = st.ends[entry.producer].to_ticks() - st.starts[entry.consumer].to_ticks()
                match entry.shift_scope:
                    case pg.law.ShiftScope.BOTH:
                        sh_d = op_shift[entry.producer] - op_shift[entry.consumer] + entry.distance
                        if sh_d < 0:
                            return fail(f"illegal shift cut: {sh_d} < 0", entry.name)
                    case pg.law.ShiftScope.PRODUCER:
                        sh_d = op_shift[entry.producer] + entry.distance
                    case pg.law.ShiftScope.NONE:
                        sh_d = entry.distance
                rhs = sh_d * st.period.to_ticks()
                if lhs > rhs:
                    return fail(f"precedence violated: {lhs} > {rhs}", entry.name)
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
                    return fail(f"full-period demand {base} > limit {entry.limit}", entry.name)
                peak = base + peak_load(spans, period=period if period > 0 else None)
                if peak > entry.limit:
                    return fail(f"peak demand {peak} > limit {entry.limit}", entry.name)
        return Ok(None)

    match collect((check_law(entry) for entry in prog.laws), Violations()):
        case Ok():
            return None
        case Err(viols):
            return viols.items[0]
