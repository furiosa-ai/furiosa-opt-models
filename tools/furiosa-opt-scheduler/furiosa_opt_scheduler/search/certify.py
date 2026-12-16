"""Independent proof checker producing `Certified` schedules or `Violation` diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..cost import FloorScope
from ..ir.schedule import ScheduleIr, Step
from ..ir.visa import VisaIr
from ..machine import Machine
from ..result import Err, Ok, Result, collect
from ..structures.interval import DemandSpan, peak_load
from . import cover
from . import program as pg
from .cover import Violation, Violations, check_realization
from .program.assignment import modulo_bounds
from .scope import check_counts, check_scope
from .solver import Bounded, Optimal, RegimeProof, RegretBound

__all__ = [
    "Certified", "Violation", "Violations", "certify", "check_assignment",
    "check_realization", "check_scope",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class Certified:
    """Verified schedule carrying solver-reported regret bounds and proven physical floor ratio."""

    schedule: ScheduleIr
    solver_bound: RegretBound
    floor_ratio: float
    optimal: bool
    floor_scope: FloorScope = FloorScope.REALIZED

    @property
    def objective(self) -> RegretBound:
        return self.solver_bound


def certify(
    outcome: Optimal | Bounded, schedule: ScheduleIr, visa: VisaIr,
    envelope: pg.Envelope, target: Machine | pg.Target,
) -> Result[Certified, Violation]:  # fmt: skip
    """Independently proves legality and physical floors while reporting solver regret bounds."""
    resolved, cert = pg.resolve_target(target), outcome.certificate

    def chk(ok: bool, reason: str, site: str) -> Result[None, Violations]:
        return Ok(None) if ok else Err(Violations.one(reason, site))

    cov_err = cover.verify_cover(outcome.schedule, envelope, cert.regimes, source=schedule)
    br_err = pg.loops.branch_count_error(schedule, envelope)
    scope_viols = check_scope(outcome.schedule, schedule, include_counts=False)
    dual_ok = 0.0 <= cert.dual_lower <= cert.primal_upper + 1e-6
    opt_ok = not isinstance(outcome, Optimal) or abs(cert.dual_lower - cert.primal_upper) <= 1e-4
    header_checks = (
        chk(cert.cover_complete, "envelope cover is incomplete", "certificate.cover_complete"),
        chk(dual_ok, "invalid dual_lower bound", "certificate.dual_lower"),
        chk(opt_ok, "optimal outcome has nonzero duality gap", "certificate.dual_lower"),
        Ok(None) if br_err is None else Err(Violations.one(br_err[0], f"branch.{br_err[1]}")),
        Ok(None) if cov_err is None else Err(Violations((cov_err,))),
        Ok(None) if not scope_viols.items else Err(scope_viols),
    )
    if isinstance(hdr := collect(header_checks, Violations()), Err):
        return Err(hdr.error.items[0])

    orig_sites, _, _ = pg.loops.collect_sites(
        schedule.body, schedule.counts, {t.name: t for t in schedule.tensors}
    )
    joined_visa = visa.join([site.run for site in orig_sites])
    bodies = cover.regime_bodies(outcome.schedule.body)
    narrowed_list = cover.regime_narrowed(outcome.schedule.body)

    def check_regime(
        regime: RegimeProof, body: tuple[Step, ...], narrowed: dict[str, str | None]
    ) -> Result[tuple[float, float, FloorScope], Violations]:
        def fail(reason: str, site: str) -> Result[tuple[float, float, FloorScope], Violations]:
            return Err(Violations.one(reason, site))

        eff: ScheduleIr | None = pg.loops.prune_branches(schedule, regime.envelope, narrowed)
        if regime.splits and (eff := pg.spacetime.apply_splits(eff, regime.splits)) is None:
            return fail(f"illegal axis split {regime.splits}", "regime.splits")
        if regime.interchange and (
            eff := pg.spacetime.apply_interchange(eff, regime.interchange)
        ) is None:  # fmt: skip
            return fail(f"illegal interchange {regime.interchange}", "regime.interchange")
        if regime.fission and (eff := pg.fission.apply_fission(eff, regime.fission)) is None:
            return fail(f"illegal fission cut {regime.fission}", "regime.fission")
        opts = pg.BuildOptions(floor_schedule=schedule, corner_targets=regime.corner_targets)
        program = pg.build(eff, joined_visa, regime.envelope, resolved, opts)
        if (err := check_assignment(program, regime.assignment)) is not None:
            return Err(Violations((err,)))
        emitted = (
            outcome.schedule if len(bodies) == 1
            else outcome.schedule.model_copy(update={"body": body})
        )  # fmt: skip
        if (violations := check_realization(program, regime.assignment, emitted, eff)).items:
            return Err(violations)
        regime_floor = 1.0
        scopes = {bf.scope for _, bf in program.objective.shape_floors}
        regime_scope = FloorScope.LOGICAL if scopes == {FloorScope.LOGICAL} else FloorScope.REALIZED
        for idx, timing in enumerate(regime.assignment.shapes):
            bound_dur = program.objective.shape_floors[idx][1].duration
            floor_min, period = math.floor(bound_dur.nanoseconds), timing.period.to_ticks()
            if period < floor_min:
                return fail(f"period {period}ns < {floor_min}ns", f"physical_floor.s{idx}")
            if program.objective.target_duration(idx).to_ticks() < floor_min:
                return fail("corner target below physical floor", f"corner_target.s{idx}")
            floor_ns = bound_dur.nanoseconds
            ratio = period / floor_ns if floor_ns > 0.0 else (math.inf if period else 1.0)
            regime_floor = max(regime_floor, ratio)
        finite = program.objective.metric == pg.ObjectiveMetric.FINITE_EXECUTION_LATENCY
        layers, scale = (max(1, program.objective.layers) if finite else 1), program.objective.scale
        regime_primal = max(
            (
                math.ceil(
                    (tm.total_time(layers) if finite else tm.period).to_ticks() * scale
                    / max(1, layers * program.objective.target_duration(idx).to_ticks())
                ) / scale
                for idx, tm in enumerate(regime.assignment.shapes)
            ), default=0.0,
        )  # fmt: skip
        return Ok((regime_primal, regime_floor, regime_scope))

    r_it = zip(cert.regimes, bodies, narrowed_list, strict=True)
    match collect((check_regime(r, b, n) for r, b, n in r_it), Violations()):
        case Err(violations):
            return Err(violations.items[0])
        case Ok(triples):
            worst_primal = max((p for p, _, _ in triples), default=0.0)
            worst_floor = max((r for _, r, _ in triples), default=1.0)
            lo = FloorScope.LOGICAL
            f_sc = lo if {s for _, _, s in triples} == {lo} else FloorScope.REALIZED

    splits = tuple(sp for reg in cert.regimes for sp in reg.splits)
    if (cnt_viols := check_counts(outcome.schedule, schedule, splits)).items:
        return Err(cnt_viols.items[0])
    if cert.primal_upper + 1e-3 < worst_primal:
        return Err(Violation("primal_upper below realized regret", "certificate.primal_upper"))
    if cert.dual_lower > worst_primal + 1e-3:
        return Err(Violation("dual_lower above realized regret", "certificate.dual_lower"))
    opt = isinstance(outcome, Optimal)
    bd = RegretBound(min(cert.dual_lower, cert.primal_upper), cert.primal_upper)
    return Ok(Certified(outcome.schedule, bd, worst_floor, opt, f_sc))


def check_assignment(prog: pg.Program, assign: pg.Assignment) -> Violation | None:
    """Checks domains, interval bounds, modulo bounds, and every law via `result.collect`."""
    n_ops, n_shapes = len(prog.parameters.operations), len(prog.parameters.shapes)
    if (len(assign.operations), len(assign.shapes)) != (n_ops, n_shapes):
        return Violation("assignment length mismatch", "assignment")
    op_choice, op_shift = dict[int, int](), dict[int, int]()
    for dec in assign.operations:
        chs, cid = prog.parameters.choices[dec.operation], int(dec.choice)
        if cid < 0 or cid >= len(chs):
            return Violation(f"choice {cid} out of range", f"op.{dec.operation}")
        if dec.shift < 0 or dec.shift > chs[cid].shift_max:
            return Violation(f"shift {dec.shift} out of range", f"op.{dec.operation}")
        op_choice[dec.operation], op_shift[dec.operation] = cid, dec.shift
    ops_p = prog.parameters.operations
    outer_shifts = [0 if ops_p[i].inner_shift else op_shift[i] for i in range(n_ops)]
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
        if (pro, epi) != (exp := modulo_bounds(period, starts, ends, outer_shifts)):
            return Violation(f"modulo bounds ({pro}, {epi}) != {exp}", f"shape.{s}.modulo")

    def fail(msg: str, site: str) -> Result[None, Violations]:
        return Err(Violations.one(msg, site))

    def check_law(entry: pg.law.Law) -> Result[None, Violations]:
        match entry:
            case pg.law.Duration():
                st, table = assign.shapes[entry.shape], dict(entry.table)
                if (cid := op_choice[entry.operation]) not in table:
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
                p_in = prog.parameters.operations[entry.producer].inner_shift
                c_in = prog.parameters.operations[entry.consumer].inner_shift
                lhs = st.ends[entry.producer].to_ticks() - st.starts[entry.consumer].to_ticks()
                match entry.shift_scope:
                    case pg.law.ShiftScope.BOTH:
                        sh_d = op_shift[entry.producer] - op_shift[entry.consumer] + entry.distance
                        if sh_d < 0:
                            return fail(f"illegal shift cut: {sh_d} < 0", entry.name)
                    case pg.law.ShiftScope.PRODUCER:
                        if p_in and not c_in and op_shift[entry.consumer] > entry.distance:
                            return fail("illegal outer shift across inner producer", entry.name)
                        sh_d = op_shift[entry.producer] + entry.distance
                    case pg.law.ShiftScope.CONSUMER:
                        if (sh_d := -op_shift[entry.consumer] + entry.distance) < 0:
                            return fail(f"illegal shift cut: {sh_d} < 0", entry.name)
                    case pg.law.ShiftScope.NONE:
                        sh_d = entry.distance
                in_sc = entry.shift_scope in (pg.law.ShiftScope.PRODUCER, pg.law.ShiftScope.BOTH)
                if p_in and entry.distance == 0 and in_sc and (
                    st.starts[entry.producer].to_ticks() > st.starts[entry.consumer].to_ticks()
                ):  # fmt: skip
                    return fail("inner-shift consumer starts before producer", entry.name)
                if lhs > (rhs := sh_d * st.period.to_ticks()):
                    return fail(f"precedence violated: {lhs} > {rhs}", entry.name)
            case pg.law.Capacity():
                st, is_mem = assign.shapes[entry.shape], pg.ResourceId(entry.resource).is_memory
                period, base, spans = st.period.to_ticks(), 0, list[DemandSpan]()
                for d in entry.demands:
                    if d.amount <= 0 or (
                        d.choice is not None and (d.owner is None or op_choice[d.owner] != d.choice)
                    ):
                        continue
                    if d.begin is None and not d.begins and not d.ends:
                        base += d.amount
                        continue
                    begin = (
                        min(st.starts[k].to_ticks() for k in d.begins) if d.begins
                        else (0 if d.begin is None else st.starts[d.begin].to_ticks())
                    )  # fmt: skip
                    if (end := d.end_tick(st, outer_map, period, begin)) > begin:
                        spans.append(DemandSpan(begin=begin, end=end, amount=d.amount))
                    elif is_mem and d.amount > entry.limit:
                        return fail(f"zero-tick {d.amount} > {entry.limit}", entry.name)
                if base > entry.limit:
                    return fail(f"full-period demand {base} > limit {entry.limit}", entry.name)
                if (peak := base + peak_load(spans, period=period or None)) > entry.limit:
                    return fail(f"peak demand {peak} > limit {entry.limit}", entry.name)
        return Ok(None)

    match collect((check_law(entry) for entry in prog.laws), Violations()):
        case Ok():
            et = pg.boundary.check_edge_transfers(prog, assign)
            return Violation(et[0], et[1]) if et is not None else None
        case Err(viols):
            return viols.items[0]
