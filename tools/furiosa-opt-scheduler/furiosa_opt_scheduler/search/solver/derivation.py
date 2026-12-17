"""Typed 5-axis `Derivation` builder replaying solved `Assignment`s via `ir.schedule.rewrite`."""

from __future__ import annotations

from ...ir.schedule import DirectMethod, Each, HbmMulticastMethod, Run, ScheduleIr, Step
from ...ir.schedule import lower as lw
from ...ir.schedule import rewrite as rw
from ...ir.schedule.format import strip_pipeline_suffix
from ...ir.schedule.layout import DmTensor, HbmTensor, TrfTensor, VrfTensor
from ...ir.work import ComputeUnit, MemorySpace
from ...result import Err
from ..program import Assignment, Program
from ..program import coalesce as cl
from ..program import projection as pj
from . import plans as pl
from .plans import PlanMap, RunPlan, is_shifted_each, lookup_plan, loop_shifts

__all__ = [
    "PlanMap", "RunPlan", "apply_assignment", "is_shifted_each",
    "lookup_plan", "loop_shifts", "lower_derivation",
]  # fmt: skip


def lower_derivation(
    source: ScheduleIr, program: Program, assignment: Assignment
) -> tuple[ScheduleIr, tuple[rw.Rewrite, ...]]:
    """Constructs a typed 5-axis `Derivation` from `assignment` and replays it via `rewrite`."""
    plans = pl.build_plans(program, assignment)
    bounds = {ax.name: ax.capacity for ax in program.parameters.axes}
    machine, pbar = program.parameters.machine, program.parameters.compiler.pdma_forward_barrier
    count_bounds = {nm: b for _, nm, b in source.counts if b is not None}
    orig_layouts = {t.name: t for t in source.tensors}
    cur, rules = source, list[rw.Rewrite]()

    def emit(rule: rw.Rewrite) -> None:
        nonlocal cur
        res = rw.apply(cur, rule, machine, bounds=bounds)
        if isinstance(res, Err):
            raise ValueError(f"derivation {res.error.rule} failed: {res.error.reason}")
        cur = res.value
        rules.append(rule)

    tiled_idx: dict[str, int] = {}

    def emit_tiles(steps: tuple[Step, ...]) -> None:
        for s in steps:
            if isinstance(s, Each):
                if s.tile is not None:
                    idx = tiled_idx.get(s.axis, 0)
                    tiled_idx[s.axis] = idx + 1
                    chosen = s.tile
                    for ch_s in s.body:
                        if isinstance(ch_s, Run) and (p := lookup_plan(plans, ch_s)) is not None:
                            chosen = p.choice.tile if p.choice.tile > 1 else chosen
                    if chosen != s.tile:
                        emit(rw.Tile(s.axis, chosen, idx))
                emit_tiles(s.body)
            elif not isinstance(s, Run):
                emit_tiles(s.then_body)
                emit_tiles(s.else_body)

    emit_tiles(cur.body)

    elide_idx: dict[str, int] = {}

    def emit_hoist_elide(steps: tuple[Step, ...], outer_untiled: Each | None) -> None:
        for s in steps:
            if isinstance(s, Each):
                if s.tile is not None:
                    idx = elide_idx.get(s.axis, 0)
                    emit_hoist_elide(s.body, None)
                    live_e = pl.find_each(cur, s.axis, s.var, idx) or s
                    h_set = pl.hoisted_set(live_e.body, plans)
                    cin, cout = pj.hoisted_carry(live_e, h_set, orig_layouts)
                    if cin is not None and cout is not None:
                        emit(rw.Hoist(cin.bind, live_e.axis, store=cout.bind))
                        live_e = pl.find_each(cur, s.axis, s.var, idx) or live_e
                    has_in_sh = any(
                        isinstance(x, Run) and (p := lookup_plan(plans, x)) is not None
                        and p.shift > 0 and p.inner_shift for x in live_e.body
                    )  # fmt: skip
                    cap = bounds.get(live_e.axis)
                    eff_init = live_e.init if live_e.init is not None else live_e.carry
                    if (
                        cap is not None and cap <= (live_e.tile or 0) and not has_in_sh
                        and (not live_e.has_carry or not lw.has_zero_init(eff_init))
                    ):  # fmt: skip
                        emit(rw.Elide(live_e.axis, idx))
                    else:
                        elide_idx[s.axis] = idx + 1
                        for bind in pl.hoist_candidates(live_e, plans, outer_untiled is not None):
                            emit(rw.Hoist(bind, live_e.axis))
                else:
                    emit_hoist_elide(s.body, s)
                    if outer_untiled is None and (top_e := pl.find_each(cur, s.axis, s.var)):
                        h_set = pl.hoisted_set(top_e.body, plans)
                        cin, cout = pj.hoisted_carry(top_e, h_set, orig_layouts)
                        if cin is not None and cout is not None:
                            emit(rw.Hoist(cin.bind, top_e.axis, store=cout.bind))
            elif not isinstance(s, Run):
                emit_hoist_elide(s.then_body, outer_untiled)
                emit_hoist_elide(s.else_body, outer_untiled)

    emit_hoist_elide(cur.body, None)

    prot, done_res, done_route = pj.protected_tensors(cur), set[str](), set[str]()

    def emit_mat(steps: tuple[Step, ...]) -> None:
        for s in steps:
            if isinstance(s, Run):
                if (p := lookup_plan(plans, s)) is None:
                    continue
                base_out = s.output if s.output in orig_layouts else strip_pipeline_suffix(s.output)
                if base_out not in done_res:
                    done_res.add(base_out)
                    orig_t = orig_layouts.get(base_out)
                    if (new_t := pj.choose_tensor(p.choice, orig_t, prot)) is not None:
                        lay = new_t if p.choice.mapping is not None else None
                        emit(rw.Residency(base_out, pj.layout_memory(new_t), lay))
                        if (
                            isinstance(orig_t, DmTensor) and isinstance(new_t, HbmTensor)
                            and isinstance(orig_layouts.get(f"{base_out}_scales"), DmTensor)
                        ):  # fmt: skip
                            emit(rw.Residency(f"{base_out}_scales", MemorySpace.HBM))
                if s.bind not in done_route and not pj.needs_hbm_multicast(
                    s, p.choice, orig_layouts
                ):
                    done_route.add(s.bind)
                    if (new_m := pj.choose_method(s, p.choice, p.dual_unit)) != s.method:
                        emit(rw.Route(s.bind, new_m))
            elif isinstance(s, Each):
                emit_mat(s.body)
            else:
                emit_mat(s.then_body)
                emit_mat(s.else_body)

    emit_mat(cur.body)
    cl.emit_input_transfers(cur, {k: p.choice for k, p in plans.items()}, machine, emit)

    seen_each: dict[tuple[str, str], int] = {}

    def emit_temporal(
        steps: tuple[Step, ...], is_outer: bool, enclosing_res: frozenset[str]
    ) -> None:
        for idx, s in enumerate(steps):
            if isinstance(s, Each):
                k = (s.axis, s.var)
                e_idx = seen_each.get(k, 0)
                seen_each[k] = e_idx + 1
                emit_temporal(s.body, False, frozenset(lw.unpack_names(s.result)))
                live_e = pl.find_each(cur, s.axis, s.var, e_idx) or s
                live_after = lw.collect_uses(steps[idx + 1 :]) | enclosing_res
                req_exit = (
                    not live_e.has_init_carry and bool(live_e.bind)
                    and bool(frozenset(lw.unpack_names(live_e.bind)) & live_after)
                )  # fmt: skip
                if not is_outer and live_e.tile is None and is_shifted_each(live_e, plans):
                    continue
                if not (specs := loop_shifts(live_e, plans, is_outer)):
                    continue
                if pl.can_pingpong(live_e, specs, plans, count_bounds, is_outer):
                    binds = tuple(b for b, _ in specs)
                    emit(rw.PingPong(binds[0], 2, axis=live_e.axis, binds=binds))
                else:
                    emit(rw.ModuloShift(
                        specs[0][0], max(off for _, off in specs), live_e.axis, specs, req_exit
                    ))  # fmt: skip
            elif not isinstance(s, Run):
                emit_temporal(s.then_body, is_outer, enclosing_res)
                emit_temporal(s.else_body, is_outer, enclosing_res)

    emit_temporal(cur.body, True, frozenset())

    def emit_multicast(steps: tuple[Step, ...]) -> None:
        for s in steps:
            if isinstance(s, Run):
                if (p := lookup_plan(plans, s)) is not None and pj.needs_hbm_multicast(
                    s, p.choice, orig_layouts
                ):
                    emit(rw.Route(s.bind, HbmMulticastMethod()))
                    dst_t = orig_layouts.get(strip_pipeline_suffix(s.output))
                    if (
                        isinstance(dst_t, TrfTensor | VrfTensor)
                        and p.choice.unit != ComputeUnit.MAIN
                    ):
                        emit(rw.Route(s.bind, DirectMethod(tu=p.choice.unit)))
            elif isinstance(s, Each):
                emit_multicast(s.body)
            else:
                emit_multicast(s.then_body)
                emit_multicast(s.else_body)

    emit_multicast(cur.body)

    per_t = assignment.shapes[-1].period.to_ticks() if assignment.shapes else 0
    meta = {
        k: lw.StepMeta(p.start, p.end, p.shift, 0 if p.inner_shift else per_t)
        for k, p in plans.items()
    }

    def emit_reorder(steps: tuple[Step, ...], scope: str) -> None:
        seg: list[Step] = []

        def flush() -> None:
            if len(seg) >= 2:
                desired = lw.order_steps(tuple((x,) for x in seg), meta, pdma_forward_barrier=pbar)
                if desired != tuple(seg):
                    emit(rw.Reorder(scope, tuple(lw.step_key(x) for x in desired)))
            seg.clear()

        for s in steps:
            if isinstance(s, Each):
                emit_reorder(s.body, s.axis)
                seg.append(s)
            elif isinstance(s, Run):
                seg.append(s)
            else:
                flush()
                emit_reorder(s.then_body, "")
                emit_reorder(s.else_body, "")
        flush()

    emit_reorder(cur.body, "")
    return cur, tuple(rules)


def apply_assignment(schedule: ScheduleIr, program: Program, assignment: Assignment) -> ScheduleIr:
    """Projects solved `assignment` onto `schedule` via typed forward `Derivation` replay."""
    return lower_derivation(schedule, program, assignment)[0]
