"""Typed 5-axis `Derivation` builder replaying solved `Assignment`s via `ir.schedule.rewrite`."""

from __future__ import annotations

from ...ir import schedule as sc
from ...ir.mapping import Broadcast, Modulo, Pair, Stride
from ...ir.schedule import layout as ly
from ...ir.schedule import lower as lw
from ...ir.schedule import rewrite as rw
from ...ir.schedule.format import strip_pipeline_suffix
from ...ir.schedule.transfer_rules import same_layout
from ...ir.work import ComputeUnit, MemorySpace
from ...result import Err, Ok
from ..program import Assignment, Program
from ..program import boundary as bd
from ..program import coalesce as cl
from ..program import projection as pj
from . import plans as pl
from .plans import PlanMap, RunPlan, is_shifted_each, lookup_plan, loop_shifts

__all__ = [
    "PlanMap", "RunPlan", "apply_assignment", "is_shifted_each",
    "lookup_plan", "loop_shifts", "lower_derivation",
]  # fmt: skip


def lower_derivation(
    source: sc.ScheduleIr, program: Program, assignment: Assignment
) -> tuple[sc.ScheduleIr, tuple[rw.Rewrite, ...]]:
    """Constructs a typed 5-axis `Derivation` from `assignment` and replays it via `rewrite`."""
    plans = pl.build_plans(program, assignment)
    bounds = {ax.name: ax.capacity for ax in program.parameters.axes}
    machine, pbar = program.parameters.machine, program.parameters.compiler.pdma_forward_barrier
    count_bounds = {nm: b for _, nm, b in source.counts if b is not None}
    orig_layouts, cur, rules = {t.name: t for t in source.tensors}, source, list[rw.Rewrite]()

    def emit(rule: rw.Rewrite) -> None:
        nonlocal cur
        if isinstance(res := rw.apply(cur, rule, machine, bounds=bounds), Err):
            raise ValueError(f"derivation {res.error.rule} failed: {res.error.reason}")
        cur, _ = res.value, rules.append(rule)

    flat_runs = pl.flat_runs
    tiled_idx, elide_idx = dict[str, int](), dict[str, int]()
    seen_each: dict[tuple[str, str], int] = {}

    def emit_tiles(steps: tuple[sc.Step, ...]) -> None:
        for s in steps:
            if isinstance(s, sc.Each):
                if s.tile is not None:
                    idx, chosen = tiled_idx.get(s.axis, 0), s.tile
                    tiled_idx[s.axis] = idx + 1
                    for r in s.body:
                        if isinstance(r, sc.Run) and (p := lookup_plan(plans, r)):
                            chosen = p.choice.tile if p.choice.tile > 1 else chosen
                    if chosen != s.tile:
                        emit(rw.Tile(s.axis, chosen, idx))
                emit_tiles(s.body)
            elif not isinstance(s, sc.Run):
                emit_tiles((*s.then_body, *s.else_body))

    emit_tiles(cur.body)

    def hoist_carry(each: sc.Each) -> None:
        cin, cout = pj.hoisted_carry(each, pl.hoisted_set(each.body, plans), orig_layouts)
        if cin and cout:
            emit(rw.Hoist(cin.bind, each.axis, store=cout.bind))

    def emit_hoist_elide(steps: tuple[sc.Step, ...], outer_u: sc.Each | None) -> None:
        for s in steps:
            if isinstance(s, sc.Each):
                if s.tile is not None:
                    idx = elide_idx.get(s.axis, 0)
                    emit_hoist_elide(s.body, None)
                    hoist_carry(pl.find_each(cur, s.axis, s.var, idx) or s)
                    live_e = pl.find_each(cur, s.axis, s.var, idx) or s
                    has_in_sh = any(
                        isinstance(x, sc.Run) and (p := lookup_plan(plans, x)) is not None
                        and p.shift > 0 and p.inner_shift for x in live_e.body
                    )  # fmt: skip
                    eff_i = live_e.init or live_e.carry
                    if (
                        (cap := bounds.get(live_e.axis)) is not None and cap <= (live_e.tile or 0)
                        and not has_in_sh and (not live_e.has_carry or not lw.has_zero_init(eff_i))
                    ):  # fmt: skip
                        emit(rw.Elide(live_e.axis, idx))
                    else:
                        elide_idx[s.axis] = idx + 1
                        for b in pl.hoist_candidates(live_e, plans, outer_u is not None):
                            emit(rw.Hoist(b, live_e.axis))
                else:
                    emit_hoist_elide(s.body, s)
                    if outer_u is None and (top_e := pl.find_each(cur, s.axis, s.var)):
                        hoist_carry(top_e)
            elif not isinstance(s, sc.Run):
                emit_hoist_elide((*s.then_body, *s.else_body), outer_u)

    emit_hoist_elide(cur.body, None)
    prot, done_res, done_route = pj.protected_tensors(cur), set[str](), set[str]()
    for s in tuple(flat_runs(cur.body)):
        if (p := lookup_plan(plans, s)) is None:
            continue
        base_out = s.output if s.output in orig_layouts else strip_pipeline_suffix(s.output)
        if base_out not in done_res:
            done_res.add(base_out)
            orig_t = orig_layouts.get(base_out)
            if (new_t := pj.choose_tensor(p.choice, orig_t, prot)) is not None:
                on_chip = isinstance(new_t, ly.DmTensor | ly.TrfTensor | ly.VrfTensor)
                sl = new_t.slice if on_chip else None
                sf = (
                    sl.modulo if isinstance(sl, Modulo)
                    else sl.left.modulo if isinstance(sl, Pair) and isinstance(sl.left, Modulo)
                    else sl.size if isinstance(sl, Broadcast) else 0
                )  # fmt: skip
                sf_r = (
                    rw.apply(cur, rw.SliceFactor(base_out, sf), machine, bounds=bounds)
                    if type(orig_t) is type(new_t) and sf >= 1 and (sf & (sf - 1)) == 0 else None
                )  # fmt: skip
                if (
                    isinstance(orig_t, ly.HbmTensor) and isinstance(new_t, ly.HbmTensor)
                    and isinstance(new_t.element, Stride) and new_t.element.inner == orig_t.element
                ):  # fmt: skip
                    emit(rw.HbmLayout(base_out, new_t.element.stride))
                elif isinstance(sf_r, Ok) and any(
                    t.name == base_out and t == new_t for t in sf_r.value.tensors
                ):
                    emit(rw.SliceFactor(base_out, sf))
                else:
                    lay = new_t if p.choice.mapping is not None else None
                    emit(rw.Residency(base_out, pj.layout_memory(new_t), lay))
                    if (
                        isinstance(orig_t, ly.DmTensor) and isinstance(new_t, ly.HbmTensor)
                        and isinstance(orig_layouts.get(f"{base_out}_scales"), ly.DmTensor)
                    ):  # fmt: skip
                        emit(rw.Residency(f"{base_out}_scales", MemorySpace.HBM))
        if (
            s.bind not in done_route and not bd.is_identity_choice(p.choice)
            and not pj.needs_hbm_multicast(s, p.choice, orig_layouts)
        ):  # fmt: skip
            done_route.add(s.bind)
            if (new_m := pj.choose_method(s, p.choice, p.dual_unit)) != s.method:
                emit(rw.Route(s.bind, new_m))
    handled: set[tuple[str, str]] = set()
    if active_edges := bd.active_edge_transfers(program, assignment, orig_layouts):
        runs_now = flat_runs(cur.body)
        defined = {t.name for t in cur.tensors} | {r.bind for r in runs_now}
        for op_u, op_v, _, dst_t, bt in active_edges:
            tmap = {t.name: t for t in cur.tensors}
            for pr in (r for r in runs_now if r.named == op_u.named):
                p_names = {pr.bind, *pr.all_outputs()}
                for cr in runs_now:
                    if cr.named != op_v.named or (pr.bind, cr.bind) in handled:
                        continue
                    src_nm = next((o.name for o in cr.operands if o.name in p_names), None)
                    if src_nm is None or (cur_src := tmap.get(src_nm)) is None:
                        continue
                    tgt, src_sz = dst_t, cur_src.axis_sizes()
                    for ax, old in tgt.axis_sizes().items():
                        if (nw := src_sz.get(ax)) is not None and nw != old:
                            tgt = tgt.rescale(ax, old, nw)
                    if same_layout(cur_src, tgt):
                        continue
                    xf_nm, k_i = f"{src_nm}_to_{cr.bind}", 0
                    while xf_nm in defined:
                        xf_nm, k_i = f"{src_nm}_to_{cr.bind}_{k_i}", k_i + 1
                    pc = lookup_plan(plans, cr)
                    m = bd.plan_method(bt.plan, pc.choice.unit if pc else ComputeUnit.MAIN)
                    dst_n = tgt.model_copy(update={"name": xf_nm})
                    emit(rw.InsertTransfer(pr.bind, cr.bind, xf_nm, dst_n, m))
                    defined.add(xf_nm)
                    handled.add((pr.bind, cr.bind))

    def emit_coal(rule: rw.Rewrite) -> None:
        if not (isinstance(rule, rw.InsertTransfer) and (rule.producer, rule.consumer) in handled):
            emit(rule)

    cl.emit_input_transfers(cur, {k: p.choice for k, p in plans.items()}, machine, emit_coal)
    for s in tuple(flat_runs(cur.body)):
        if (p := lookup_plan(plans, s)) is not None and bd.is_identity_choice(p.choice):
            emit(rw.RemoveTransfer(s.bind))

    def emit_temporal(steps: tuple[sc.Step, ...], is_outer: bool, enc_res: frozenset[str]) -> None:
        for idx, s in enumerate(steps):
            if isinstance(s, sc.Each):
                k, e_idx = (s.axis, s.var), seen_each.get((s.axis, s.var), 0)
                seen_each[k] = e_idx + 1
                emit_temporal(s.body, False, frozenset(lw.unpack_names(s.result)))
                live_e = pl.find_each(cur, s.axis, s.var, e_idx) or s
                live_after = lw.collect_uses(steps[idx + 1 :]) | enc_res
                req_exit = (
                    not live_e.has_init_carry and bool(live_e.bind)
                    and bool(frozenset(lw.unpack_names(live_e.bind)) & live_after)
                )  # fmt: skip
                if (
                    (not is_outer and live_e.tile is None and is_shifted_each(live_e, plans))
                    or not (specs := loop_shifts(live_e, plans, is_outer))
                ):  # fmt: skip
                    continue
                if pl.can_pingpong(live_e, specs, plans, count_bounds, is_outer):
                    bs = tuple(b for b, _ in specs)
                    emit(rw.PingPong(bs[0], 2, axis=live_e.axis, binds=bs))
                else:
                    emit(rw.ModuloShift(
                        specs[0][0], max(o for _, o in specs), live_e.axis, specs, req_exit
                    ))  # fmt: skip
            elif not isinstance(s, sc.Run):
                emit_temporal((*s.then_body, *s.else_body), is_outer, enc_res)

    emit_temporal(cur.body, True, frozenset())
    for s in tuple(flat_runs(cur.body)):
        if (p := lookup_plan(plans, s)) and pj.needs_hbm_multicast(s, p.choice, orig_layouts):
            emit(rw.Route(s.bind, sc.HbmMulticastMethod()))
            dt = orig_layouts.get(strip_pipeline_suffix(s.output))
            if isinstance(dt, ly.TrfTensor | ly.VrfTensor) and p.choice.unit != ComputeUnit.MAIN:
                emit(rw.Route(s.bind, sc.DirectMethod(tu=p.choice.unit)))
    meta = pl.step_meta_map(plans, assignment)

    def emit_reorder(steps: tuple[sc.Step, ...], scope: str) -> None:
        seg: list[sc.Step] = []

        def flush() -> None:
            if len(seg) >= 2 and (
                des := lw.order_steps(tuple((x,) for x in seg), meta, pdma_forward_barrier=pbar)
            ) != tuple(seg):
                emit(rw.Reorder(scope, tuple(lw.step_key(x) for x in des)))
            seg.clear()

        for s in steps:
            if isinstance(s, sc.Each | sc.Run):
                if isinstance(s, sc.Each):
                    emit_reorder(s.body, s.axis)
                seg.append(s)
            else:
                flush()
                emit_reorder(s.then_body, "")
                emit_reorder(s.else_body, "")
        flush()

    emit_reorder(cur.body, "")
    return cur, tuple(rules)


def apply_assignment(sched: sc.ScheduleIr, prog: Program, assign: Assignment) -> sc.ScheduleIr:
    """Projects solved `assign` onto `sched` via typed forward `Derivation` replay."""
    return lower_derivation(sched, prog, assign)[0]
