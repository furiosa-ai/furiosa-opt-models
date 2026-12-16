"""Schedule synthesis (`apply_assignment`): topological ordering, hoisting, tiling, prefetch."""

from __future__ import annotations

from ....ir.schedule import At, Each, Operand, Run, ScheduleIr, Step
from ...program import Assignment, Program
from . import epilogue, materialize, order, pipeline, project
from .epilogue import elide_loop_steps
from .materialize import materialize_schedule
from .order import PlanMap, RunPlan, lookup_plan, order_bundles, order_runs
from .pipeline import collect_shifted, pack_tuple, pipeline_each
from .project import LoopShift, hoisted_carry, make_loop_shift, project_run
from .shift import shift_nested_each

__all__ = [
    "PlanMap", "RunPlan", "apply_assignment", "epilogue", "materialize", "order",
    "pack_tuple", "pipeline", "project",
]  # fmt: skip


def apply_assignment(schedule: ScheduleIr, program: Program, assignment: Assignment) -> ScheduleIr:
    """Projects solved choices, tile widths, hoisting, start order, and shifts onto `schedule`."""
    plans: dict[tuple[str, str], RunPlan] = {}
    last_st = assignment.shapes[-1] if assignment.shapes else None
    for dec in assignment.operations:
        op = program.parameters.operations[dec.operation]
        out_name = program.parameters.tensors[int(op.output)].name
        choice = program.parameters.choices[dec.operation][int(dec.choice)]
        start = last_st.starts[dec.operation].to_ticks() if last_st else 0
        end = last_st.ends[dec.operation].to_ticks() if last_st else 0
        plan = RunPlan(choice, dec.shift, start, len(op.legal_units) == 2, op.inner_shift, end)
        plans[(op.named, out_name)] = plan
        plans.setdefault((op.named, ""), plan)
    layouts = {t.name: t for t in schedule.tensors}
    axis_cap = {ax.name: ax.capacity for ax in program.parameters.axes}
    count_bounds = {nm: b for _, nm, b in schedule.counts if b is not None}
    elided_binds, pbar = set[str](), program.parameters.compiler.pdma_forward_barrier

    def order_pre(items: list[Step]) -> tuple[Step, ...]:
        return order_bundles(tuple((s,) for s in items), plans, pdma_forward_barrier=pbar)

    def rewrite_block(
        steps: tuple[Step, ...], outer_var: str | None, cur_var: str | None,
        lshift: LoopShift | None = None, enclosing_res: frozenset[str] = frozenset(),
    ) -> tuple[tuple[Step, ...], Run | None, Run | None, dict[str, str]]:  # fmt: skip
        def rewrite_each(
            each: Each, req_exit: bool,
        ) -> tuple[
            tuple[Step, ...], tuple[Run | None, Run | None], tuple[str, str] | None
        ]:  # fmt: skip
            eff_outer = outer_var if outer_var is not None else each.var
            pre_steps, post_steps = list[Step](), list[Step]()
            if each.tile is not None:
                chosen_tile = each.tile
                cin, cout = hoisted_carry(each, plans, layouts)
                has_hc = cin is not None and cout is not None
                eff_init = (
                    cin.bind
                    if has_hc and cin is not None
                    else (each.init if each.init is not None else each.carry)
                )
                has_in_shift = False
                for child in each.body:
                    if isinstance(child, Run) and (plan := lookup_plan(plans, child)) is not None:
                        chosen_tile = plan.choice.tile if plan.choice.tile > 1 else chosen_tile
                        has_in_shift = has_in_shift or (plan.shift > 0 and plan.inner_shift)
                cap = axis_cap.get(each.axis)
                no_zero = eff_init not in ("Default::default()", "", "Carry::zero()")
                will_elide = (
                    cap is not None and cap <= chosen_tile and not has_in_shift
                    and (not each.has_carry or no_zero)
                )  # fmt: skip
                kept, post_hoisted = list[Step](), list[Run]()
                for child in each.body:
                    if isinstance(child, Run) and (plan := lookup_plan(plans, child)) is not None:
                        if child is cin or child is cout:
                            continue
                        outer_shift = (
                            outer_var is not None
                            and plan.shift > 0
                            and not plan.inner_shift
                            and lshift is not None
                            and lshift.loop_var in (outer_var, cur_var)
                            and child.bind in lshift.shifted_names
                        )
                        if not will_elide and (plan.choice.hoisted or outer_shift):
                            hoist_ls = lshift if outer_shift else None
                            sh_out = hoist_ls.loop_var if hoist_ls is not None else eff_outer
                            hr = project_run(child, plans, (sh_out, each.var), each.var, hoist_ls)
                            (post_hoisted if outer_shift else pre_steps).append(hr)
                            continue
                    kept.append(child)
                eff_carry = cin.bind if has_hc and cin is not None else each.carry
                raw_res = cout.operands[0].name if has_hc and cout is not None else each.result
                child_ls = (
                    lshift
                    if will_elide
                    else make_loop_shift(
                        each, tuple(kept), plans, (eff_carry, raw_res), outer_var is None
                    )
                )
                child_res = frozenset(project.unpack_names(raw_res))
                new_body, _, _, body_ren = rewrite_block(
                    tuple(kept), eff_outer, each.var, child_ls, child_res
                )
                post_steps.extend(order_runs(post_hoisted, plans, pdma_forward_barrier=pbar))
                eff_res = body_ren.get(raw_res, raw_res) if raw_res else raw_res
                if will_elide and not collect_shifted(new_body, plans, each.var):
                    same_c = not each.has_carry or eff_carry == eff_init
                    subs = {} if same_c else {eff_carry: eff_init}
                    e_body = elide_loop_steps(new_body, each.var, chosen_tile, subs, each.tile)
                    diff_b = bool(each.bind and eff_res and each.bind != eff_res)
                    ren = (each.bind, eff_res) if diff_b and each.bind and eff_res else None
                    if ren is not None:
                        elided_binds.add(ren[0])
                    return e_body, (cin, cout), ren
                if chosen_tile != each.tile:
                    new_body = elide_loop_steps(new_body, "", chosen_tile, {}, each.tile)
                upd = (
                    {
                        "tile": chosen_tile,
                        "body": new_body,
                        "init": eff_init,
                        "carry": eff_carry,
                        "result": eff_res,
                    }  # fmt: skip
                    if has_hc
                    else {"tile": chosen_tile, "body": new_body, "result": eff_res}
                )
                updated, final_b = each.model_copy(update=upd), None
                if shifted := collect_shifted(new_body, plans, each.var):
                    updated, prologues, epilogues, final_b = pipeline_each(
                        updated, shifted, False, req_exit
                    )
                    pre_steps.extend(prologues)
                    post_steps = [*epilogues, *post_steps]
                ren = (
                    (each.bind, final_b) if each.bind and final_b and each.bind != final_b else None
                )
                return (*order_pre(pre_steps), updated, *post_steps), (cin, cout), ren

            d_cin, d_cout = (
                hoisted_carry(each, plans, layouts) if outer_var is None else (None, None)
            )
            body_in = (
                tuple(s for s in each.body if s not in (d_cin, d_cout)) if d_cin else each.body
            )
            pre_carry = d_cin.bind if d_cin is not None else each.carry
            pre_res = d_cout.operands[0].name if d_cout is not None else each.result
            atomic_outer = (
                outer_var is not None and lshift is not None and lshift.loop_var == outer_var
                and each.bind in lshift.shifted_names
            )  # fmt: skip
            child_ls = (
                lshift if atomic_outer
                else make_loop_shift(each, body_in, plans, (pre_carry, pre_res), outer_var is None)
            )  # fmt: skip
            child_res = frozenset(project.unpack_names(pre_res))
            new_body, cin, cout, body_ren = rewrite_block(
                body_in, eff_outer, each.var, child_ls, child_res
            )
            if d_cin is not None and d_cout is not None:
                cin, cout = d_cin, d_cout
            base_bind, base_carry, base_res = each.bind, each.carry, each.result
            if base_res and base_res in body_ren:
                base_res = body_ren[base_res]
            base_init = each.init if each.init is not None else each.carry
            hoisted_store: Run | None = None
            if outer_var is None and cin is not None and cout is not None:
                init_nm = f"{cin.bind}_init"
                pre_steps.append(
                    cin.model_copy(
                        update={"bind": init_nm, "output": init_nm, "position": (At(step=0),)}
                    )
                )
                base_init, base_carry = init_nm, cin.bind
                if d_cout is not None:
                    d_res = d_cout.operands[0].name
                    base_res = body_ren.get(d_res, d_res)
                post_ops = (Operand(name=base_bind or "layer_out"), *cout.operands[1:])
                hoisted_store = cout.model_copy(
                    update={"position": (At(step=-1),), "operands": post_ops}
                )
                cin, cout = None, None
            upd = {"body": new_body, "init": base_init, "carry": base_carry, "result": base_res}
            updated, final_bind = each.model_copy(update=upd), None
            if shifted := collect_shifted(new_body, plans, each.var):
                cnt_b = count_bounds.get(each.count)
                pp = outer_var is not None and cnt_b is not None and cnt_b >= 2 and cnt_b % 2 == 0
                updated, prologues, epilogues, final_bind = pipeline_each(
                    updated, shifted, pp, req_exit
                )
                pre_steps.extend(prologues)
                post_steps.extend(epilogues)
                if hoisted_store is not None and final_bind is not None:
                    store_ops = (Operand(name=final_bind), *hoisted_store.operands[1:])
                    hoisted_store = hoisted_store.model_copy(update={"operands": store_ops})
            if atomic_outer and lshift is not None:
                updated, pre_steps = shift_nested_each(updated, lshift, pre_steps)
            if hoisted_store is not None:
                post_steps.append(hoisted_store)
            ren = (
                (each.bind, final_bind)
                if hoisted_store is None and each.bind and final_bind and each.bind != final_bind
                else None
            )
            return (*order_pre(pre_steps), updated, *post_steps), (None, None), ren

        out, bundles = list[Step](), list[tuple[Step, ...]]()
        carry_pair: tuple[Run | None, Run | None] = (None, None)
        renames: dict[str, str] = {}

        def flush() -> None:
            if bundles:
                out.extend(order_bundles(bundles, plans, pdma_forward_barrier=pbar))
                bundles.clear()

        for idx, step in enumerate(steps):
            if renames:
                step = elide_loop_steps((step,), "", 0, renames)[0]
            if isinstance(step, Run):
                bundles.append((project_run(step, plans, (outer_var, cur_var), None, lshift),))
            elif isinstance(step, Each):
                live_after = project.collect_uses(steps[idx + 1 :]) | enclosing_res
                req_exit = (
                    not step.has_init_carry and bool(step.bind)
                    and bool(frozenset(project.unpack_names(step.bind)) & live_after)
                )  # fmt: skip
                bundle, pair, ren = rewrite_each(step, req_exit)
                if pair[0] is not None and pair[1] is not None:
                    carry_pair = pair
                if ren is not None:
                    renames[ren[0]] = ren[1]
                bundles.append(bundle)
            else:
                flush()
                tb = rewrite_block(step.then_body, outer_var, cur_var, lshift, enclosing_res)[0]
                eb = rewrite_block(step.else_body, outer_var, cur_var, lshift, enclosing_res)[0]
                out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
        flush()
        return tuple(out), carry_pair[0], carry_pair[1], renames

    body, _, _, _ = rewrite_block(schedule.body, outer_var=None, cur_var=None)
    ts = (
        tuple(t for t in schedule.tensors if t.name not in elided_binds)
        if elided_binds else schedule.tensors
    )  # fmt: skip
    return materialize_schedule(
        schedule.model_copy(update={"tensors": ts, "body": body}), layouts, plans
    )
