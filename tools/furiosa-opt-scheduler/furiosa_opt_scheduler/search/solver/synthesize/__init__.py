"""Schedule synthesis (`apply_assignment`): topological ordering, hoisting, tiling, prefetch."""

from __future__ import annotations

from collections.abc import Mapping

from ....ir.schedule import At, Each, Index, Operand, Position, Run, ScheduleIr, Step
from ....ir.schedule import layout as ly
from ...program import Assignment, Program, loops
from . import epilogue, order, pipeline
from .order import PlanMap, RunPlan, lookup_plan, order_bundles, order_runs
from .pipeline import ShiftedRun, pack_tuple, pipeline_each

__all__ = [
    "PlanMap", "RunPlan", "apply_assignment", "epilogue", "order", "pack_tuple", "pipeline",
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
        plan = RunPlan(choice, dec.shift, start, len(op.legal_units) == 2)
        plans[(op.named, out_name)] = plan
        plans.setdefault((op.named, ""), plan)
    layouts = {t.name: t for t in schedule.tensors}

    def rewrite_block(
        steps: tuple[Step, ...], outer_var: str | None
    ) -> tuple[tuple[Step, ...], Run | None, Run | None]:
        def rewrite_each(
            each: Each,
        ) -> tuple[Each, tuple[Run, ...], tuple[Step, ...], tuple[Run | None, Run | None]]:
            eff_outer = outer_var if outer_var is not None else each.var
            pre_runs, post_steps = list[Run](), list[Step]()
            if each.tile is not None:
                chosen_tile = each.tile
                cin, cout = hoisted_carry(each, plans, layouts)
                kept, post_hoisted = list[Step](), list[Run]()
                for child in each.body:
                    if isinstance(child, Run) and (plan := lookup_plan(plans, child)) is not None:
                        chosen_tile = plan.choice.tile if plan.choice.tile > 1 else chosen_tile
                        if child is cin or child is cout:
                            continue
                        if plan.choice.hoisted or (outer_var is not None and plan.shift > 0):
                            hr = project_run(child, plans, eff_outer, drop_var=each.var)
                            (post_hoisted if plan.shift > 0 else pre_runs).append(hr)
                            continue
                    kept.append(child)
                new_body, _, _ = rewrite_block(tuple(kept), eff_outer)
                post_steps.extend(order_runs(post_hoisted, plans))
                if cin is not None and cout is not None:
                    upd = {
                        "tile": chosen_tile, "body": new_body, "init": cin.bind,
                        "carry": cin.bind, "result": cout.operands[0].name,
                    }  # fmt: skip
                    updated = each.model_copy(update=upd)
                else:
                    updated = each.model_copy(update={"tile": chosen_tile, "body": new_body})
                if outer_var is None and (shifted := collect_shifted(new_body, plans)):
                    updated, prologues, epilogues, _ = pipeline_each(updated, shifted)
                    pre_runs.extend(prologues)
                    post_steps = [*epilogues, *post_steps]
                return updated, tuple(pre_runs), tuple(post_steps), (cin, cout)

            d_cin, d_cout = (
                hoisted_carry(each, plans, layouts) if outer_var is None else (None, None)
            )
            body_in = (
                tuple(s for s in each.body if s not in (d_cin, d_cout)) if d_cin else each.body
            )
            new_body, cin, cout = rewrite_block(body_in, eff_outer)
            if d_cin is not None and d_cout is not None:
                cin, cout = d_cin, d_cout
            base_bind, base_carry, base_res = each.bind, each.carry, each.result
            base_init = each.init if each.init is not None else each.carry
            hoisted_store: Run | None = None
            if outer_var is None and cin is not None and cout is not None:
                init_nm = f"{cin.bind}_init"
                pre_runs.append(
                    cin.model_copy(
                        update={"bind": init_nm, "output": init_nm, "position": (At(step=0),)}
                    )
                )
                base_init, base_carry = init_nm, cin.bind
                base_res = d_cout.operands[0].name if d_cout is not None else base_res
                post_ops = (Operand(name=base_bind or "layer_out"), *cout.operands[1:])
                hoisted_store = cout.model_copy(
                    update={"position": (At(step=-1),), "operands": post_ops}
                )
                cin, cout = None, None
            upd = {"body": new_body, "init": base_init, "carry": base_carry, "result": base_res}
            updated = each.model_copy(update=upd)
            if outer_var is None and (shifted := collect_shifted(new_body, plans)):
                updated, prologues, epilogues, final_bind = pipeline_each(updated, shifted)
                pre_runs.extend(prologues)
                post_steps.extend(epilogues)
                if hoisted_store is not None and final_bind is not None:
                    store_ops = (Operand(name=final_bind), *hoisted_store.operands[1:])
                    hoisted_store = hoisted_store.model_copy(update={"operands": store_ops})
            if hoisted_store is not None:
                post_steps.append(hoisted_store)
            return updated, tuple(pre_runs), tuple(post_steps), (cin, cout)

        out, bundles = list[Step](), list[tuple[Step, ...]]()
        carry_pair: tuple[Run | None, Run | None] = (None, None)

        def flush() -> None:
            if bundles:
                out.extend(order_bundles(bundles, plans))
                bundles.clear()

        for step in steps:
            if isinstance(step, Run):
                bundles.append((project_run(step, plans, outer_var, drop_var=None),))
            elif isinstance(step, Each):
                rewritten, pre_runs, post_steps, pair = rewrite_each(step)
                if pair[0] is not None and pair[1] is not None:
                    carry_pair = pair
                bundles.append((*order_runs(pre_runs, plans), rewritten, *post_steps))
            else:
                flush()
                tb, _, _ = rewrite_block(step.then_body, outer_var)
                eb, _, _ = rewrite_block(step.else_body, outer_var)
                out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
        flush()
        return tuple(out), carry_pair[0], carry_pair[1]

    body, _, _ = rewrite_block(schedule.body, outer_var=None)
    return schedule.model_copy(update={"body": body})


def hoisted_carry(
    each: Each, plans: PlanMap, layouts: Mapping[str, ly.Tensor]
) -> tuple[Run | None, Run | None]:
    """Finds a hoisted `(load, store)` carry pair inside loop `each`."""
    cin, cout = None, None
    for step in each.body:
        if not isinstance(step, Run) or not (p := lookup_plan(plans, step)) or not p.choice.hoisted:
            continue
        ops = step.operands
        if loops.is_load(step, layouts) and len(ops) == 1 and ops[0].name == each.carry:
            cin = step
        elif (
            loops.is_store(step, layouts)
            and step.bind == each.result
            and len(ops) == 2 and ops[1].name == each.carry
        ):  # fmt: skip
            cout = step
    return (cin, cout) if cin is not None and cout is not None else (None, None)


def collect_shifted(steps: tuple[Step, ...], plans: PlanMap) -> tuple[ShiftedRun, ...]:
    """Collects all `Run` nodes whose solved modulo shift is strictly positive."""
    out: list[ShiftedRun] = []
    for step in steps:
        if isinstance(step, Run):
            if (p := lookup_plan(plans, step)) is not None and p.shift > 0:
                out.append(ShiftedRun(step, p.shift))
        elif isinstance(step, Each):
            out.extend(collect_shifted(step.body, plans))
        else:
            out.extend(collect_shifted(step.then_body, plans))
    return tuple(out)


def project_run(run: Run, plans: PlanMap, outer_var: str | None, drop_var: str | None) -> Run:
    """Projects solved execution unit and modulo shift onto one `Run`."""
    if (plan := lookup_plan(plans, run)) is None:
        return run
    pos, shifted = list[Position](), False
    for coord in run.position:
        if drop_var is not None and isinstance(coord, Index) and coord.var == drop_var:
            continue
        if plan.shift > 0 and outer_var and isinstance(coord, Index) and coord.var == outer_var:
            pos.append(Index(var=coord.var, shift=plan.shift))
            shifted = True
        else:
            pos.append(coord)
    if plan.shift > 0 and outer_var and not shifted:
        pos.append(Index(var=outer_var, shift=plan.shift))
        shifted = True
    suf = "_next" if shifted else ""
    tu = plan.choice.unit if (plan.dual_unit or run.tu is not None) else run.tu
    upd = {"bind": run.bind + suf, "output": run.output + suf, "tu": tu, "position": tuple(pos)}
    return run.model_copy(update=upd)
