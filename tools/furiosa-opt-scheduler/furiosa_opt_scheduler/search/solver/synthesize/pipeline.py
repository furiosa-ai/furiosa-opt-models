"""Modulo-pipelined (`1+n+1`) prologue, carry, and epilogue synthesis for shifted `Each` loops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ....ir.schedule import At, Each, Index, Run, Step
from .epilogue import (
    EpilogueFrame,
    collect_locals,
    epilogue_unbound,
    remap_step,
    replace_loop_pos,
    select_consumers,
)
from .order import PlanMap, lookup_plan
from .pingpong import pack_tuple, pingpong_each

__all__ = ["ShiftedRun", "collect_shifted", "pack_tuple", "pipeline_each"]


@dataclass(frozen=True, slots=True)
class ShiftedRun:
    """One shifted producer `Run` inside an `Each` loop paired with its positive `shift`."""

    run: Run
    shift: int
    in_trf: bool = False

    @property
    def base_bind(self) -> str:
        return self.run.bind.removesuffix("_next")

    @property
    def base_output(self) -> str:
        return self.run.output.removesuffix("_next")

    def is_pure_prefetch(self, body_locals: frozenset[str]) -> bool:
        """Returns `True` for a `shift == 1` prefetch independent of loop-local activations."""
        return self.shift == 1 and not any(opnd.name in body_locals for opnd in self.run.operands)


def collect_shifted(
    steps: tuple[Step, ...], plans: PlanMap, loop_var: str
) -> tuple[ShiftedRun, ...]:
    """Collects `Run` nodes shifted along `loop_var`."""
    out: list[ShiftedRun] = []
    for step in steps:
        if isinstance(step, Run):
            p = lookup_plan(plans, step)
            if (
                p is not None
                and p.shift > 0
                and any(
                    isinstance(c, Index) and c.var == loop_var and c.shift > 0
                    for c in step.position
                )
            ):
                in_trf = p.choice.trf_live_to_consumers or any(c.trf > 0 for c in p.choice.costs)
                out.append(ShiftedRun(step, p.shift, in_trf))
        elif isinstance(step, Each):
            out.extend(collect_shifted(step.body, plans, loop_var))
        else:
            out.extend(collect_shifted(step.then_body, plans, loop_var))
    return tuple(out)


def pipeline_each(
    each: Each, shifted: Sequence[ShiftedRun], pingpong: bool = False
) -> tuple[Each, tuple[Run, ...], tuple[Step, ...], str | None]:
    """Synthesizes `1+n+1` prologues, carry tuples, epilogues, or 2-step TRF ping-pong."""
    body_locals = collect_locals(each.body)
    if (
        pingpong
        and each.tile is None
        and any(item.in_trf for item in shifted)
        and all(item.is_pure_prefetch(body_locals) for item in shifted)
    ):
        pp_each, pro_runs = pingpong_each(each, [item.run for item in shifted])
        return pp_each, pro_runs, (), None

    prologues: list[Run] = []
    init_slots, carry_slots, result_slots = list[str](), list[str](), list[str]()
    exit_by_base: dict[str, tuple[str, ...]] = {}

    for item in shifted:
        base, base_out, shift = item.base_bind, item.base_output, item.shift
        if shift == 1:
            p_bind, p_out = f"{base}_init", f"{base_out}_init"
            pos = replace_loop_pos(item.run.position, each.var, At(step=0))
            prologues.append(
                item.run.model_copy(update={"bind": p_bind, "output": p_out, "position": pos})
            )
            init_slots.append(p_bind)
            carry_slots.append(base)
            result_slots.append(item.run.bind)
            exit_by_base[base] = (f"{base}_last",)
        else:
            p_binds = [f"{base}_init_{k}" for k in range(shift)]
            for k, p_bind in enumerate(p_binds):
                pos = replace_loop_pos(item.run.position, each.var, At(step=k))
                prologues.append(
                    item.run.model_copy(
                        update={"bind": p_bind, "output": f"{base_out}_init_{k}", "position": pos}
                    )
                )
            init_slots.extend(p_binds)
            pipe_names = [base, *(f"{base}_p{k}" for k in range(1, shift))]
            carry_slots.extend(pipe_names)
            result_slots.extend([*pipe_names[1:], item.run.bind])
            exit_by_base[base] = tuple(f"{base}_last_{k}" for k in range(shift))

    drain_shifted = tuple(item for item in shifted if not item.is_pure_prefetch(body_locals))
    drain_set = frozenset(item.base_bind for item in drain_shifted)
    shifted_binds = frozenset(item.run.bind for item in shifted)
    drain_names = frozenset(
        name for item in drain_shifted for name in (item.base_bind, item.base_output)
    )
    consumers = select_consumers(each.body, drain_names, shifted_binds) if drain_shifted else ()
    has_base = each.has_init_carry
    raw_init = each.init if each.init is not None else each.carry
    base_init = "Carry::zero()" if raw_init in ("Default::default()", "") else raw_init
    base_res = each.result or each.carry
    base_bind = each.bind or (base_res if has_base else None)

    epilogue_list: list[Step] = []
    final_bind: str | None = None
    if consumers and drain_shifted:
        max_shift = max(item.shift for item in drain_shifted)
        carry_val = base_bind
        for stage in range(max_shift):
            suf = "_last" if max_shift == 1 else f"_last_{stage}"
            frame = EpilogueFrame(each.var, At(step=stage - max_shift), suf)
            subs: dict[str, str] = {}
            if each.has_carry and carry_val is not None:
                subs[each.carry] = carry_val
            for item in drain_shifted:
                slots = exit_by_base[item.base_bind]
                slot = slots[min(stage, len(slots) - 1)]
                subs[item.base_bind] = slot
                subs[item.base_output] = slot
            for step in consumers:
                remapped = remap_step(step, frame, subs)
                epilogue_list.append(remapped)
                if isinstance(step, Run) and isinstance(remapped, Run):
                    subs[step.bind] = remapped.bind
                    subs[step.output] = remapped.output
                    for old_o, new_o in zip(step.outputs, remapped.outputs, strict=True):
                        subs[old_o] = new_o
                    final_bind = remapped.bind
                elif isinstance(step, Each) and isinstance(remapped, Each) and remapped.bind:
                    if step.bind:
                        subs[step.bind] = remapped.bind
                    final_bind = remapped.bind
            if final_bind is not None:
                carry_val = final_bind

    epilogues = tuple(epilogue_list)
    carried = frozenset(
        (
            *((base_bind,) if base_bind is not None else ()),
            *(slot for item in drain_shifted for slot in exit_by_base[item.base_bind]),
        )
    )
    if epilogues and epilogue_unbound(epilogues, body_locals, carried):
        epilogues, final_bind = (), None

    exit_slots = [
        slot if (epilogues and item.base_bind in drain_set) else "_"
        for item in shifted
        for slot in exit_by_base[item.base_bind]
    ]
    if has_base:
        upd = {
            "init": pack_tuple([base_init, *init_slots]),
            "carry": pack_tuple([each.carry, *carry_slots]),
            "result": pack_tuple([base_res, *result_slots]),
            "bind": pack_tuple([base_bind or "_", *exit_slots]),
        }
    else:
        upd = {
            "init": pack_tuple(init_slots),
            "carry": pack_tuple(carry_slots),
            "result": pack_tuple(result_slots),
            "bind": pack_tuple(exit_slots),
        }
    return each.model_copy(update=upd), tuple(prologues), epilogues, final_bind
