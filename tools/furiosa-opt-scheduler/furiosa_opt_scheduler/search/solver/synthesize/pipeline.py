"""Modulo-pipelined (`1+n+1`) prologue, carry, and epilogue synthesis for shifted `Each` loops."""

from __future__ import annotations

from collections.abc import Sequence

from ....ir.schedule import At, Each, Operand, Run, Step
from .epilogue import (
    EpilogueFrame,
    collect_locals,
    epilogue_unbound,
    remap_step,
    replace_loop_pos,
    select_consumers,
)
from .pingpong import pack_tuple, pingpong_each
from .project import LoopShift, collect_uses, make_loop_shift, unpack_names
from .shift import ShiftedRun, collect_shifted

__all__ = [
    "LoopShift",
    "ShiftedRun",
    "collect_shifted",
    "make_loop_shift",
    "pack_tuple",
    "pipeline_each",
]


def pipeline_each(
    each: Each, shifted: Sequence[ShiftedRun], pingpong: bool = False, require_exit: bool = False,
) -> tuple[Each, tuple[Step, ...], tuple[Step, ...], str | None]:  # fmt: skip
    """Synthesizes `1+n+1` prologues, carry tuples, epilogues, or 2-step TRF ping-pong."""
    body_locals = collect_locals(each.body)
    local_scope = body_locals | frozenset(unpack_names(each.carry))
    if (
        pingpong
        and each.tile is None
        and any(item.in_trf for item in shifted)
        and all(
            isinstance(item.run, Run)
            and len(item.run.all_outputs()) <= 1
            and item.is_pure_prefetch(local_scope)
            for item in shifted
        )
    ):
        pp_runs = [item.run for item in shifted if isinstance(item.run, Run)]
        pp_each, pro_runs = pingpong_each(each, pp_runs)
        return pp_each, pro_runs, (), None

    has_base = each.has_init_carry
    raw_init = each.init if each.init is not None else each.carry
    base_init = "Carry::zero()" if raw_init in ("Default::default()", "") else raw_init
    base_res = each.result or each.carry
    base_bind = each.bind or (base_res if has_base else None)

    shifted_binds = frozenset(item.run.bind for item in shifted if item.run.bind)
    unshifted = tuple(
        s for s in each.body if not (isinstance(s, Run | Each) and s.bind in shifted_binds)
    )
    unshifted_uses = collect_uses(unshifted)
    carried_items = tuple(
        item
        for item in shifted
        if not unshifted or item.shift > 1 or any(nm in unshifted_uses for nm in item.base_names())
    )
    carried_binds = frozenset(item.run.bind for item in carried_items if item.run.bind)

    pro_subs: dict[str, str] = {}
    if each.has_carry:
        pro_subs[each.carry] = base_init
        if base_res:
            pro_subs[base_res] = base_init
    prologues: list[Step] = []
    init_slots, carry_slots, result_slots = list[str](), list[str](), list[str]()
    exit_by_base: dict[str, tuple[str, ...]] = {}

    for item in shifted:
        base, base_out, shift = item.base_bind, item.base_output, item.shift
        if shift == 1 and isinstance(item.run, Each):
            frame = EpilogueFrame(each.var, At(step=0), "_init")
            stripped = item.run.model_copy(update={"bind": base})
            pro_step = remap_step(stripped, frame, pro_subs)
            prologues.append(pro_step)
            p_bind = (pro_step.bind if isinstance(pro_step, Each) else None) or f"{base}_init"
            toks = tuple(t.removesuffix("_next") for t in unpack_names(base))
            for tok in toks:
                pro_subs[tok] = f"{tok}_init"
                pro_subs[f"{tok}_next"] = f"{tok}_init"
            if item.run.bind:
                pro_subs[item.run.bind] = p_bind
            pro_subs[base] = p_bind
            if item.run.bind is not None and item.run.bind in carried_binds:
                if toks:
                    init_slots.extend(f"{t}_init" for t in toks)
                    carry_slots.extend(toks)
                    result_slots.extend(f"{t}_next" for t in toks)
                    exit_by_base[base] = tuple(f"{t}_last" for t in toks)
                else:
                    init_slots.append(p_bind)
                    carry_slots.append(base)
                    result_slots.append(item.run.bind)
                    exit_by_base[base] = (f"{base}_last",)
        elif shift == 1 and isinstance(item.run, Run):
            p_bind, p_out = f"{base}_init", f"{base_out}_init"
            p_outs = tuple(f"{o.removesuffix('_next')}_init" for o in item.run.outputs)
            ops = tuple(
                Operand(name=pro_subs.get(o.name, o.name), access=o.access)
                for o in item.run.operands
            )
            moves = tuple(pro_subs.get(m, m) for m in item.run.move_operands)
            pos = replace_loop_pos(item.run.position, each.var, At(step=0))
            prologues.append(
                item.run.model_copy(
                    update={
                        "bind": p_bind, "output": p_out, "outputs": p_outs,
                        "position": pos, "operands": ops, "move_operands": moves,
                    }
                )
            )  # fmt: skip
            pro_subs.update(
                {item.run.bind: p_bind, item.run.output: p_out, base: p_bind, base_out: p_out}
            )
            for old_o, new_o in zip(item.run.outputs, p_outs, strict=True):
                pro_subs[old_o] = new_o
                pro_subs[old_o.removesuffix("_next")] = new_o
            if item.run.bind in carried_binds:
                if "(" in item.run.format_lhs() and len(item.run.outputs) > 1:
                    b_outs = tuple(o.removesuffix("_next") for o in item.run.outputs)
                    init_slots.extend(p_outs)
                    carry_slots.extend(b_outs)
                    result_slots.extend(item.run.outputs)
                    exit_by_base[base] = tuple(f"{o}_last" for o in b_outs)
                else:
                    init_slots.append(p_bind)
                    carry_slots.append(base)
                    result_slots.append(item.run.bind)
                    exit_by_base[base] = (f"{base}_last",)
        elif isinstance(item.run, Run):
            if any(o.name in local_scope for o in item.run.operands):
                raise ValueError(
                    f"cannot pipeline shift={shift} run {item.run.bind!r} with loop-local operand"
                )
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

    drain_shifted = tuple(
        item for item in shifted if require_exit or not item.is_pure_prefetch(local_scope)
    )
    is_cut = bool(drain_shifted) and max(item.shift for item in shifted) == 1
    drain_carried = carried_items if is_cut else drain_shifted
    drain_set = frozenset(item.base_bind for item in drain_carried)
    drain_names = frozenset(nm for item in drain_carried for nm in item.base_names())
    consumers = (
        unshifted
        if is_cut
        else select_consumers(each.body, drain_names, shifted_binds)
        if drain_carried
        else ()
    )

    epilogue_list: list[Step] = []
    final_bind: str | None = None
    if consumers and drain_carried:
        max_shift = max(item.shift for item in drain_carried)
        carry_val = base_bind
        for stage in range(max_shift):
            suf = "_last" if max_shift == 1 else f"_last_{stage}"
            frame = EpilogueFrame(each.var, At(step=stage - max_shift), suf)
            subs: dict[str, str] = {}
            if each.has_carry and carry_val is not None:
                subs[each.carry] = carry_val
            for item in drain_carried:
                slots = exit_by_base[item.base_bind]
                slot = slots[min(stage, len(slots) - 1)]
                for nm in item.base_names():
                    subs[nm] = slot
            for step in consumers:
                remapped = remap_step(step, frame, subs)
                epilogue_list.append(remapped)
                if isinstance(step, Run) and isinstance(remapped, Run):
                    subs[step.bind], subs[step.output] = remapped.bind, remapped.output
                    for old_o, new_o in zip(step.outputs, remapped.outputs, strict=True):
                        subs[old_o] = new_o
                    final_bind = remapped.bind
                elif isinstance(step, Each) and isinstance(remapped, Each) and remapped.bind:
                    for old_b, new_b in zip(
                        unpack_names(step.bind), unpack_names(remapped.bind), strict=False
                    ):
                        subs[old_b] = new_b
                    final_bind = unpack_names(remapped.bind)[0]
            final_bind = subs.get(base_res, final_bind)
            if final_bind is not None:
                carry_val = final_bind

    epilogues = tuple(epilogue_list)
    carried = frozenset((
        *((base_bind,) if base_bind is not None else ()),
        *(slot for item in drain_carried for slot in exit_by_base[item.base_bind]),
    ))  # fmt: skip
    if epilogues and epilogue_unbound(epilogues, body_locals, carried):
        epilogues, final_bind = (), None
    exit_slots = [
        slot if (epilogues and item.base_bind in drain_set) else "_"
        for item in carried_items
        for slot in exit_by_base[item.base_bind]
    ]
    upd: dict[str, str | int | None]
    if has_base:
        upd = {
            "init": pack_tuple([base_init, *init_slots]),
            "carry": pack_tuple([each.carry, *carry_slots]),
            "result": pack_tuple([base_res, *result_slots]),
            "bind": pack_tuple([base_bind or "_", *exit_slots]),
        }
    else:
        upd = {
            "init": pack_tuple(init_slots), "carry": pack_tuple(carry_slots),
            "result": pack_tuple(result_slots), "bind": pack_tuple(exit_slots),
        }  # fmt: skip
    if epilogues:
        upd["trip_offset"] = -max(item.shift for item in drain_carried)
    return each.model_copy(update=upd), tuple(prologues), epilogues, final_bind
