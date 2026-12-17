"""Modulo-pipelined (`1+n+1`) prologue, steady-state, and epilogue peeling for `Each` loops."""

from __future__ import annotations

from collections.abc import Sequence

from .names import (
    EpilogueFrame,
    collect_locals,
    collect_uses,
    pack_tuple,
    remap_step,
    replace_loop_pos,
    unpack_names,
    zip_tuple_map,
)
from .peel import PeeledItem, epilogue_unbound, select_consumers, shift_nested_each
from .terms import At, Index, IteratorKind, Operand, Position
from .tree import Each, Run, Step

__all__ = ["peel_shift"]


def peel_shift(
    each: Each, shifts: Sequence[tuple[str, int]], *, require_exit: bool = False
) -> tuple[Each, tuple[Step, ...], tuple[Step, ...], str | None]:
    """Peels `shifts` (`(bind, offset)`) in `each` into `(steady, prologues, epilogues, bind)`."""
    shift_map = {b: off for b, off in shifts if off > 0}
    shifted_names: dict[str, str] = {}
    for step in each.body:
        if isinstance(step, Run) and step.bind in shift_map:
            for nm in (step.bind, step.output, *step.outputs):
                shifted_names[nm] = f"{nm}_next"
        elif isinstance(step, Each) and step.bind and step.bind in shift_map:
            for tok in unpack_names(step.bind):
                shifted_names[tok] = f"{tok}_next"

    def project_run(run: Run, offset: int) -> Run:
        pos, hit = list[Position](), False
        for c in run.position:
            if isinstance(c, Index) and c.var == each.var:
                pos.append(Index(var=c.var, shift=offset))
                hit = True
            else:
                pos.append(c)
        if not hit and run.position:
            pos.append(Index(var=each.var, shift=offset))
        subs = dict(shifted_names)
        if (
            each.has_carry and each.result
            and (each.tile is None or (each.axis, IteratorKind.PARALLEL) not in run.axes)
        ):  # fmt: skip
            subs.update(zip_tuple_map(each.carry, each.result))
        ops = tuple(Operand(name=subs.get(o.name, o.name), access=o.access) for o in run.operands)
        return run.model_copy(update={
            "bind": f"{run.bind}_next", "output": f"{run.output}_next",
            "outputs": tuple(f"{o}_next" for o in run.outputs), "position": tuple(pos),
            "operands": ops, "move_operands": tuple(subs.get(m, m) for m in run.move_operands),
        })  # fmt: skip

    new_body_list, items, outer_subs = list[Step](), list[PeeledItem](), dict(shifted_names)
    if each.has_carry and each.result and each.tile is None:
        outer_subs.update(zip_tuple_map(each.carry, each.result))
    for step in each.body:
        if isinstance(step, Run) and step.bind in shift_map:
            proj: Run | Each = project_run(step, shift_map[step.bind])
            new_body_list.append(proj)
            items.append(PeeledItem(step, proj, shift_map[step.bind]))
        elif isinstance(step, Each) and step.bind and step.bind in shift_map:
            proj = shift_nested_each(step, each.var, outer_subs, shift_map[step.bind])
            new_body_list.append(proj)
            items.append(PeeledItem(step, proj, shift_map[step.bind]))
        else:
            new_body_list.append(step)

    new_body = tuple(new_body_list)
    body_locals = collect_locals(new_body)
    local_scope = body_locals | frozenset(unpack_names(each.carry))
    has_base = each.has_init_carry
    raw_init = each.init if each.init is not None else each.carry
    base_init = "Carry::zero()" if raw_init in ("Default::default()", "") else raw_init
    base_res, base_bind = (
        each.result or each.carry,
        each.bind or ((each.result or each.carry) if has_base else None),
    )
    shifted_binds = frozenset(it.proj.bind for it in items if it.proj.bind)
    unshifted = tuple(
        s for s in new_body if not (isinstance(s, Run | Each) and s.bind in shifted_binds)
    )
    unshifted_uses = collect_uses(unshifted)
    carried_items = tuple(
        it for it in items
        if not unshifted or it.shift > 1 or any(nm in unshifted_uses for nm in it.base_names())
    )  # fmt: skip
    carried_binds = frozenset(it.proj.bind for it in carried_items if it.proj.bind)

    pro_subs: dict[str, str] = {}
    if each.has_carry:
        pro_subs.update(zip_tuple_map(each.carry, base_init))
        if base_res:
            pro_subs.update(zip_tuple_map(base_res, base_init))
    prologues = list[Step]()
    init_s, carry_s, res_s = list[str](), list[str](), list[str]()
    exit_by_base: dict[str, tuple[str, ...]] = {}

    for it in items:
        orig, proj, sh, base = it.orig, it.proj, it.shift, it.orig.bind or ""
        if sh == 1 and isinstance(orig, Each) and isinstance(proj, Each):
            pro_step = remap_step(orig, EpilogueFrame(each.var, At(step=0), "_init"), pro_subs)
            prologues.append(pro_step)
            p_bind = (pro_step.bind if isinstance(pro_step, Each) else None) or f"{base}_init"
            toks = unpack_names(base)
            for tok in toks:
                pro_subs[tok] = pro_subs[f"{tok}_next"] = f"{tok}_init"
            pro_subs[base] = p_bind
            if proj.bind:
                pro_subs[proj.bind] = p_bind
            if proj.bind in carried_binds:
                xs = toks or (base,)
                init_s.extend(f"{t}_init" for t in toks) if toks else init_s.append(p_bind)
                carry_s.extend(xs)
                res_s.extend(f"{t}_next" for t in toks) if toks else res_s.append(
                    proj.bind or f"{base}_next"
                )
                exit_by_base[base] = tuple(f"{t}_last" for t in xs)
        elif sh == 1 and isinstance(orig, Run) and isinstance(proj, Run):
            p_bind, p_out = f"{orig.bind}_init", f"{orig.output}_init"
            p_outs = tuple(f"{o}_init" for o in orig.outputs)
            ops = tuple(
                Operand(name=pro_subs.get(o.name, o.name), access=o.access) for o in orig.operands
            )
            prologues.append(orig.model_copy(update={
                "bind": p_bind, "output": p_out, "outputs": p_outs,
                "position": replace_loop_pos(orig.position, each.var, At(step=0)),
                "operands": ops,
                "move_operands": tuple(pro_subs.get(m, m) for m in orig.move_operands),
            }))  # fmt: skip
            pro_subs.update(
                {proj.bind: p_bind, proj.output: p_out, orig.bind: p_bind, orig.output: p_out}
            )
            for old_o, next_o, new_o in zip(orig.outputs, proj.outputs, p_outs, strict=True):
                pro_subs[old_o] = pro_subs[next_o] = new_o
            if proj.bind in carried_binds:
                if "(" in orig.format_lhs() and len(orig.outputs) > 1:
                    init_s.extend(p_outs)
                    carry_s.extend(orig.outputs)
                    res_s.extend(proj.outputs)
                    exit_by_base[base] = tuple(f"{o}_last" for o in orig.outputs)
                else:
                    init_s.append(p_bind)
                    carry_s.append(orig.bind)
                    res_s.append(proj.bind)
                    exit_by_base[base] = (f"{orig.bind}_last",)
        elif isinstance(orig, Run) and isinstance(proj, Run):
            if any(o.name in local_scope for o in orig.operands):
                raise ValueError(
                    f"cannot pipeline shift={sh} run {proj.bind!r} with loop-local operand"
                )
            p_binds = [f"{orig.bind}_init_{k}" for k in range(sh)]
            for k, p_bind in enumerate(p_binds):
                pos = replace_loop_pos(orig.position, each.var, At(step=k))
                prologues.append(orig.model_copy(
                    update={"bind": p_bind, "output": f"{orig.output}_init_{k}", "position": pos}
                ))  # fmt: skip
            init_s.extend(p_binds)
            pipe_names = [orig.bind, *(f"{orig.bind}_p{k}" for k in range(1, sh))]
            carry_s.extend(pipe_names)
            res_s.extend([*pipe_names[1:], proj.bind])
            exit_by_base[base] = tuple(f"{orig.bind}_last_{k}" for k in range(sh))

    shifted_outs = frozenset(
        nm for it in items for nm in (
            (it.proj.bind, it.proj.output, *it.proj.outputs)
            if isinstance(it.proj, Run) else unpack_names(it.proj.bind)
        )
    )  # fmt: skip
    drain_shifted = tuple(
        it for it in items
        if require_exit or not it.is_pure_prefetch(local_scope, shifted_outs)
    )  # fmt: skip
    is_cut = bool(drain_shifted) and max(it.shift for it in items) == 1
    drain_carried = carried_items if is_cut else drain_shifted
    drain_set = frozenset(it.orig.bind or "" for it in drain_carried)
    drain_names = frozenset(nm for it in drain_carried for nm in it.base_names())
    consumers = (
        unshifted if is_cut
        else select_consumers(new_body, drain_names, shifted_binds) if drain_carried else ()
    )  # fmt: skip

    epi_list, final_bind = list[Step](), None
    if consumers and drain_carried:
        max_shift, carry_val = max(it.shift for it in drain_carried), base_bind
        for stage in range(max_shift):
            suf = "_last" if max_shift == 1 else f"_last_{stage}"
            frame, subs = EpilogueFrame(each.var, At(step=stage - max_shift), suf), dict[str, str]()
            if each.has_carry and carry_val is not None:
                subs.update(zip_tuple_map(each.carry, carry_val))
            for it in drain_carried:
                slots = exit_by_base[it.orig.bind or ""]
                slot = slots[min(stage, len(slots) - 1)]
                for nm in it.base_names():
                    subs[nm] = slot
            for st in consumers:
                rem = remap_step(st, frame, subs)
                epi_list.append(rem)
                if isinstance(st, Run) and isinstance(rem, Run):
                    subs[st.bind], subs[st.output] = rem.bind, rem.output
                    for old_o, new_o in zip(st.outputs, rem.outputs, strict=True):
                        subs[old_o] = new_o
                    final_bind = rem.bind
                elif isinstance(st, Each) and isinstance(rem, Each) and rem.bind:
                    subs.update(zip_tuple_map(st.bind, rem.bind))
                    toks = unpack_names(rem.bind)
                    final_bind = toks[0] if toks else final_bind
            final_bind = subs.get(base_res, final_bind)
            if final_bind is not None:
                carry_val = final_bind

    epilogues = tuple(epi_list)
    carried_scope = frozenset((
        *(unpack_names(base_bind) if base_bind is not None else ()),
        *(slot for it in drain_carried for slot in exit_by_base[it.orig.bind or ""]),
    ))  # fmt: skip
    if epilogues and epilogue_unbound(epilogues, body_locals, carried_scope):
        epilogues, final_bind = (), None
    exit_slots = [
        slot if (epilogues and (it.orig.bind or "") in drain_set) else "_"
        for it in carried_items for slot in exit_by_base[it.orig.bind or ""]
    ]  # fmt: skip
    upd: dict[str, str | int | tuple[Step, ...] | None] = {
        "body": new_body,
        "init": pack_tuple([base_init, *init_s] if has_base else init_s),
        "carry": pack_tuple([each.carry, *carry_s] if has_base else carry_s),
        "result": pack_tuple([base_res, *res_s] if has_base else res_s),
        "bind": pack_tuple([base_bind or "_", *exit_slots] if has_base else exit_slots),
    }
    if epilogues:
        upd["trip_offset"] = -max(it.shift for it in drain_carried)
    return each.model_copy(update=upd), tuple(prologues), epilogues, final_bind
