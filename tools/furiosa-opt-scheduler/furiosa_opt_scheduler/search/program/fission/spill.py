"""Multi-tensor residual spill-buffer fission phase builder."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from ....ir.mapping import Broadcast, Pair
from ....ir.mapping import Mapping as AxisMap
from ....ir.schedule import Each, Operand, Run, Step
from ....ir.schedule import layout as ly
from .splits import FissionSplit

__all__ = ["build_spill_phases", "rename_step"]


def rename_step(step: Step, subs: Mapping[str, str]) -> Step:
    """Rewrites operand and nested loop-init names inside `step` according to `subs`."""
    if isinstance(step, Run):
        ops = tuple(o.model_copy(update={"name": subs.get(o.name, o.name)}) for o in step.operands)
        mvs = tuple(subs.get(m, m) for m in step.move_operands)
        return step.model_copy(update={"operands": ops, "move_operands": mvs})
    if isinstance(step, Each):
        inner = {k: v for k, v in subs.items() if k != step.carry}
        ni = subs.get(step.init, step.init) if step.init is not None else None
        nb = tuple(rename_step(c, inner) for c in step.body)
        return step.model_copy(update={"init": ni, "body": nb})
    return step


def build_spill_phases(
    each: Each,
    sp: FissionSplit,
    layouts: Mapping[str, ly.Tensor],
    used: set[str],
    fresh_bind: Callable[[str], str],
) -> tuple[tuple[Step, ...], list[ly.Tensor]]:
    """Rewrites a heterogeneous or residual multi-tensor `FissionSplit` into two `Each` loops."""

    def unique_name(cand: str) -> str:
        if cand not in used:
            used.add(cand)
            return cand
        idx = 2
        while f"{cand}_{idx}" in used:
            idx += 1
        res = f"{cand}_{idx}"
        used.add(res)
        return res

    def dm_to_hbm(t: ly.DmTensor, name: str) -> ly.HbmTensor:
        factors = [
            m
            for m in (t.cluster, t.slice, t.element)
            if not (isinstance(m, Broadcast) and m.size == 1)
        ]
        el: AxisMap = t.element
        if factors:
            el = factors[-1]
            for f in reversed(factors[:-1]):
                el = Pair(left=f, right=el)
        return ly.HbmTensor(name=name, scalar=t.scalar, chip=t.chip, element=el)

    def pack_names(xs: tuple[str, ...]) -> str:
        return xs[0] if len(xs) == 1 else f"({', '.join(xs)})"

    added: list[ly.Tensor] = []
    c_nms = tuple(unique_name(f"{s}_spill") for s in sp.spills)
    h_nms = tuple(unique_name(f"{s}_hbm") for s in sp.spills)
    b_nms = tuple(fresh_bind(s) for s in sp.spills)
    l_nms = tuple(unique_name(f"{s}_p2") for s in sp.spills)
    for s_nm, c_nm, h_nm, b_nm, l_nm in zip(sp.spills, c_nms, h_nms, b_nms, l_nms, strict=True):
        if isinstance(s_t := layouts.get(s_nm), ly.DmTensor):
            h_t = dm_to_hbm(s_t, h_nm)
            added.extend(
                (
                    s_t.model_copy(update={"name": l_nm}),
                    h_t.model_copy(update={"name": c_nm}),
                    h_t,
                    h_t.model_copy(update={"name": b_nm}),
                )
            )
        elif (st_t := layouts.get(sp.store_op.output)) is not None:
            added.extend(
                (
                    st_t.model_copy(update={"name": c_nm}),
                    st_t.model_copy(update={"name": h_nm}),
                    st_t.model_copy(update={"name": b_nm}),
                )
            )

    p1_subs = {each.carry: each.init} if (each.init and each.init != each.carry) else {}
    p1_steps = tuple(
        rename_step(s, p1_subs) if p1_subs else s for i, s in enumerate(each.body) if i in sp.phase1
    )
    p1_stores = tuple(
        sp.store_op.model_copy(
            update={
                "bind": h_nm,
                "output": h_nm,
                "operands": (Operand(name=s_nm), Operand(name=c_nm)),
                "move_operands": (c_nm,),
            }
        )
        for s_nm, c_nm, h_nm in zip(sp.spills, c_nms, h_nms, strict=True)
    )
    p1_each = each.model_copy(
        update={
            "bind": pack_names(b_nms),
            "carry": pack_names(c_nms),
            "init": pack_names(tuple("Default::default()" for _ in c_nms)),
            "result": pack_names(h_nms),
            "body": (*p1_steps, *p1_stores),
        }
    )

    p2_prefix: list[Step] = []
    p2_subs: dict[str, str] = {}
    if sp.reload_carry:
        ld_c = sp.load_op
        x_p2 = unique_name(f"{ld_c.output}_p2")
        p2_prefix.append(
            ld_c.model_copy(
                update={"bind": x_p2, "output": x_p2, "operands": (Operand(name=each.carry),)}
            )
        )
        p2_subs[ld_c.bind] = p2_subs[ld_c.output] = x_p2
        if (in_t := layouts.get(ld_c.output)) is not None:
            added.append(in_t.model_copy(update={"name": x_p2}))
    for r_idx in sp.reloads:
        r_ld = each.body[r_idx]
        if isinstance(r_ld, Run):
            r_p2 = unique_name(f"{r_ld.output}_p2")
            p2_prefix.append(r_ld.model_copy(update={"bind": r_p2, "output": r_p2}))
            p2_subs[r_ld.bind] = p2_subs[r_ld.output] = r_p2
            if (rt := layouts.get(r_ld.output)) is not None:
                added.append(rt.model_copy(update={"name": r_p2}))
    by_out = {s.output: s.bind for s in each.body if isinstance(s, Run)}
    for s_nm, b_nm, l_nm in zip(sp.spills, b_nms, l_nms, strict=True):
        p2_prefix.append(
            sp.load_op.model_copy(
                update={"bind": l_nm, "output": l_nm, "operands": (Operand(name=b_nm),)}
            )
        )
        p2_subs[s_nm] = l_nm
        if (pb := by_out.get(s_nm)) is not None:
            p2_subs[pb] = l_nm
    p2_body = (
        *p2_prefix,
        *(rename_step(s, p2_subs) for i, s in enumerate(each.body) if i in sp.phase2),
    )
    return (p1_each, each.model_copy(update={"body": p2_body})), added
