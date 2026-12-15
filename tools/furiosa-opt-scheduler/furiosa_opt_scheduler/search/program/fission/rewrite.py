"""AST rewriting (`apply_fission`) for multi-phase and untiled-barrier loop fission."""

from __future__ import annotations

from collections.abc import Mapping

from ....ir.schedule import Each, Index, Operand, Run, ScheduleIr, Step
from ....ir.schedule import layout as ly
from .splits import split_barrier, split_steps

__all__ = ["apply_fission"]


def apply_fission(schedule: ScheduleIr, cuts: tuple[str, ...]) -> ScheduleIr | None:
    """Applies verified 2-phase and 3-phase untiled-barrier loop fission cuts in order."""

    def rename_step(step: Step, subs: Mapping[str, str]) -> Step:
        if isinstance(step, Run):
            ops = tuple(
                o.model_copy(update={"name": subs.get(o.name, o.name)}) for o in step.operands
            )
            mvs = tuple(subs.get(m, m) for m in step.move_operands)
            return step.model_copy(update={"operands": ops, "move_operands": mvs})
        if isinstance(step, Each):
            inner = {k: v for k, v in subs.items() if k != step.carry}
            ni = subs.get(step.init, step.init) if step.init is not None else None
            nb = tuple(rename_step(c, inner) for c in step.body)
            return step.model_copy(update={"init": ni, "body": nb})
        return step

    def collect_binds(steps: tuple[Step, ...]) -> set[str]:
        found: set[str] = set()
        for st in steps:
            if isinstance(st, Run):
                found.update((st.bind, *st.all_outputs()))
            elif isinstance(st, Each):
                if st.bind:
                    found.add(st.bind)
                found.update(collect_binds(st.body))
            else:
                found.update(collect_binds((*st.then_body, *st.else_body)))
        return found

    def apply_one(cur: ScheduleIr, cut: str) -> ScheduleIr | None:
        layouts = {t.name: t for t in cur.tensors}
        used = set(layouts) | collect_binds(cur.body)
        added, changed = list[ly.Tensor](), False

        def fresh_bind(base: str) -> str:
            head, sep, tail = base.rpartition("_p")
            stem = head if (sep and head and tail.isdigit()) else base
            cand, idx = f"{stem}_p1", 2
            while cand in used:
                cand, idx = f"{stem}_p{idx}", idx + 1
            used.add(cand)
            return cand

        def fission_each(each: Each) -> tuple[Step, ...] | None:
            p1_bind = fresh_bind(each.bind or "phase")
            if (bs := split_barrier(each, cut, layouts)) is not None:
                pre_hbm, mid_out, p2_load = f"{bs.pre_cut}_hbm", f"{cut}_hbm", f"{cut}_p2"
                st_ops = (Operand(name=bs.pre_cut), Operand(name=each.carry))
                st = bs.store_op.model_copy(
                    update={"bind": pre_hbm, "output": pre_hbm, "operands": st_ops}
                )
                p1_body = (*(s for i, s in enumerate(each.body) if i in bs.phase1), st)
                m_subs = {bs.pre_cut: p1_bind, each.carry: p1_bind}
                mid_runs: list[Run] = []
                last_mid = max(bs.middle)
                mid_src_bind = cut
                for i in sorted(bs.middle):
                    raw = each.body[i]
                    if not isinstance(raw, Run):
                        return None
                    nr = rename_step(raw, m_subs)
                    if not isinstance(nr, Run):
                        return None
                    pos = tuple(
                        p for p in nr.position if not (isinstance(p, Index) and p.var == each.var)
                    )
                    if i == last_mid:
                        mid_src_bind = raw.bind
                        outs = tuple(mid_out if o == cut else o for o in nr.outputs)
                        nr = nr.model_copy(
                            update={
                                "bind": mid_out,
                                "output": mid_out,
                                "outputs": outs,
                                "position": pos,
                            }  # fmt: skip
                        )
                    else:
                        nr = nr.model_copy(update={"position": pos})
                    mid_runs.append(nr)
                ld = bs.load_op.model_copy(
                    update={
                        "bind": p2_load,
                        "output": p2_load,
                        "operands": (Operand(name=mid_out),),
                    }
                )
                p2_subs = {cut: p2_load, mid_src_bind: p2_load, each.carry: mid_out}
                p2_body = (
                    ld,
                    *(rename_step(s, p2_subs) for i, s in enumerate(each.body) if i in bs.phase2),
                )
                dm_src = cut if isinstance(layouts.get(cut), ly.DmTensor) else bs.load_op.output
                for src, nm in (
                    (dm_src, p2_load),
                    (bs.store_op.output, pre_hbm),
                    (bs.store_op.output, p1_bind),
                    (bs.store_op.output, mid_out),
                ):
                    if (t := layouts.get(src)) is not None:
                        added.append(t.model_copy(update={"name": nm}))
                return (
                    each.model_copy(update={"bind": p1_bind, "result": pre_hbm, "body": p1_body}),
                    *mid_runs,
                    each.model_copy(update={"carry": mid_out, "init": mid_out, "body": p2_body}),
                )
            if (sp := split_steps(each, cut, layouts)) is None:
                return None
            p1_hbm, p2_load = f"{cut}_hbm", f"{cut}_p2"
            st_ops = (Operand(name=cut), Operand(name=each.carry))
            st = sp.store_op.model_copy(
                update={"bind": p1_hbm, "output": p1_hbm, "operands": st_ops}
            )
            ld = sp.load_op.model_copy(
                update={"bind": p2_load, "output": p2_load, "operands": (Operand(name=p1_bind),)}
            )
            p1_body = (*(s for i, s in enumerate(each.body) if i in sp.phase1), st)
            p2_subs = {cut: p2_load, each.carry: p1_bind}
            p2_body = (
                ld,
                *(rename_step(s, p2_subs) for i, s in enumerate(each.body) if i in sp.phase2),
            )
            for src, nm in (
                (cut, p2_load),
                (sp.store_op.output, p1_hbm),
                (sp.store_op.output, p1_bind),
            ):
                if (t := layouts.get(src)) is not None:
                    added.append(t.model_copy(update={"name": nm}))
            return (
                each.model_copy(update={"bind": p1_bind, "result": p1_hbm, "body": p1_body}),
                each.model_copy(update={"carry": p1_bind, "init": p1_bind, "body": p2_body}),
            )

        def rewrite(steps: tuple[Step, ...]) -> tuple[Step, ...] | None:
            nonlocal changed
            out: list[Step] = []
            for step in steps:
                if isinstance(step, Run):
                    out.append(step)
                elif isinstance(step, Each):
                    hit = step.tile is not None and step.tile > 0 and any(
                        isinstance(s, Run) and s.output == cut for s in step.body
                    )  # fmt: skip
                    if hit:
                        if (parts := fission_each(step)) is None:
                            return None
                        out.extend(parts)
                        changed = True
                    else:
                        if (sub := rewrite(step.body)) is None:
                            return None
                        out.append(step.model_copy(update={"body": sub}))
                else:
                    tb, eb = rewrite(step.then_body), rewrite(step.else_body)
                    if tb is None or eb is None:
                        return None
                    out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
            return tuple(out)

        if (new_body := rewrite(cur.body)) is None or not changed:
            return None
        seen_nm = set(layouts)
        dedup: list[ly.Tensor] = []
        for t in added:
            if t.name not in seen_nm:
                seen_nm.add(t.name)
                dedup.append(t)
        return cur.model_copy(update={"tensors": (*cur.tensors, *dedup), "body": new_body})

    cur = schedule
    for cut in cuts:
        nxt = apply_one(cur, cut)
        if nxt is None:
            return None
        cur = nxt
    return cur
