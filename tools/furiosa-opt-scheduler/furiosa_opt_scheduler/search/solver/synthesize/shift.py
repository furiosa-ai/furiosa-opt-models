"""Shifted-step collection and atomic nested-`Each` shift projection for modulo pipelining."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....ir.schedule import Each, Index, Operand, Run, Step
from .order import PlanMap, lookup_plan
from .project import LoopShift, sub_packed, unpack_names

__all__ = ["ShiftedRun", "collect_shifted", "is_shifted_each", "shift_nested_each"]


@dataclass(frozen=True, slots=True)
class ShiftedRun:
    """One shifted producer `Run` or atomic nested `Each` paired with its positive `shift`."""

    run: Run | Each
    shift: int
    in_trf: bool = False

    @property
    def base_bind(self) -> str:
        raw = self.run.bind or ""
        if "(" not in raw:
            return raw.removesuffix("_next")
        ren = {t: t.removesuffix("_next") for t in unpack_names(raw) if t.endswith("_next")}
        return sub_packed(raw, ren) or raw

    @property
    def base_output(self) -> str:
        raw = self.run.output if isinstance(self.run, Run) else self.base_bind
        return raw.removesuffix("_next")

    def base_names(self) -> tuple[str, ...]:
        if isinstance(self.run, Each):
            return tuple(
                dict.fromkeys(nm.removesuffix("_next") for nm in unpack_names(self.run.bind))
            )
        outs = tuple(o.removesuffix("_next") for o in self.run.outputs)
        return tuple(dict.fromkeys((self.base_bind, self.base_output, *outs)))

    def is_pure_prefetch(self, body_locals: frozenset[str]) -> bool:
        """Returns `True` for a `shift == 1` prefetch independent of loop-local activations."""
        if isinstance(self.run, Each):
            return False
        return self.shift == 1 and not any(opnd.name in body_locals for opnd in self.run.operands)


def collect_shifted(
    steps: tuple[Step, ...], plans: PlanMap, loop_var: str
) -> tuple[ShiftedRun, ...]:
    """Collects direct `Run` and atomic nested `Each` nodes shifted along `loop_var`."""
    out: list[ShiftedRun] = []

    def max_loop_shift(body: tuple[Step, ...]) -> int:
        best = 0
        for s in body:
            if isinstance(s, Run):
                for c in s.position:
                    if isinstance(c, Index) and c.var == loop_var and c.shift > best:
                        best = c.shift
            elif isinstance(s, Each):
                best = max(best, max_loop_shift(s.body))
            else:
                best = max(best, max_loop_shift(s.then_body), max_loop_shift(s.else_body))
        return best

    for step in steps:
        if isinstance(step, Run):
            p = lookup_plan(plans, step)
            sh = max(
                (c.shift for c in step.position if isinstance(c, Index) and c.var == loop_var),
                default=0,
            )
            if sh > 0 and (p is None or p.shift > 0 or step.bind.endswith("_next")):
                eff_sh = p.shift if (p is not None and p.shift > 0 and not p.inner_shift) else sh
                in_trf = (
                    p.choice.trf_live_to_consumers or any(c.trf > 0 for c in p.choice.costs)
                    if p is not None
                    else False
                )
                out.append(ShiftedRun(step, eff_sh, in_trf))
        elif isinstance(step, Each):
            has_next = bool(step.bind) and (
                step.bind.endswith("_next")
                or any(t.endswith("_next") for t in unpack_names(step.bind))
            )
            if step.var != loop_var and has_next and (sh := max_loop_shift(step.body)) > 0:
                out.append(ShiftedRun(step, sh, False))
        else:
            out.extend(collect_shifted(step.then_body, plans, loop_var))
            out.extend(collect_shifted(step.else_body, plans, loop_var))
    return tuple(out)


def is_shifted_each(step: Each, plans: PlanMap) -> bool:
    """Returns `True` iff nested `step` shifts as an atomic unit along its enclosing outer loop."""
    runs: list[Run] = []

    def collect(body: tuple[Step, ...]) -> None:
        for s in body:
            if isinstance(s, Run):
                runs.append(s)
            elif isinstance(s, Each):
                collect(s.body)
            else:
                collect(s.then_body)
                collect(s.else_body)

    collect(step.body)
    outer_plans = [
        p for r in runs if (p := lookup_plan(plans, r)) is not None and not p.inner_shift
    ]
    return bool(outer_plans) and all(p.shift > 0 for p in outer_plans)


def shift_nested_each(
    each: Each, lshift: LoopShift, pre_steps: Sequence[Step] = ()
) -> tuple[Each, list[Step]]:
    """Projects outer `lshift` onto a nested `Each` (and its inner prologues) as an atomic unit."""
    outer_subs = dict(lshift.shifted_names)
    if lshift.carry and lshift.result and not lshift.tiled:
        outer_subs[lshift.carry] = lshift.result
    local_defs = set(unpack_names(each.carry))
    for s in each.body:
        if isinstance(s, Run):
            local_defs.update((s.bind, *s.all_outputs()))
        elif isinstance(s, Each) and s.bind:
            local_defs.update(unpack_names(s.bind))

    def patch_run(s: Run, ren: Mapping[str, str], suffix: bool) -> Run:
        pos = tuple(
            Index(var=c.var, shift=max(1, c.shift))
            if isinstance(c, Index) and c.var == lshift.loop_var
            else c
            for c in s.position
        )
        ops = tuple(Operand(name=ren.get(o.name, o.name), access=o.access) for o in s.operands)
        moves = tuple(ren.get(m, m) for m in s.move_operands)
        if suffix and not s.bind.endswith("_next"):
            return s.model_copy(
                update={
                    "bind": f"{s.bind}_next",
                    "output": f"{s.output}_next",
                    "outputs": tuple(f"{o}_next" for o in s.outputs),
                    "position": pos,
                    "operands": ops,
                    "move_operands": moves,
                }
            )
        return s.model_copy(update={"position": pos, "operands": ops, "move_operands": moves})

    new_pre: list[Step] = []
    init_subs = dict(outer_subs)
    body_subs = {k: v for k, v in outer_subs.items() if k not in local_defs}
    for st in pre_steps:
        if isinstance(st, Run):
            patched = patch_run(st, init_subs, suffix=True)
            new_pre.append(patched)
            init_subs[st.bind], init_subs[st.output] = patched.bind, patched.output
            if st.bind not in local_defs:
                body_subs[st.bind] = patched.bind
            if st.output not in local_defs:
                body_subs[st.output] = patched.output
        else:
            new_pre.append(st)

    def patch_body(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                out.append(patch_run(s, body_subs, suffix=False))
            elif isinstance(s, Each):
                out.append(
                    s.model_copy(
                        update={"init": sub_packed(s.init, body_subs), "body": patch_body(s.body)}
                    )
                )
            else:
                tb, eb = patch_body(s.then_body), patch_body(s.else_body)
                out.append(s.model_copy(update={"then_body": tb, "else_body": eb}))
        return tuple(out)

    res = each.result
    if res and f"{res}_next" in local_defs and res not in local_defs:
        res = f"{res}_next"
    bind_ren = {t: f"{t}_next" for t in unpack_names(each.bind) if not t.endswith("_next")}
    new_bind = sub_packed(each.bind, bind_ren) if bind_ren else each.bind
    upd_each = each.model_copy(
        update={
            "bind": new_bind,
            "init": sub_packed(each.init, init_subs),
            "result": res,
            "body": patch_body(each.body),
        }
    )
    return upd_each, new_pre
