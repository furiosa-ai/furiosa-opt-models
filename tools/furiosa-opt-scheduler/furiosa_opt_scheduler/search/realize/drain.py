"""Assignment-derived expected loop drain depths for realization checking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...ir import schedule as sc
from ..program import Assignment, Program, loops
from ..solver.synthesize.epilogue import collect_locals, epilogue_unbound, select_consumers
from ..solver.synthesize.project import collect_uses, unpack_names

__all__ = ["LoopPlan", "expected_drains", "expected_loop_plans"]


@dataclass(frozen=True, slots=True)
class LoopPlan:
    """Assignment-derived drain depth, shifted producers, and local defs for one source `Each`."""

    drain: int
    shifted_ops: Mapping[str, int]
    local_defs: frozenset[str]
    carry_names: frozenset[str]
    carry_binds: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class OpPlan:
    """Minimal per-operation assignment fields needed to predict loop drain."""

    shift: int
    inner_shift: bool
    hoisted: bool


@dataclass(frozen=True, slots=True)
class ShiftItem:
    """One shifted step inside a source `Each` loop with its shift depth and base names."""

    step: sc.Run | sc.Each
    shift: int
    base_names: tuple[str, ...]

    def is_pure_prefetch(self, local_scope: frozenset[str]) -> bool:
        if isinstance(self.step, sc.Each):
            return False
        return self.shift == 1 and not any(o.name in local_scope for o in self.step.operands)


def expected_loop_plans(
    source: sc.ScheduleIr, program: Program, assignment: Assignment
) -> dict[tuple[int, ...], LoopPlan]:
    """Computes assignment-derived `LoopPlan` for every `Each` node path in `source`."""
    plans: dict[tuple[str, str], OpPlan] = {}
    for dec in assignment.operations:
        op = program.parameters.operations[dec.operation]
        out_nm = program.parameters.tensors[int(op.output)].name
        ch = program.parameters.choices[dec.operation][int(dec.choice)]
        pl = OpPlan(dec.shift, op.inner_shift, ch.hoisted)
        plans[(op.named, out_nm)] = pl
        plans.setdefault((op.named, ""), pl)
    layouts = {t.name: t for t in source.tensors}
    loop_plans: dict[tuple[int, ...], LoopPlan] = {}

    def lookup(run: sc.Run) -> OpPlan | None:
        return plans.get((run.named, run.output)) or plans.get((run.named, ""))

    def hoisted_carry_pair(each: sc.Each) -> tuple[sc.Run | None, sc.Run | None]:
        cin, cout = None, None
        for s in each.body:
            if not isinstance(s, sc.Run) or not (pl := lookup(s)) or not pl.hoisted:
                continue
            ops = s.operands
            if loops.is_load(s, layouts) and len(ops) == 1 and ops[0].name == each.carry:
                cin = s
            elif (
                loops.is_store(s, layouts) and s.bind == each.result
                and len(ops) == 2 and ops[1].name == each.carry
            ):  # fmt: skip
                cout = s
        return (cin, cout) if cin is not None and cout is not None else (None, None)

    def nested_outer_shift(each: sc.Each) -> int:
        runs: list[sc.Run] = []

        def gather(body: tuple[sc.Step, ...]) -> None:
            for s in body:
                if isinstance(s, sc.Run):
                    runs.append(s)
                elif isinstance(s, sc.Each):
                    gather(s.body)
                else:
                    gather((*s.then_body, *s.else_body))

        gather(each.body)
        outer_p = [pl for r in runs if (pl := lookup(r)) is not None and not pl.inner_shift]
        return max(p.shift for p in outer_p) if outer_p and all(p.shift > 0 for p in outer_p) else 0

    def loop_shifted(
        each: sc.Each, kept: tuple[sc.Step, ...], eff_carry: str | None,
        is_outer: bool, outer_sh: frozenset[str] = frozenset(),
    ) -> tuple[ShiftItem, ...]:  # fmt: skip
        raw, names = list[ShiftItem](), set[str]()
        nodes: list[tuple[tuple[str, ...], frozenset[str]]] = []

        def add_steps(steps: tuple[sc.Step, ...], nested: bool = False) -> None:
            for s in steps:
                if isinstance(s, sc.Run):
                    defs = tuple(dict.fromkeys((s.bind, *s.all_outputs())))
                    nodes.append((defs, frozenset(o.name for o in s.operands)))
                    pl = lookup(s)
                    if pl is None or pl.shift <= 0 or (pl.hoisted and not nested):
                        continue
                    if (not pl.inner_shift) if nested else (is_outer or pl.inner_shift):
                        raw.append(ShiftItem(s, pl.shift, defs))
                        names.update(defs)
                elif isinstance(s, sc.Each):
                    ok_mid = is_outer or each.bind not in outer_sh
                    if each.tile is None and s.tile is not None and ok_mid:
                        add_steps(s.body, nested=True)
                    elif s.bind:
                        defs = unpack_names(s.bind)
                        nodes.append((defs, collect_uses((s,))))
                        if is_outer and s.tile is None and (sh := nested_outer_shift(s)) > 0:
                            raw.append(ShiftItem(s, sh, defs))
                            names.update(defs)

        add_steps(kept)
        if not raw:
            return ()
        carry_toks = frozenset(unpack_names(eff_carry))
        local_defs = frozenset(d for defs, _ in nodes for d in defs) - carry_toks
        changed = True
        while changed:
            changed = False
            for defs, uses in nodes:
                if any(d in names for d in defs) and any(
                    u in local_defs and u not in names for u in uses
                ):
                    for d in defs:
                        if d in names:
                            names.discard(d)
                            changed = True
        return tuple(item for item in raw if any(nm in names for nm in item.base_names))

    def drain_for_each(
        each: sc.Each, is_outer: bool, outer_sh: frozenset[str], req_exit: bool = False,
    ) -> tuple[LoopPlan, frozenset[str]]:  # fmt: skip
        cin, cout = (
            hoisted_carry_pair(each) if (each.tile is not None or is_outer) else (None, None)
        )
        eff_carry = cin.bind if cin is not None else each.carry
        carry_names = frozenset(unpack_names(each.carry)) | frozenset(unpack_names(eff_carry))
        carry_binds = frozenset(unpack_names(each.bind))
        kept_list: list[sc.Step] = []
        for s in each.body:
            if s is cin or s is cout:
                continue
            if each.tile is not None and isinstance(s, sc.Run) and (pl := lookup(s)) is not None:
                is_out = not is_outer and pl.shift > 0 and not pl.inner_shift and s.bind in outer_sh
                if pl.hoisted or is_out:
                    continue
            kept_list.append(s)
        kept = tuple(kept_list)
        body_locals = collect_locals(kept)
        local_defs = body_locals - carry_names
        shifted = loop_shifted(each, kept, eff_carry, is_outer, outer_sh)
        sh_ops = {nm: it.shift for it in shifted for nm in it.base_names}
        sh_names = frozenset(sh_ops)
        if not shifted:
            return LoopPlan(0, sh_ops, local_defs, carry_names, carry_binds), sh_names
        local_scope = body_locals | frozenset(unpack_names(eff_carry))
        sh_binds = frozenset(it.step.bind for it in shifted if it.step.bind)
        unshifted = tuple(
            s for s in kept if not (isinstance(s, sc.Run | sc.Each) and s.bind in sh_binds)
        )
        unshifted_uses = collect_uses(unshifted)
        carried_items = tuple(
            it for it in shifted
            if not unshifted or it.shift > 1 or any(nm in unshifted_uses for nm in it.base_names)
        )  # fmt: skip
        drain_shifted = tuple(
            it for it in shifted if req_exit or not it.is_pure_prefetch(local_scope)
        )
        is_cut = bool(drain_shifted) and max(it.shift for it in shifted) == 1
        drain_carried = carried_items if is_cut else drain_shifted
        drain_names = frozenset(nm for it in drain_carried for nm in it.base_names)
        consumers = (
            unshifted if is_cut
            else select_consumers(kept, drain_names, sh_binds) if drain_carried else ()
        )  # fmt: skip
        if not consumers or not drain_carried:
            return LoopPlan(0, sh_ops, local_defs, carry_names, carry_binds), sh_names
        carried = frozenset(unpack_names(eff_carry)) | drain_names
        if epilogue_unbound(consumers, body_locals, carried):
            return LoopPlan(0, sh_ops, local_defs, carry_names, carry_binds), sh_names
        dr = max(it.shift for it in drain_carried)
        return LoopPlan(dr, sh_ops, local_defs, carry_names, carry_binds), sh_names

    def walk(
        steps: tuple[sc.Step, ...], path: tuple[int, ...], depth: int,
        outer_sh: frozenset[str], enclosing_res: frozenset[str] = frozenset(),
    ) -> None:  # fmt: skip
        for idx, step in enumerate(steps):
            if isinstance(step, sc.Each):
                cur = (*path, idx)
                live_after = collect_uses(steps[idx + 1 :]) | enclosing_res
                req_exit = (
                    not step.has_init_carry
                    and bool(step.bind)
                    and bool(frozenset(unpack_names(step.bind)) & live_after)
                )
                lp, sh_names = drain_for_each(step, depth == 0, outer_sh, req_exit)
                loop_plans[cur] = lp
                child_res = frozenset(unpack_names(step.result))
                next_sh = (
                    sh_names
                    if (depth == 0 or (step.tile is None and step.bind not in outer_sh))
                    else outer_sh
                )
                walk(step.body, cur, depth + 1, next_sh, child_res)
            elif isinstance(step, sc.Branch):
                walk(step.then_body, (*path, idx, 0), depth, outer_sh, enclosing_res)
                walk(step.else_body, (*path, idx, 1), depth, outer_sh, enclosing_res)

    walk(source.body, (), 0, frozenset())
    return loop_plans


def expected_drains(
    source: sc.ScheduleIr, program: Program, assignment: Assignment
) -> dict[tuple[int, ...], int]:
    """Computes assignment-derived `expected_drain` for every `Each` node path in `source`."""
    return {path: lp.drain for path, lp in expected_loop_plans(source, program, assignment).items()}
