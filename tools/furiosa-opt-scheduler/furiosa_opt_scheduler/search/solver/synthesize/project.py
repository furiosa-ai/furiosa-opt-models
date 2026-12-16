"""Packed-tuple identifier helpers, carry-pair detection, and shifted `Run` projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....ir.schedule import At, Each, Index, IteratorKind, Operand, Position, Run, Step
from ....ir.schedule import layout as ly
from ....ir.schedule import method as sm
from ...program import loops
from .order import PlanMap, lookup_plan

__all__ = [
    "LoopShift",
    "collect_uses",
    "hoisted_carry",
    "make_loop_shift",
    "project_run",
    "sub_packed",
    "unpack_names",
]

SKIP_TOKS = frozenset(
    {"_", "Default::default", "Default::default()", "Carry::zero", "Carry::zero()"}
)


def unpack_names(text: str | None) -> tuple[str, ...]:
    """Splits a Rust binding or tuple expression into identifier tokens."""
    cleaned = (text or "").replace("(", " ").replace(")", " ").replace(",", " ")
    return tuple(tok for tok in cleaned.split() if tok not in SKIP_TOKS)


def sub_packed(text: str | None, mapping: Mapping[str, str]) -> str | None:
    """Substitutes identifier tokens inside a single name or packed Rust tuple expression."""
    if text is None or not mapping:
        return text
    if text in mapping:
        return mapping[text]
    if "(" not in text:
        return text
    parts, tok = list[str](), list[str]()
    for ch in text:
        if ch in "(), ":
            if tok:
                word = "".join(tok)
                parts.append(mapping.get(word, word))
                tok.clear()
            parts.append(ch)
        else:
            tok.append(ch)
    if tok:
        parts.append(mapping.get("".join(tok), "".join(tok)))
    return "".join(parts)


def collect_uses(steps: Sequence[Step]) -> frozenset[str]:
    """Collects all operand and `Each.init` identifier tokens referenced inside `steps`."""
    uses: set[str] = set()
    for step in steps:
        if isinstance(step, Run):
            uses.update(opnd.name for opnd in step.operands)
        elif isinstance(step, Each):
            uses.update(unpack_names(step.init))
            uses.update(collect_uses(step.body))
        else:
            uses.update(collect_uses(step.then_body))
            uses.update(collect_uses(step.else_body))
    return frozenset(uses)


@dataclass(frozen=True, slots=True)
class LoopShift:
    """Steady-state operand substitution map for shifted runs inside one `Each` loop."""

    loop_var: str
    axis: str
    tiled: bool
    carry: str | None
    result: str | None
    shifted_names: Mapping[str, str]

    def operand_subs(self, run: Run) -> dict[str, str]:
        """Returns operand rename map for one shifted `run` inside this loop's steady-state body."""
        subs = dict(self.shifted_names)
        if (
            self.carry
            and self.result
            and (not self.tiled or (self.axis, IteratorKind.PARALLEL) not in run.axes)
        ):
            subs[self.carry] = self.result
        return subs


def make_loop_shift(
    each: Each,
    body: tuple[Step, ...],
    plans: PlanMap,
    carry_res: tuple[str | None, str | None],
    is_outer: bool,
) -> LoopShift | None:
    """Builds a producer-closed `LoopShift` map for runs and nested `Each` blocks."""
    cands: list[tuple[frozenset[str], frozenset[str]]] = []
    body_defs, aliases = set[str](), dict[str, str]()
    carry_toks = frozenset(unpack_names(carry_res[0]))

    def step_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r
            for s in steps
            for r in (
                (s,) if isinstance(s, Run) else step_runs(s.body) if isinstance(s, Each)
                else (*step_runs(s.then_body), *step_runs(s.else_body))
            )
        ]  # fmt: skip

    def free_uses(step: Each) -> frozenset[str]:
        loc = set(unpack_names(step.carry)) | {
            nm for r in step_runs(step.body) for nm in (r.bind, *r.all_outputs())
        }
        return frozenset(
            u for u in (*unpack_names(step.init), *collect_uses(step.body)) if u not in loc
        )

    def walk(steps: tuple[Step, ...]) -> None:
        for step in steps:
            if isinstance(step, Run):
                defs = frozenset((step.bind, step.output, *step.outputs))
                body_defs.update(defs)
                plan = lookup_plan(plans, step)
                if plan is not None and plan.shift > 0 and (plan.inner_shift != is_outer):
                    cands.append((defs, frozenset(o.name for o in step.operands)))
            elif isinstance(step, Each):
                if step.bind:
                    body_defs.update(unpack_names(step.bind))
                    if step.result and step.bind != step.result:
                        aliases[step.bind] = step.result
                runs = step_runs(step.body)
                body_defs.update(nm for r in runs for nm in (r.bind, *r.all_outputs()))
                outer_p = [p for r in runs if (p := lookup_plan(plans, r)) and not p.inner_shift]
                if (
                    is_outer and step.bind and step.tile is None and outer_p
                    and all(p.shift > 0 for p in outer_p)
                ):  # fmt: skip
                    cands.append((frozenset(unpack_names(step.bind)), free_uses(step)))
                elif is_outer and each.tile is None and step.tile is not None:
                    walk(step.body)

    walk(body)
    body_defs -= carry_toks
    while cands:
        shifted = {nm for ds, _ in cands for nm in ds}
        for ab, ar in aliases.items():
            if ar in shifted:
                shifted.add(ab)
        nxt = [c for c in cands if not any(u in body_defs and u not in shifted for u in c[1])]
        if len(nxt) == len(cands):
            break
        cands = nxt
    names = {nm: f"{nm}_next" for ds, _ in cands for nm in ds}
    if not names:
        return None
    return LoopShift(each.var, each.axis, each.tile is not None, carry_res[0], carry_res[1], names)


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


def project_run(
    run: Run,
    plans: PlanMap,
    loop_vars: tuple[str | None, str | None],
    drop_var: str | None,
    lshift: LoopShift | None = None,
) -> Run:
    """Projects solved execution unit and modulo shift onto one `Run`."""
    if (plan := lookup_plan(plans, run)) is None:
        return run
    outer_var, cur_var = loop_vars
    shift_var = cur_var if plan.inner_shift else outer_var
    if drop_var is not None and shift_var == drop_var:
        shift_var = None
    can_shift = (
        plan.shift > 0
        and shift_var is not None
        and (
            plan.inner_shift
            or (
                lshift is not None
                and shift_var == lshift.loop_var
                and run.bind in lshift.shifted_names
            )
        )
    )
    pos, shifted = list[Position](), False
    indexed = run.call is not None and run.call.endswith("_at")
    for coord in run.position:
        if drop_var is not None and isinstance(coord, Index) and coord.var == drop_var:
            if indexed:
                pos.append(At(step=coord.shift))
            continue
        if can_shift and isinstance(coord, Index) and coord.var == shift_var:
            pos.append(Index(var=coord.var, shift=plan.shift))
            shifted = True
        else:
            pos.append(coord)
    if can_shift and not shifted and shift_var is not None:
        pos.append(Index(var=shift_var, shift=plan.shift))
        shifted = True
    suf = "_next" if shifted else ""
    tu, em = run.tu, run.exec_method
    match run.method:
        case sm.DirectMethod() if plan.dual_unit or run.tu is not None or em is not None:
            tu = plan.choice.unit if em is None or run.tu is not None else None
            em = sm.DirectMethod(tu=plan.choice.unit) if em is not None else None
        case sm.SwitchMethod(switch=sw) if plan.dual_unit or run.tu is not None or em is not None:
            tu = plan.choice.unit if em is None or run.tu is not None else None
            em = sm.SwitchMethod(tu=plan.choice.unit, switch=sw) if em is not None else None
        case _:
            pass
    ops, moves, outs = run.operands, run.move_operands, run.outputs
    if shifted and lshift is not None and shift_var == lshift.loop_var:
        subs = lshift.operand_subs(run)
        ops = tuple(Operand(name=subs.get(o.name, o.name), access=o.access) for o in ops)
        moves = tuple(subs.get(m, m) for m in moves)
        outs = tuple(f"{o}_next" for o in outs)
    upd = {
        "bind": run.bind + suf, "output": run.output + suf, "outputs": outs,
        "tu": tu, "exec_method": em, "position": tuple(pos),
        "operands": ops, "move_operands": moves,
    }  # fmt: skip
    return run.model_copy(update=upd)
