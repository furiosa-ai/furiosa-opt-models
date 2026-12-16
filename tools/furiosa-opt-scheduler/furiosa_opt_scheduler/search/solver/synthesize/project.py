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
    "LoopShift", "collect_uses", "hoisted_carry", "make_loop_shift",
    "project_run", "sub_packed", "unpack_names",
]  # fmt: skip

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
    each: Each, body: tuple[Step, ...], plans: PlanMap,
    carry_res: tuple[str | None, str | None], is_outer: bool,
) -> LoopShift | None:  # fmt: skip
    """Builds a `LoopShift` map for runs and nested `Each` blocks shifted along `each.var`."""
    names: dict[str, str] = {}

    def nested_shifted(step: Each) -> bool:
        runs: list[Run] = []

        def collect(inner: tuple[Step, ...]) -> None:
            for s in inner:
                if isinstance(s, Run):
                    runs.append(s)
                elif isinstance(s, Each):
                    collect(s.body)
                else:
                    collect(s.then_body)
                    collect(s.else_body)

        collect(step.body)
        outer_p = [
            p for r in runs if (p := lookup_plan(plans, r)) is not None and not p.inner_shift
        ]
        return bool(outer_p) and all(p.shift > 0 for p in outer_p)

    def walk(steps: tuple[Step, ...], nested: bool = False) -> None:
        for step in steps:
            if isinstance(step, Run):
                plan = lookup_plan(plans, step)
                if plan is None or plan.shift <= 0:
                    continue
                if not plan.inner_shift if nested else (is_outer or plan.inner_shift):
                    for nm in (step.bind, step.output, *step.outputs):
                        names[nm] = f"{nm}_next"
            elif isinstance(step, Each):
                if is_outer and step.bind and step.tile is None and nested_shifted(step):
                    for tok in unpack_names(step.bind):
                        names[tok] = f"{tok}_next"
                elif each.tile is None and step.tile is not None:
                    walk(step.body, nested=True)

    walk(body)
    if not names:
        return None
    carry_toks = frozenset(unpack_names(carry_res[0]))
    step_nodes: list[tuple[tuple[str, ...], frozenset[str]]] = []

    def gather_nodes(steps: tuple[Step, ...]) -> None:
        for step in steps:
            if isinstance(step, Run):
                defs = tuple(dict.fromkeys((step.bind, *step.all_outputs())))
                step_nodes.append((defs, frozenset(o.name for o in step.operands)))
            elif isinstance(step, Each):
                if each.tile is None and step.tile is not None:
                    gather_nodes(step.body)
                elif step.bind:
                    step_nodes.append((unpack_names(step.bind), collect_uses((step,))))

    gather_nodes(body)
    local_defs = frozenset(d for defs, _ in step_nodes for d in defs) - carry_toks
    changed = True
    while changed:
        changed = False
        for defs, uses in step_nodes:
            if any(d in names for d in defs) and any(
                u in local_defs and u not in names for u in uses
            ):
                for d in defs:
                    if names.pop(d, None) is not None:
                        changed = True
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
            loops.is_store(step, layouts) and step.bind == each.result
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
    own_out = (
        lshift.loop_var if lshift is not None and run.bind in lshift.shifted_names else outer_var
    )
    shift_var = cur_var if plan.inner_shift else own_out
    if drop_var is not None and shift_var == drop_var:
        shift_var = None
    in_lshift = (
        lshift is not None and shift_var == lshift.loop_var and run.bind in lshift.shifted_names
    )
    can_shift = plan.shift > 0 and shift_var is not None and (
        in_lshift or (plan.inner_shift and (lshift is None or shift_var != lshift.loop_var))
    )  # fmt: skip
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
