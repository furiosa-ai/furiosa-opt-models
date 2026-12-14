"""Epilogue consumer selection, step remapping, and scope soundness verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....ir.schedule import At, Each, Index, Operand, Position, Run, Step

__all__ = [
    "EpilogueFrame",
    "collect_locals",
    "elide_loop_steps",
    "epilogue_unbound",
    "remap_step",
    "replace_loop_pos",
    "select_consumers",
]


@dataclass(frozen=True, slots=True)
class EpilogueFrame:
    """Substitution context for emitting one epilogue drain stage at `position`."""

    loop_var: str
    position: At
    suffix: str


def collect_locals(steps: tuple[Step, ...]) -> frozenset[str]:
    """Collects all loop-local binding and output names defined inside `steps`."""
    names: set[str] = set()
    for step in steps:
        if isinstance(step, Run):
            names.add(step.bind)
            names.update(step.all_outputs())
        elif isinstance(step, Each):
            if step.bind is not None:
                names.add(step.bind)
            names.update(collect_locals(step.body))
        else:
            names.update(collect_locals(step.then_body))
            names.update(collect_locals(step.else_body))
    return frozenset(names)


def epilogue_unbound(
    epilogues: Sequence[Step], body_locals: frozenset[str], carried: frozenset[str]
) -> frozenset[str]:
    """Returns any loop-local operands referenced by `epilogues` that are not bound in scope."""
    bound, missing = set(carried), set[str]()

    def walk(steps: Sequence[Step], scope_bound: set[str]) -> None:
        for step in steps:
            if isinstance(step, Run):
                for opnd in step.operands:
                    if opnd.name in body_locals and opnd.name not in scope_bound:
                        missing.add(opnd.name)
                scope_bound.add(step.bind)
                scope_bound.update(step.all_outputs())
            elif isinstance(step, Each):
                if (
                    step.init is not None
                    and step.init in body_locals
                    and step.init not in scope_bound
                ):
                    missing.add(step.init)
                walk(step.body, scope_bound | {step.carry})
                if step.bind is not None:
                    scope_bound.add(step.bind)
            else:
                walk(step.then_body, set(scope_bound))
                walk(step.else_body, set(scope_bound))

    walk(epilogues, bound)
    return frozenset(missing)


def select_consumers(
    body: tuple[Step, ...], base_names: frozenset[str], shifted_binds: frozenset[str]
) -> tuple[Step, ...]:
    """Selects non-shifted loop steps that directly or transitively consume shifted handles."""
    tainted = set(base_names)

    def uses_any(step: Step) -> bool:
        if isinstance(step, Run):
            return any(opnd.name in tainted for opnd in step.operands)
        if isinstance(step, Each):
            return (step.init in tainted) or any(uses_any(child) for child in step.body)
        return any(uses_any(child) for child in (*step.then_body, *step.else_body))

    chosen: list[Step] = []
    for step in body:
        if isinstance(step, Run):
            if step.bind in shifted_binds:
                continue
            if any(opnd.name in tainted for opnd in step.operands):
                chosen.append(step)
                tainted.update((step.bind, *step.all_outputs()))
        elif uses_any(step):
            chosen.append(step)
            if isinstance(step, Each) and step.bind:
                tainted.add(step.bind)
    return tuple(chosen)


def remap_step(step: Step, frame: EpilogueFrame, subs: Mapping[str, str]) -> Step:
    """Rewrites `step` for an epilogue drain stage, replacing `frame.loop_var` with `At`."""
    if isinstance(step, Run):
        pos = replace_loop_pos(step.position, frame.loop_var, frame.position)
        operands = tuple(
            Operand(name=subs.get(opnd.name, opnd.name), access=opnd.access)
            for opnd in step.operands
        )
        moves = tuple(subs.get(name, name) for name in step.move_operands)
        remapped_outs = tuple(f"{o}{frame.suffix}" for o in step.outputs)
        return step.model_copy(
            update={
                "bind": f"{step.bind}{frame.suffix}",
                "output": f"{step.output}{frame.suffix}",
                "outputs": remapped_outs,
                "position": pos,
                "operands": operands,
                "move_operands": moves,
            }
        )
    if isinstance(step, Each):
        inner_subs = dict(subs)
        sub_body: list[Step] = []
        for child in step.body:
            remapped = remap_step(child, frame, inner_subs)
            sub_body.append(remapped)
            if isinstance(child, Run) and isinstance(remapped, Run):
                inner_subs[child.bind] = remapped.bind
                inner_subs[child.output] = remapped.output
                for old_o, new_o in zip(child.outputs, remapped.outputs, strict=True):
                    inner_subs[old_o] = new_o
        new_init = subs.get(step.init, step.init) if step.init is not None else None
        new_bind = f"{step.bind}{frame.suffix}" if step.bind is not None else None
        new_res = f"{step.result}{frame.suffix}" if step.result is not None else None
        return step.model_copy(
            update={"init": new_init, "bind": new_bind, "result": new_res, "body": tuple(sub_body)}
        )
    tb = tuple(remap_step(child, frame, subs) for child in step.then_body)
    eb = tuple(remap_step(child, frame, subs) for child in step.else_body)
    return step.model_copy(update={"then_body": tb, "else_body": eb})


def replace_loop_pos(
    positions: tuple[Position, ...], loop_var: str, replacement: At
) -> tuple[Position, ...]:
    """Replaces `Index(var=loop_var)` in `positions` with `replacement`, or prepends it."""
    replaced = False
    out: list[Position] = []
    for coord in positions:
        if isinstance(coord, Index) and coord.var == loop_var:
            out.append(replacement)
            replaced = True
        else:
            out.append(coord)
    return tuple(out) if replaced else (replacement, *out)


def elide_loop_steps(
    steps: tuple[Step, ...], loop_var: str, tile: int, subs: Mapping[str, str]
) -> tuple[Step, ...]:
    """Drops `loop_var` coords, substitutes `{tile}` args, and renames bindings across `steps`."""

    def sub_packed(text: str | None, mapping: Mapping[str, str]) -> str | None:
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
            word = "".join(tok)
            parts.append(mapping.get(word, word))
        return "".join(parts)

    def walk(body: tuple[Step, ...], mapping: Mapping[str, str]) -> tuple[Step, ...]:
        rewritten: list[Step] = []
        for step in body:
            if isinstance(step, Run):
                if loop_var:
                    kept = tuple(
                        c for c in step.position if not (isinstance(c, Index) and c.var == loop_var)
                    )
                    pos: tuple[Position, ...] = kept if kept else (At(step=0),)
                else:
                    pos = step.position
                targs = (
                    tuple(a.replace("{tile}", str(tile)) for a in step.type_args)
                    if tile > 0 and step.type_args
                    else step.type_args
                )
                ops = tuple(
                    Operand(name=mapping.get(o.name, o.name), access=o.access)
                    for o in step.operands
                )
                moves = tuple(mapping.get(m, m) for m in step.move_operands)
                rewritten.append(
                    step.model_copy(
                        update={
                            "position": pos,
                            "type_args": targs,
                            "operands": ops,
                            "move_operands": moves,
                        }
                    )
                )
            elif isinstance(step, Each):
                inner_map = {k: v for k, v in mapping.items() if k != step.carry}
                rewritten.append(
                    step.model_copy(
                        update={
                            "init": sub_packed(step.init, mapping),
                            "result": sub_packed(step.result, inner_map),
                            "body": walk(step.body, inner_map),
                        }
                    )
                )
            else:
                rewritten.append(
                    step.model_copy(
                        update={
                            "then_body": walk(step.then_body, mapping),
                            "else_body": walk(step.else_body, mapping),
                        }
                    )
                )
        return tuple(rewritten)

    return walk(steps, subs)
