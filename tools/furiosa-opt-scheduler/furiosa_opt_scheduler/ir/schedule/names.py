"""Tuple-carry name helpers, SSA scope collectors, and epilogue step remapping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce

from .terms import At, Index, Operand, Position
from .tree import Each, Run, Step

__all__ = [
    "EpilogueFrame",
    "SKIP_TOKS",
    "ZERO_INIT_TOKS",
    "collect_locals",
    "collect_uses",
    "has_zero_init",
    "is_indexed_call",
    "pack_tuple",
    "raw_slots",
    "remap_step",
    "replace_loop_pos",
    "sub_packed",
    "unpack_names",
    "zip_tuple_map",
]

ZERO_INIT_TOKS = frozenset(
    {"", "Default::default", "Default::default()", "Carry::zero", "Carry::zero()"}
)
SKIP_TOKS = frozenset({"_", *ZERO_INIT_TOKS})


@dataclass(frozen=True, slots=True)
class EpilogueFrame:
    """Substitution context for emitting one peeled prologue or epilogue stage at `position`."""

    loop_var: str
    position: At
    suffix: str


def is_indexed_call(call: str | None) -> bool:
    """Returns `True` iff `call` expects an explicit coordinate index even when a loop is elided."""
    return call is not None and call.split("_")[-1] == "at"


def raw_slots(text: str | None) -> tuple[str, ...]:
    """Splits a Rust binding or tuple expression into raw slot tokens including zero-init tokens."""
    if not text:
        return ()
    cleaned = text.replace("(", " ").replace(")", " ").replace(",", " ")
    return tuple(tok for tok in cleaned.split() if tok)


def unpack_names(text: str | None) -> tuple[str, ...]:
    """Splits a Rust binding or tuple expression into non-sentinel identifier tokens."""
    return tuple(tok for tok in raw_slots(text) if tok not in SKIP_TOKS)


def has_zero_init(text: str | None) -> bool:
    """Returns `True` iff `text` or any slot inside a tuple init is a zero/default initializer."""
    if text is None or text in ZERO_INIT_TOKS:
        return True
    slots = raw_slots(text)
    return not slots or any(tok in ZERO_INIT_TOKS for tok in slots)


def zip_tuple_map(lhs: str | None, rhs: str | None) -> dict[str, str]:
    """Builds an elementwise rename map between matching single or tuple expressions."""
    if not lhs or not rhs or lhs == rhs:
        return {}
    l_slots, r_slots = raw_slots(lhs), raw_slots(rhs)
    if len(l_slots) != len(r_slots):
        return {lhs: rhs} if lhs not in SKIP_TOKS else {}
    return {
        lk: rk for lk, rk in zip(l_slots, r_slots, strict=True) if lk not in SKIP_TOKS and lk != rk
    }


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


def pack_tuple(items: Sequence[str]) -> str:
    """Formats carried loop state names into Rust tuple syntax."""
    if len(items) == 1:
        return items[0]
    if len(items) <= 3:
        return f"({', '.join(items)})"
    return reduce(lambda a, b: f"({a}, {b})", items)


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


def collect_locals(steps: tuple[Step, ...]) -> frozenset[str]:
    """Collects all loop-local binding and output names defined inside `steps`."""
    names: set[str] = set()
    for step in steps:
        if isinstance(step, Run):
            names.add(step.bind)
            names.update(step.all_outputs())
        elif isinstance(step, Each):
            if step.bind is not None:
                names.update(unpack_names(step.bind))
            names.update(collect_locals(step.body))
        else:
            names.update(collect_locals(step.then_body))
            names.update(collect_locals(step.else_body))
    return frozenset(names)


def replace_loop_pos(
    positions: tuple[Position, ...], loop_var: str, replacement: At
) -> tuple[Position, ...]:
    """Replaces `Index(var=loop_var)` in `positions` with `replacement`, preserving empty `()`."""
    if not positions:
        return ()
    replaced, out = False, list[Position]()
    for coord in positions:
        if isinstance(coord, Index) and coord.var == loop_var:
            out.append(replacement)
            replaced = True
        else:
            out.append(coord)
    return tuple(out) if replaced else (replacement, *out)


def remap_step(step: Step, frame: EpilogueFrame, subs: Mapping[str, str]) -> Step:
    """Rewrites `step` for a peeled prologue or epilogue stage, replacing `frame.loop_var`."""
    if isinstance(step, Run):
        pos = replace_loop_pos(step.position, frame.loop_var, frame.position)
        ops = tuple(Operand(name=subs.get(o.name, o.name), access=o.access) for o in step.operands)
        moves = tuple(subs.get(nm, nm) for nm in step.move_operands)
        outs = tuple(f"{o}{frame.suffix}" for o in step.outputs)
        return step.model_copy(
            update={
                "bind": f"{step.bind}{frame.suffix}", "output": f"{step.output}{frame.suffix}",
                "outputs": outs, "position": pos, "operands": ops, "move_operands": moves,
            }
        )  # fmt: skip
    if isinstance(step, Each):
        carry_set = frozenset(unpack_names(step.carry))
        inner_subs = {k: v for k, v in subs.items() if k not in carry_set}
        sub_body: list[Step] = []
        for child in step.body:
            remapped = remap_step(child, frame, inner_subs)
            sub_body.append(remapped)
            if isinstance(child, Run) and isinstance(remapped, Run):
                inner_subs[child.bind], inner_subs[child.output] = remapped.bind, remapped.output
                for old_o, new_o in zip(child.outputs, remapped.outputs, strict=True):
                    inner_subs[old_o] = new_o
        bind_map = {t: f"{t}{frame.suffix}" for t in unpack_names(step.bind)}
        return step.model_copy(
            update={
                "init": sub_packed(step.init, subs), "bind": sub_packed(step.bind, bind_map),
                "result": sub_packed(step.result, inner_subs), "body": tuple(sub_body),
            }
        )  # fmt: skip
    tb = tuple(remap_step(child, frame, subs) for child in step.then_body)
    eb = tuple(remap_step(child, frame, subs) for child in step.else_body)
    return step.model_copy(update={"then_body": tb, "else_body": eb})
