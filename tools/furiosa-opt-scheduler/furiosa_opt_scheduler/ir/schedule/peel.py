"""Nested-loop shift projection, epilogue consumer/unbound checks, and 2-slot ping-pong."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .names import pack_tuple, replace_loop_pos, sub_packed, unpack_names
from .terms import At, Index, Operand, OpRole, Position
from .tree import Each, Run, Step

__all__ = [
    "PeeledItem",
    "epilogue_unbound",
    "select_consumers",
    "shift_nested_each",
    "unroll_pingpong",
]


@dataclass(frozen=True, slots=True)
class PeeledItem:
    """One shifted step pairing its original base node, projected steady node, and shift offset."""

    orig: Run | Each
    proj: Run | Each
    shift: int

    def base_names(self) -> tuple[str, ...]:
        if isinstance(self.orig, Each):
            return tuple(dict.fromkeys(unpack_names(self.orig.bind)))
        return tuple(dict.fromkeys((self.orig.bind, self.orig.output, *self.orig.outputs)))

    def is_pure_prefetch(
        self, local_scope: frozenset[str], shifted_outs: frozenset[str] = frozenset()
    ) -> bool:
        if not isinstance(self.proj, Run) or self.shift != 1:
            return False
        if self.proj.role is OpRole.STORE or self.proj.call in ("write_at", "write2_at"):
            return False
        scope = (
            (local_scope - shifted_outs)
            if (isinstance(self.orig, Run) and not self.orig.position)
            else local_scope
        )
        return not any(o.name in scope for o in self.proj.operands)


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
                for tok in unpack_names(step.init):
                    if tok in body_locals and tok not in scope_bound:
                        missing.add(tok)
                walk(step.body, scope_bound | set(unpack_names(step.carry)))
                if step.bind is not None:
                    scope_bound.update(unpack_names(step.bind))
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

    def uses_any(st: Step) -> bool:
        if isinstance(st, Run):
            return any(o.name in tainted for o in st.operands)
        if isinstance(st, Each):
            return (st.init in tainted) or any(uses_any(ch) for ch in st.body)
        return any(uses_any(ch) for ch in (*st.then_body, *st.else_body))

    chosen: list[Step] = []
    for st in body:
        if isinstance(st, Run):
            if st.bind not in shifted_binds and any(o.name in tainted for o in st.operands):
                chosen.append(st)
                tainted.update((st.bind, *st.all_outputs()))
        elif uses_any(st):
            chosen.append(st)
            if isinstance(st, Each) and st.bind:
                tainted.update(unpack_names(st.bind))
    return tuple(chosen)


def shift_nested_each(
    each: Each, loop_var: str, outer_subs: Mapping[str, str], offset: int = 1
) -> Each:
    """Projects an outer loop shift onto a nested `Each` as an atomic unit."""
    local_defs = set(unpack_names(each.carry))
    for s in each.body:
        if isinstance(s, Run):
            local_defs.update((s.bind, *s.all_outputs()))
        elif isinstance(s, Each) and s.bind:
            local_defs.update(unpack_names(s.bind))
    body_subs = {k: v for k, v in outer_subs.items() if k not in local_defs}

    def patch_body(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                pos = tuple(
                    Index(var=c.var, shift=max(offset, c.shift))
                    if isinstance(c, Index) and c.var == loop_var
                    else c
                    for c in s.position
                )
                ops = tuple(
                    Operand(name=body_subs.get(o.name, o.name), access=o.access) for o in s.operands
                )
                mvs = tuple(body_subs.get(m, m) for m in s.move_operands)
                out.append(
                    s.model_copy(update={"position": pos, "operands": ops, "move_operands": mvs})
                )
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
    bind_ren = {t: f"{t}_next" for t in unpack_names(each.bind)}
    return each.model_copy(
        update={
            "bind": sub_packed(each.bind, bind_ren) if bind_ren else each.bind,
            "init": sub_packed(each.init, outer_subs),
            "result": res,
            "body": patch_body(each.body),
        }
    )


def unroll_pingpong(each: Each, binds: Sequence[str]) -> tuple[Each, tuple[Run, ...]]:
    """Unrolls an untiled `Each` by 2 into `Tile<Axis, 2>` with post-contract ping-pong."""
    has_base = each.has_init_carry
    raw_init = each.init if each.init is not None else each.carry
    base_init = "Carry::zero()" if raw_init in ("Default::default()", "") else raw_init
    base_res = each.result or each.carry
    base_bind = each.bind or (base_res if has_base else None)
    target_set = frozenset(binds)
    shifted = tuple(s for s in each.body if isinstance(s, Run) and s.bind in target_set)
    rest = tuple(s for s in each.body if not (isinstance(s, Run) and s.bind in target_set))

    def shift_pos(
        pos: tuple[Position, ...], delta: int, exact: int | None = None
    ) -> tuple[Position, ...]:
        return tuple(
            Index(var=c.var, shift=c.shift + delta if exact is None else exact)
            if isinstance(c, Index) and c.var == each.var
            else c
            for c in pos
        )

    def clone(
        steps: tuple[Step, ...], delta: int, suf: str, subs: dict[str, str]
    ) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                ops = tuple(
                    Operand(name=subs.get(o.name, o.name), access=o.access) for o in s.operands
                )
                mvs = tuple(subs.get(m, m) for m in s.move_operands)
                nb, no = f"{s.bind}{suf}", f"{s.output}{suf}"
                nos = tuple(f"{o}{suf}" for o in s.outputs)
                subs[s.bind], subs[s.output] = nb, no
                for old_o, new_o in zip(s.outputs, nos, strict=True):
                    subs[old_o] = new_o
                out.append(s.model_copy(update={
                    "bind": nb, "output": no, "outputs": nos,
                    "position": shift_pos(s.position, delta), "operands": ops, "move_operands": mvs,
                }))  # fmt: skip
            elif isinstance(s, Each):
                carry_set = frozenset(unpack_names(s.carry))
                sub_m = {k: v for k, v in subs.items() if k not in carry_set}
                nb = f"{s.bind}{suf}" if s.bind is not None else None
                sub_b = clone(s.body, delta, suf, sub_m)
                if s.bind is not None and nb is not None:
                    subs[s.bind] = nb
                nr = sub_m.get(s.result, f"{s.result}{suf}") if s.result is not None else None
                upd_e = {"init": sub_packed(s.init, subs), "bind": nb, "result": nr, "body": sub_b}
                out.append(s.model_copy(update=upd_e))
            else:
                out.append(s.model_copy(update={
                    "then_body": clone(s.then_body, delta, suf, dict(subs)),
                    "else_body": clone(s.else_body, delta, suf, dict(subs)),
                }))  # fmt: skip
        return tuple(out)

    pro_r, b_r, nxt_r = list[Run](), list[Run](), list[Run]()
    inits, carries, results, subs_b = list[str](), list[str](), list[str](), dict[str, str]()
    for run in shifted:
        base, bout = run.bind, run.output
        pb, po = f"{base}_init", f"{bout}_init"
        p_pos = replace_loop_pos(run.position, each.var, At(step=0))
        pro_r.append(run.model_copy(update={"bind": pb, "output": po, "position": p_pos}))
        b_r.append(run.model_copy(update={
            "bind": f"{base}_b", "output": f"{bout}_b", "position": shift_pos(run.position, 0, 1),
        }))  # fmt: skip
        nxt_r.append(run.model_copy(update={
            "bind": f"{base}_next", "output": f"{bout}_next",
            "position": shift_pos(run.position, 0, 2),
        }))  # fmt: skip
        inits.append(pb)
        carries.append(base)
        results.append(f"{base}_next")
        subs_b[base], subs_b[bout] = f"{base}_b", f"{bout}_b"

    subs_a: dict[str, str] = {}
    steps_a = clone(rest, 0, "_a", subs_a)
    if has_base:
        subs_b[each.carry] = subs_a.get(base_res, base_res)
    steps_b = clone(rest, 1, "_b", subs_b)
    res_b = subs_b.get(base_res, base_res)
    exits = ["_" for _ in shifted]
    upd = {
        "tile": 2,
        "body": (*steps_a, *b_r, *steps_b, *nxt_r),
        "init": pack_tuple([base_init, *inits] if has_base else inits),
        "carry": pack_tuple([each.carry, *carries] if has_base else carries),
        "result": pack_tuple([res_b, *results] if has_base else results),
        "bind": pack_tuple([base_bind or "_", *exits] if has_base else exits),
    }
    return each.model_copy(update=upd), tuple(pro_r)
