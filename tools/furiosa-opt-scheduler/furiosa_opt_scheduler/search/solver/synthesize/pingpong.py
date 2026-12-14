"""2-step post-contract `Tile<Axis, 2>` ping-pong synthesis for inner TRF prefetches."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce

from ....ir.schedule import At, Each, Index, Operand, Position, Run, Step
from .epilogue import replace_loop_pos

__all__ = ["pack_tuple", "pingpong_each"]


def pack_tuple(items: Sequence[str]) -> str:
    """Formats carried loop state names into Rust tuple syntax."""
    if len(items) == 1:
        return items[0]
    if len(items) <= 3:
        return f"({', '.join(items)})"
    return reduce(lambda a, b: f"({a}, {b})", items)


def pingpong_each(each: Each, shifted: Sequence[Run]) -> tuple[Each, tuple[Run, ...]]:
    """Unrolls an inner `Each` by 2 into `Tile<Axis, 2>` with post-contract ping-pong prefetches."""
    has_base = each.has_init_carry
    raw_init = each.init if each.init is not None else each.carry
    base_init = "Carry::zero()" if raw_init in ("Default::default()", "") else raw_init
    base_res = each.result or each.carry
    base_bind = each.bind or (base_res if has_base else None)

    def shift_pos(
        pos: tuple[Position, ...], delta: int, exact: int | None = None
    ) -> tuple[Position, ...]:
        return tuple(
            Index(var=c.var, shift=c.shift + delta if exact is None else exact)
            if isinstance(c, Index) and c.var == each.var
            else c
            for c in pos
        )

    def clone_steps(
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
                sub_m = {k: v for k, v in subs.items() if k != s.carry}
                nb = f"{s.bind}{suf}" if s.bind is not None else None
                sub_b = clone_steps(s.body, delta, suf, sub_m)
                if s.bind is not None and nb is not None:
                    subs[s.bind] = nb
                nr = sub_m.get(s.result, f"{s.result}{suf}") if s.result is not None else None
                ni = subs.get(s.init, s.init) if s.init is not None else None
                out.append(
                    s.model_copy(update={"init": ni, "bind": nb, "result": nr, "body": sub_b})
                )
            else:
                out.append(s.model_copy(update={
                    "then_body": clone_steps(s.then_body, delta, suf, dict(subs)),
                    "else_body": clone_steps(s.else_body, delta, suf, dict(subs)),
                }))  # fmt: skip
        return tuple(out)

    s_binds = frozenset(run.bind for run in shifted)
    rest = tuple(s for s in each.body if not (isinstance(s, Run) and s.bind in s_binds))
    pro_r, b_r, nxt_r = list[Run](), list[Run](), list[Run]()
    inits, carries, results, subs_b = list[str](), list[str](), list[str](), dict[str, str]()
    for run in shifted:
        base, bout = run.bind.removesuffix("_next"), run.output.removesuffix("_next")
        pb, po = f"{base}_init", f"{bout}_init"
        p_pos = replace_loop_pos(run.position, each.var, At(step=0))
        pro_r.append(run.model_copy(update={"bind": pb, "output": po, "position": p_pos}))
        b_r.append(run.model_copy(update={
            "bind": f"{base}_b", "output": f"{bout}_b",
            "position": shift_pos(run.position, 0, 1),
        }))  # fmt: skip
        nxt_r.append(run.model_copy(update={"position": shift_pos(run.position, 0, 2)}))
        inits.append(pb)
        carries.append(base)
        results.append(run.bind)
        subs_b[base], subs_b[bout] = f"{base}_b", f"{bout}_b"

    subs_a: dict[str, str] = {}
    steps_a = clone_steps(rest, 0, "_a", subs_a)
    if has_base:
        subs_b[each.carry] = subs_a.get(base_res, base_res)
    steps_b = clone_steps(rest, 1, "_b", subs_b)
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
