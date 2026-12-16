"""Loop hoisting (`Hoist`) and sibling step permutation (`Reorder`) rewrite rules."""

from __future__ import annotations

from ...result import Err, Ok, Result
from .lower import check_order, is_indexed_call, step_key, sub_packed
from .rules import Hoist, Reorder, Violation
from .terms import At, Index, Operand, Position
from .tree import Branch, Each, Run, ScheduleIr, Step

__all__ = ["hoist", "reorder"]


def reorder(ir: ScheduleIr, rule: Reorder) -> Result[ScheduleIr, Violation]:
    """Permutes sibling `Run` or `Each` steps in `scope`, rejecting dependency inversions."""
    err, done, want = list[Violation](), [False], set(rule.order)
    if len(want) != len(rule.order):
        return Err(Violation("Reorder", f"duplicate keys in order {rule.order!r}"))

    def permute_seg(seg: tuple[Step, ...]) -> tuple[Step, ...] | None:
        by_key = {step_key(s): s for s in seg}
        if len(by_key) == len(seg) and set(by_key) == want:
            cand = tuple(by_key[k] for k in rule.order)
            if (msg := check_order(seg, cand)) is not None:
                err.append(Violation("Reorder", msg))
                return seg
            done[0] = True
            return cand
        by_run = {s.bind: s for s in seg if isinstance(s, Run)}
        if len(by_run) == len(rule.order) and set(by_run) == want:
            it = iter(tuple(by_run[b] for b in rule.order))
            cand = tuple(next(it) if isinstance(s, Run) else s for s in seg)
            if (msg := check_order(seg, cand)) is not None:
                err.append(Violation("Reorder", msg))
                return seg
            done[0] = True
            return cand
        return None

    def permute_block(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
        out, seg, matched = list[Step](), list[Step](), False
        for s in seq:
            if isinstance(s, Branch):
                if seg:
                    rep = permute_seg(tuple(seg)) if not matched else None
                    out.extend(rep if rep is not None else seg)
                    matched = matched or rep is not None
                    seg.clear()
                out.append(s)
            else:
                seg.append(s)
        if seg:
            rep = permute_seg(tuple(seg)) if not matched else None
            out.extend(rep if rep is not None else seg)
            matched = matched or rep is not None
        return tuple(out) if matched else None

    def walk(seq: tuple[Step, ...]) -> tuple[Step, ...]:
        if not rule.scope and not done[0] and (hit := permute_block(seq)) is not None:
            return hit
        out: list[Step] = []
        for s in seq:
            if isinstance(s, Each):
                if (
                    not done[0]
                    and rule.scope
                    and s.axis == rule.scope
                    and (hit := permute_block(s.body)) is not None
                ):
                    out.append(s.model_copy(update={"body": hit}))
                    continue
                out.append(s.model_copy(update={"body": walk(s.body)}))
            elif isinstance(s, Branch):
                out.append(s.model_copy(
                    update={"then_body": walk(s.then_body), "else_body": walk(s.else_body)}
                ))  # fmt: skip
            else:
                out.append(s)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Reorder", f"scope {rule.scope!r} order {rule.order!r} not matched"))
    return Ok(ir.model_copy(update={"body": body}))


def hoist(ir: ScheduleIr, rule: Hoist) -> Result[ScheduleIr, Violation]:
    """Hoists a loop-invariant `Run(bind)` or carry `(load, store)` pair out of `Each(axis)`."""
    err, done = list[Violation](), [False]

    def drop_loop_var(run: Run, var: str) -> tuple[Position, ...]:
        indexed = is_indexed_call(run.call)
        return tuple(
            At(step=c.shift) if (indexed and isinstance(c, Index) and c.var == var) else c
            for c in run.position
            if indexed or not (isinstance(c, Index) and c.var == var)
        )

    def walk(seq: tuple[Step, ...], top: bool) -> tuple[tuple[Step, ...], dict[str, str]]:
        out, ren = list[Step](), dict[str, str]()
        for s in seq:
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis:
                idx = next(
                    (k for k, x in enumerate(s.body) if isinstance(x, Run) and x.bind == rule.bind),
                    None,
                )
                if idx is not None:
                    target = s.body[idx]
                    assert isinstance(target, Run)
                    if rule.store is not None:
                        s_idx = next(
                            (
                                k
                                for k, x in enumerate(s.body)
                                if isinstance(x, Run) and x.bind == rule.store
                            ),
                            None,
                        )
                        if s_idx is None:
                            err.append(
                                Violation("Hoist", f"store {rule.store!r} not in {rule.axis!r}")
                            )
                            out.append(s)
                            continue
                        cout = s.body[s_idx]
                        assert isinstance(cout, Run)
                        rest = tuple(x for k, x in enumerate(s.body) if k not in (idx, s_idx))
                        if top:
                            init_nm = f"{target.bind}_init"
                            pre = target.model_copy(update={
                                "bind": init_nm, "output": init_nm, "position": (At(step=0),),
                            })  # fmt: skip
                            ne = s.model_copy(update={
                                "body": rest, "init": init_nm, "carry": target.bind,
                                "result": cout.operands[0].name,
                            })  # fmt: skip
                            post_op = Operand(name=s.bind or "layer_out")
                            post = cout.model_copy(update={
                                "position": (At(step=-1),),
                                "operands": (post_op, *cout.operands[1:]),
                            })  # fmt: skip
                            out.extend((pre, ne, post))
                        else:
                            pre = target.model_copy(
                                update={"position": drop_loop_var(target, s.var)}
                            )
                            ne = s.model_copy(update={
                                "body": rest, "init": target.bind, "carry": target.bind,
                                "result": cout.operands[0].name,
                            })  # fmt: skip
                            post_op = Operand(name=s.bind or cout.operands[0].name)
                            post = cout.model_copy(update={
                                "position": drop_loop_var(cout, s.var),
                                "operands": (post_op, *cout.operands[1:]),
                            })  # fmt: skip
                            out.extend((pre, ne, post))
                            if s.bind:
                                ren[s.bind] = cout.bind
                        done[0] = True
                        continue
                    body_defs = {
                        nm for k, x in enumerate(s.body)
                        if k != idx and isinstance(x, Run) for nm in (x.bind, *x.all_outputs())
                    }  # fmt: skip
                    if rule.axis in {ax for ax, _ in target.axes} or any(
                        o.name in body_defs for o in target.operands
                    ):
                        msg = f"{rule.bind!r} depends on loop {rule.axis!r}"
                        err.append(Violation("Hoist", msg))
                        out.append(s)
                        continue
                    rest = (*s.body[:idx], *s.body[idx + 1 :])
                    pre = target.model_copy(update={"position": drop_loop_var(target, s.var)})
                    done[0] = True
                    out.extend((pre, s.model_copy(update={"body": rest})))
                    continue
            if isinstance(s, Each):
                nb, cren = walk(s.body, False)
                out.append(s.model_copy(update={
                    "body": nb, "result": sub_packed(s.result, cren) if cren else s.result,
                }))  # fmt: skip
            elif isinstance(s, Branch):
                tb, _ = walk(s.then_body, top)
                eb, _ = walk(s.else_body, top)
                out.append(s.model_copy(update={"then_body": tb, "else_body": eb}))
            else:
                out.append(s)
        return tuple(out), ren

    body, _ = walk(ir.body, True)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Hoist", f"bind {rule.bind!r} not in Each {rule.axis!r}"))
    return Ok(ir.model_copy(update={"body": body}))
