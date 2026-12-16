"""Movement and temporal rewrite lowering (`Route`, `Reorder`, `Hoist`, `Shift`, `PingPong`)."""

from __future__ import annotations

from ...machine import Machine
from ...result import Err, Ok, Result
from . import layout as ly
from .method import to_contract_method
from .rules import Hoist, ModuloShift, PingPong, Reorder, Route, Violation
from .space_rules import map_blocks
from .terms import Index, OpKind
from .tree import Branch, Each, Run, ScheduleIr, Step

__all__ = ["hoist", "modulo_shift", "ping_pong", "reorder", "route"]


def route(ir: ScheduleIr, rule: Route) -> Result[ScheduleIr, Violation]:
    """Assigns a legal `ExecMethod` onto `Run(bind=rule.bind)`."""
    err, done = list[Violation](), [False]

    def walk(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        res: list[Step] = []
        for s in steps:
            if not done[0] and isinstance(s, Run) and s.bind == rule.bind:
                if s.op_kind is OpKind.CONTRACT:
                    try:
                        to_contract_method(rule.method)
                    except ValueError as exc:
                        err.append(Violation("Route", str(exc)))
                        res.append(s)
                        continue
                done[0] = True
                res.append(
                    s.model_copy(
                        update={"tu": None, "dma": None, "switch": None, "exec_method": rule.method}
                    )
                )
            elif isinstance(s, Each):
                res.append(s.model_copy(update={"body": walk(s.body)}))
            elif isinstance(s, Branch):
                res.append(
                    s.model_copy(
                        update={"then_body": walk(s.then_body), "else_body": walk(s.else_body)}
                    )
                )
            else:
                res.append(s)
        return tuple(res)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Route", f"unknown bind {rule.bind!r}"))
    return Ok(ir.model_copy(update={"body": body}))


def reorder(ir: ScheduleIr, rule: Reorder) -> Result[ScheduleIr, Violation]:
    """Permutes sibling `Run`s in `scope`, rejecting any SSA dependency inversion."""
    err, done = list[Violation](), [False]

    def permute(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
        by_b = {s.bind: s for s in seq if isinstance(s, Run)}
        if set(rule.order) != set(by_b) or len(rule.order) != len(by_b):
            err.append(Violation("Reorder", f"order {rule.order!r} is not a permutation"))
            return seq
        ordered = tuple(by_b[b] for b in rule.order)
        rank = {k: i for i, r in enumerate(ordered) for k in (r.bind, *r.all_outputs())}
        for i, r in enumerate(ordered):
            for opnd in r.operands:
                if (p := rank.get(opnd.name)) is not None and p >= i:
                    err.append(Violation("Reorder", f"{r.bind!r} reads {opnd.name!r} before def"))
                    return seq
        it = iter(ordered)
        done[0] = True
        return tuple(next(it) if isinstance(s, Run) else s for s in seq)

    if not rule.scope:
        body = permute(ir.body) or ir.body
    else:

        def on_seq(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
            for i, s in enumerate(seq):
                if not done[0] and isinstance(s, Each) and s.axis == rule.scope:
                    nb = permute(s.body)
                    return (*seq[:i], s.model_copy(update={"body": nb or s.body}), *seq[i + 1 :])
            return None

        body = map_blocks(ir.body, on_seq)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Reorder", f"scope {rule.scope!r} not found"))
    return Ok(ir.model_copy(update={"body": body}))


def hoist(ir: ScheduleIr, rule: Hoist) -> Result[ScheduleIr, Violation]:
    """Hoists a loop-invariant `Run(bind)` immediately before `Each(axis)`."""
    err, done = list[Violation](), [False]

    def on_seq(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
        for i, s in enumerate(seq):
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis:
                idx = next(
                    (k for k, x in enumerate(s.body) if isinstance(x, Run) and x.bind == rule.bind),
                    None,
                )
                if idx is None:
                    continue
                target = s.body[idx]
                assert isinstance(target, Run)
                body_defs = {
                    nm for x in s.body if isinstance(x, Run) for nm in (x.bind, *x.all_outputs())
                }
                if (
                    rule.axis in {ax for ax, _ in target.axes}
                    or any(isinstance(p, Index) and p.var == s.var for p in target.position)
                    or any(o.name in body_defs for o in target.operands)
                ):
                    err.append(Violation("Hoist", f"{rule.bind!r} depends on loop {rule.axis!r}"))
                    return seq
                rest = (*s.body[:idx], *s.body[idx + 1 :])
                done[0] = True
                return (*seq[:i], target, s.model_copy(update={"body": rest}), *seq[i + 1 :])
        return None

    body = map_blocks(ir.body, on_seq)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Hoist", f"bind {rule.bind!r} not in Each {rule.axis!r}"))
    return Ok(ir.model_copy(update={"body": body}))


def modulo_shift(ir: ScheduleIr, rule: ModuloShift) -> Result[ScheduleIr, Violation]:
    """Sets non-negative modulo pipeline shift `offset` on `Run(bind)` inside its enclosing loop."""
    if rule.offset < 0:
        return Err(Violation("ModuloShift", f"negative shift {rule.offset}"))
    done = [False]

    def walk(steps: tuple[Step, ...], loop_var: str | None) -> tuple[Step, ...]:
        res: list[Step] = []
        for s in steps:
            if (
                not done[0]
                and isinstance(s, Run)
                and s.bind == rule.bind
                and loop_var is not None
                and any(isinstance(p, Index) and p.var == loop_var for p in s.position)
            ):
                pos = tuple(
                    p.model_copy(update={"shift": rule.offset})
                    if isinstance(p, Index) and p.var == loop_var
                    else p
                    for p in s.position
                )
                done[0] = True
                res.append(s.model_copy(update={"position": pos}))
                continue
            if isinstance(s, Each):
                res.append(s.model_copy(update={"body": walk(s.body, s.var)}))
            elif isinstance(s, Branch):
                res.append(
                    s.model_copy(
                        update={
                            "then_body": walk(s.then_body, loop_var),
                            "else_body": walk(s.else_body, loop_var),
                        }
                    )
                )
            else:
                res.append(s)
        return tuple(res)

    body = walk(ir.body, None)
    if not done[0]:
        return Err(Violation("ModuloShift", f"no loop-indexed Run {rule.bind!r}"))
    return Ok(ir.model_copy(update={"body": body}))


def ping_pong(
    ir: ScheduleIr, rule: PingPong, target: Machine | None
) -> Result[ScheduleIr, Violation]:
    """Validates `slots`-buffered on-chip capacity for `rule.bind` on `target`."""
    if rule.slots < 2:
        return Err(Violation("PingPong", f"slots {rule.slots} < 2"))
    t = next((x for x in ir.tensors if x.name == rule.bind), None)
    if t is None or not isinstance(t, ly.DmTensor | ly.TrfTensor | ly.VrfTensor):
        return Err(Violation("PingPong", f"{rule.bind!r} is not an on-chip tensor"))
    if target is not None:
        sram = target.chip.cluster.pe.sram
        if isinstance(t, ly.TrfTensor) and t.slice_size() * rule.slots > sram.trf:
            return Err(Violation("PingPong", f"{t.name} {rule.slots}x TRF exceeds {sram.trf}"))
        if isinstance(t, ly.VrfTensor) and t.slice_size() * rule.slots > sram.vrf_usable:
            return Err(Violation("PingPong", f"{t.name} {rule.slots}x VRF exceeds cap"))
        if isinstance(t, ly.DmTensor) and (
            t.slice_size() * rule.slots > sram.dm or t.per_chip_size() * rule.slots > target.chip.dm
        ):
            return Err(Violation("PingPong", f"{t.name} {rule.slots}x DM exceeds cap"))
    return Ok(ir)
