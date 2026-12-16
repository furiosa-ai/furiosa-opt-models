"""Movement and temporal rewrite lowering (`Route`, `ModuloShift`, `PingPong`)."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...machine import Machine
from ...result import Err, Ok, Result
from . import layout as ly
from .hoist import hoist, reorder
from .lower import (
    elide_steps,
    expand_multicast,
    peel_shift,
    sub_packed,
    unroll_pingpong,
    zip_tuple_map,
)
from .method import HbmMulticastMethod, method_tu, to_contract_method
from .rules import ModuloShift, PingPong, Route, Violation
from .terms import OpKind
from .tree import Branch, Each, Run, ScheduleIr, Step, Tu

__all__ = ["hoist", "modulo_shift", "ping_pong", "reorder", "route"]


def route(ir: ScheduleIr, rule: Route) -> Result[ScheduleIr, Violation]:
    """Assigns a legal `ExecMethod` onto `Run(bind)`, expanding `HbmMulticast` when selected."""
    err, done, extra = list[Violation](), [False], list[ly.Tensor]()
    layouts = {t.name: t for t in ir.tensors}

    def walk(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        res: list[Step] = []
        for s in steps:
            if not done[0] and isinstance(s, Run) and s.bind == rule.bind:
                if isinstance(rule.method, HbmMulticastMethod):
                    expanded = expand_multicast(s, layouts, method_tu(s.method) or Tu.MAIN)
                    if expanded is None:
                        err.append(Violation("Route", f"illegal HbmMulticast on {rule.bind!r}"))
                        res.append(s)
                        continue
                    done[0] = True
                    res.extend(expanded[0])
                    extra.extend(expanded[1])
                    continue
                if s.op_kind is OpKind.CONTRACT:
                    try:
                        to_contract_method(rule.method)
                    except ValueError as exc:
                        err.append(Violation("Route", str(exc)))
                        res.append(s)
                        continue
                done[0] = True
                res.append(s.model_copy(
                    update={"tu": None, "dma": None, "switch": None, "exec_method": rule.method}
                ))  # fmt: skip
            elif isinstance(s, Each):
                res.append(s.model_copy(update={"body": walk(s.body)}))
            elif isinstance(s, Branch):
                res.append(s.model_copy(
                    update={"then_body": walk(s.then_body), "else_body": walk(s.else_body)}
                ))  # fmt: skip
            else:
                res.append(s)
        return tuple(res)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Route", f"unknown bind {rule.bind!r}"))
    if not extra:
        return Ok(ir.model_copy(update={"body": body}))
    seen = {t.name for t in ir.tensors}
    tensors = (*ir.tensors, *(t for t in extra if t.name not in seen and not seen.add(t.name)))
    return Ok(ir.model_copy(update={"tensors": tensors, "body": body}))


def modulo_shift(ir: ScheduleIr, rule: ModuloShift) -> Result[ScheduleIr, Violation]:
    """Peels `1+n+1` prologues, carry tuples, and epilogues for shifted steps inside one `Each`."""
    specs = rule.shifts or ((rule.bind, rule.offset),)
    if any(off < 0 for _, off in specs):
        return Err(Violation("ModuloShift", f"negative shift in {specs!r}"))
    target_binds = frozenset(b for b, off in specs if off > 0)
    if not target_binds:
        return Ok(ir)
    err, done = list[Violation](), [False]

    def walk(seq: tuple[Step, ...]) -> tuple[tuple[Step, ...], dict[str, str]]:
        out, ren = list[Step](), dict[str, str]()
        for s in seq:
            if ren:
                s = elide_steps((s,), "", 0, ren)[0]
            if not done[0] and isinstance(s, Each) and (not rule.axis or s.axis == rule.axis):
                body_binds = {x.bind for x in s.body if isinstance(x, Run | Each) and x.bind}
                if target_binds <= body_binds:
                    try:
                        upd, pros, epis, final_b = peel_shift(
                            s, specs, require_exit=rule.require_exit
                        )
                    except ValueError as exc:
                        err.append(Violation("ModuloShift", str(exc)))
                        out.append(s)
                        continue
                    done[0] = True
                    out.extend((*pros, upd, *epis))
                    if s.bind and final_b and s.bind != final_b:
                        ren.update(zip_tuple_map(s.bind, final_b))
                    continue
            if isinstance(s, Each):
                nb, cren = walk(s.body)
                out.append(s.model_copy(update={
                    "body": nb, "result": sub_packed(s.result, cren) if cren else s.result,
                }))  # fmt: skip
            elif isinstance(s, Branch):
                tb, _ = walk(s.then_body)
                eb, _ = walk(s.else_body)
                out.append(s.model_copy(update={"then_body": tb, "else_body": eb}))
            else:
                out.append(s)
        return tuple(out), ren

    body, _ = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(
            Violation("ModuloShift", f"no Each containing shifted binds {sorted(target_binds)}")
        )
    return Ok(ir.model_copy(update={"body": body}))


def ping_pong(
    ir: ScheduleIr,
    rule: PingPong,
    target: Machine | None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, Violation]:
    """Validates `slots`-buffered capacity and optionally unrolls `Each` into 2-slot ping-pong."""
    if rule.slots < 2:
        return Err(Violation("PingPong", f"slots {rule.slots} < 2"))
    binds = rule.binds or (rule.bind,)
    tmap = {t.name: t for t in ir.tensors}
    for b in binds:
        t = tmap.get(b)
        if t is None or not isinstance(t, ly.DmTensor | ly.TrfTensor | ly.VrfTensor):
            return Err(Violation("PingPong", f"{b!r} is not an on-chip tensor"))
        if target is not None:
            sram = target.chip.cluster.pe.sram
            if isinstance(t, ly.TrfTensor) and t.slice_size(bounds) * rule.slots > sram.trf:
                return Err(Violation("PingPong", f"{t.name} {rule.slots}x TRF exceeds {sram.trf}"))
            if isinstance(t, ly.VrfTensor) and t.slice_size(bounds) * rule.slots > sram.vrf_usable:
                return Err(Violation("PingPong", f"{t.name} {rule.slots}x VRF exceeds cap"))
            if isinstance(t, ly.DmTensor) and (
                t.slice_size(bounds) * rule.slots > sram.dm
                or t.per_chip_size(bounds) * rule.slots > target.chip.dm
            ):
                return Err(Violation("PingPong", f"{t.name} {rule.slots}x DM exceeds cap"))
    if not rule.axis:
        return Ok(ir)
    done, bset = [False], frozenset(binds)

    def walk(seq: tuple[Step, ...]) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in seq:
            if (
                not done[0]
                and isinstance(s, Each)
                and s.axis == rule.axis
                and s.tile is None
                and bset <= {x.bind for x in s.body if isinstance(x, Run)}
            ):
                upd, pros = unroll_pingpong(s, binds)
                done[0] = True
                out.extend((*pros, upd))
                continue
            if isinstance(s, Each):
                out.append(s.model_copy(update={"body": walk(s.body)}))
            elif isinstance(s, Branch):
                out.append(s.model_copy(
                    update={"then_body": walk(s.then_body), "else_body": walk(s.else_body)}
                ))  # fmt: skip
            else:
                out.append(s)
        return tuple(out)

    body = walk(ir.body)
    if not done[0]:
        return Err(Violation("PingPong", f"no untiled Each {rule.axis!r} containing {binds!r}"))
    return Ok(ir.model_copy(update={"body": body}))
