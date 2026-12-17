"""Movement-axis transfer insertion and elision (`InsertTransfer`, `RemoveTransfer`)."""

from __future__ import annotations

from ...machine import Machine
from ...result import Err, Ok, Result
from . import layout as ly
from .lower import sub_packed, unpack_names
from .rules import InsertTransfer, RemoveTransfer, Violation, check_capacity
from .terms import Operand, OpKind
from .transfer_layout import find_scale, role_from_method, same_layout, scale_for_dst
from .tree import Each, Run, ScheduleIr, Step

__all__ = [
    "find_scale", "insert_transfer", "remove_transfer",
    "role_from_method", "same_layout", "scale_for_dst",
]  # fmt: skip

BlockPath = tuple[tuple[int, int], ...]
ELIDABLE_KINDS = frozenset({OpKind.TRANSFER, OpKind.TILE_LOAD, OpKind.TILE_STORE})


def insert_transfer(
    ir: ScheduleIr, rule: InsertTransfer, target: Machine | None
) -> Result[ScheduleIr, Violation]:
    """Inserts a `Transfer` on SSA edge `producer -> consumer` and rewires `consumer`."""
    if not rule.tensor:
        return Err(Violation("InsertTransfer", "empty transfer tensor name"))
    targets = rule.consumers or (rule.consumer,)
    if rule.producer in targets:
        return Err(Violation("InsertTransfer", "producer and consumer must differ"))
    tensors = {t.name: t for t in ir.tensors}
    need = {rule.producer, *targets}
    defined, found = set(tensors), dict[str, tuple[BlockPath, int, Run]]()

    def scan(steps: tuple[Step, ...], path: BlockPath) -> None:
        for i, step in enumerate(steps):
            if isinstance(step, Run):
                defined.update((step.bind, *step.all_outputs()))
                if step.bind in need and step.bind not in found:
                    found[step.bind] = (path, i, step)
            elif isinstance(step, Each):
                defined.update(unpack_names(step.bind))
                scan(step.body, (*path, (i, 0)))
            else:
                scan(step.then_body, (*path, (i, 0)))
                scan(step.else_body, (*path, (i, 1)))

    scan(ir.body, ())
    if rule.tensor in defined:
        return Err(Violation("InsertTransfer", f"tensor {rule.tensor!r} already defined"))
    if (p_loc := found.get(rule.producer)) is None:
        return Err(Violation("InsertTransfer", f"unknown producer {rule.producer!r}"))
    p_path, p_idx, prod = p_loc
    prod_names = {prod.bind, *prod.all_outputs()}
    target_locs: dict[tuple[BlockPath, int], str] = {}
    same_block = True
    for c_name in targets:
        if (c_loc := found.get(c_name)) is None:
            return Err(Violation("InsertTransfer", f"unknown consumer {c_name!r}"))
        c_path, c_idx, cons = c_loc
        src_n = next((o.name for o in cons.operands if o.name in prod_names), None)
        if src_n is None:
            return Err(Violation("InsertTransfer", f"{c_name!r} does not read {rule.producer!r}"))
        in_same = p_path == c_path and p_idx < c_idx
        in_outer = (
            len(p_path) < len(c_path)
            and c_path[: len(p_path)] == p_path
            and p_idx < c_path[len(p_path)][0]
        )
        if not (in_same or in_outer):
            return Err(
                Violation("InsertTransfer", f"{rule.producer!r} does not dominate {c_name!r}")
            )
        same_block = same_block and in_same
        target_locs[(c_path, c_idx)] = src_n

    src_name = next(iter(target_locs.values()))
    dst_t = rule.dst.model_copy(update={"name": rule.tensor})
    if (bad := check_capacity(dst_t, "InsertTransfer", target)) is not None:
        return Err(bad)
    extra: list[ly.Tensor] = [dst_t]
    if (src_sc := find_scale(tensors, src_name, prod.output, prod.bind)) is not None:
        dst_sc = scale_for_dst(src_sc, dst_t, f"{rule.tensor}_scales")
        if (bad_sc := check_capacity(dst_sc, "InsertTransfer", target)) is not None:
            return Err(bad_sc)
        extra.append(dst_sc)
    src_t = tensors.get(src_name) or tensors.get(prod.output) or tensors.get(prod.bind)
    dm_to_dm = not isinstance(src_t, ly.HbmTensor) and not isinstance(dst_t, ly.HbmTensor)
    xfer = Run(
        bind=rule.tensor, op="Transfer", named=rule.tensor,
        position=() if dm_to_dm else prod.position,
        operands=(Operand(name=src_name),), output=rule.tensor,
        role=role_from_method(rule.method, src_t, dst_t), call=prod.call, axes=prod.axes,
        exec_method=rule.method, synthesized_dst=True, dst_tensor=rule.tensor,
    )  # fmt: skip
    first_c = min(target_locs)

    def rw_steps(steps: tuple[Step, ...], path: BlockPath) -> tuple[Step, ...]:
        out: list[Step] = []
        for i, step in enumerate(steps):
            if isinstance(step, Run):
                if same_block and path == p_path and i == p_idx:
                    out.extend((step, xfer))
                elif (c_src := target_locs.get((path, i))) is not None:
                    ops = tuple(
                        o.model_copy(update={"name": rule.tensor}) if o.name == c_src else o
                        for o in step.operands
                    )
                    mvs = tuple(rule.tensor if m == c_src else m for m in step.move_operands)
                    rewired = step.model_copy(update={"operands": ops, "move_operands": mvs})
                    out.extend(
                        (xfer, rewired) if (not same_block and (path, i) == first_c) else (rewired,)
                    )
                else:
                    out.append(step)
            elif isinstance(step, Each):
                out.append(step.model_copy(update={"body": rw_steps(step.body, (*path, (i, 0)))}))
            else:
                tb = rw_steps(step.then_body, (*path, (i, 0)))
                eb = rw_steps(step.else_body, (*path, (i, 1)))
                out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
        return tuple(out)

    upd = {"tensors": (*ir.tensors, *extra), "body": rw_steps(ir.body, ())}
    return Ok(ir.model_copy(update=upd))


def remove_transfer(ir: ScheduleIr, rule: RemoveTransfer) -> Result[ScheduleIr, Violation]:
    """Elides a redundant matching-layout `Transfer` `Run` and rewires downstream uses to `src`."""
    tensors = {t.name: t for t in ir.tensors}

    def find_run(steps: tuple[Step, ...]) -> Run | None:
        for step in steps:
            if isinstance(step, Run) and step.bind == rule.bind:
                return step
            if isinstance(step, Each) and (hit := find_run(step.body)) is not None:
                return hit
            if (
                not isinstance(step, Run | Each)
                and (hit := find_run(step.then_body) or find_run(step.else_body)) is not None
            ):
                return hit
        return None

    if (run := find_run(ir.body)) is None:
        return Err(Violation("RemoveTransfer", f"unknown bind {rule.bind!r}"))
    if run.op_kind not in ELIDABLE_KINDS or len(run.operands) != 1:
        msg = "is not a Transfer" if run.op_kind not in ELIDABLE_KINDS else "needs 1 operand"
        return Err(Violation("RemoveTransfer", f"{rule.bind!r} {msg}"))
    src_name, out_key = run.operands[0].name, run.dst_tensor or run.output
    src_t = tensors.get(src_name)
    out_t = tensors.get(out_key) or tensors.get(run.output) or tensors.get(run.bind)
    if src_t is None or out_t is None:
        return Err(Violation("RemoveTransfer", f"missing layout for {src_name!r} or {out_key!r}"))
    if not same_layout(src_t, out_t):
        return Err(Violation("RemoveTransfer", f"mismatched layout {src_name!r} -> {out_t.name!r}"))
    src_sc = find_scale(tensors, src_name)
    out_sc = find_scale(tensors, out_key, run.output, run.bind)
    if (src_sc is None) != (out_sc is None) or (
        src_sc is not None and out_sc is not None and not same_layout(src_sc, out_sc)
    ):
        return Err(Violation("RemoveTransfer", f"mismatched scale {src_name!r} -> {out_t.name!r}"))
    targets = frozenset((run.bind, *run.all_outputs()))

    def rewire(steps: tuple[Step, ...], active: frozenset[str]) -> tuple[Step, ...]:
        sub_map, out = {k: src_name for k in active}, list[Step]()
        for step in steps:
            if isinstance(step, Run):
                if step is run:
                    continue
                ops = tuple(
                    o.model_copy(update={"name": src_name}) if o.name in active else o
                    for o in step.operands
                )
                mvs = tuple(src_name if m in active else m for m in step.move_operands)
                out.append(step.model_copy(update={"operands": ops, "move_operands": mvs}))
            elif isinstance(step, Each):
                ni = sub_packed(step.init, sub_map)
                inner_act = active - frozenset(unpack_names(step.carry))
                nb = rewire(step.body, inner_act)
                nr = sub_packed(step.result, {k: src_name for k in inner_act})
                out.append(step.model_copy(update={"init": ni, "body": nb, "result": nr}))
            else:
                tb, eb = rewire(step.then_body, active), rewire(step.else_body, active)
                out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
        return tuple(out)

    new_body = rewire(ir.body, targets)

    def collect_refs(steps: tuple[Step, ...]) -> set[str]:
        refs: set[str] = set()
        for step in steps:
            if isinstance(step, Run):
                refs.update((step.bind, *step.all_outputs(), *(o.name for o in step.operands)))
                if step.dst_tensor:
                    refs.add(step.dst_tensor)
            elif isinstance(step, Each):
                for tok in (step.carry, step.init, step.bind, step.result):
                    refs.update(unpack_names(tok))
                refs.update(collect_refs(step.body))
            else:
                refs.update(collect_refs((*step.then_body, *step.else_body)))
        return refs

    used = collect_refs(new_body)
    extra_d = {n for n in (run.dst_tensor, out_sc.name if out_sc else None) if n}
    drop = (targets | extra_d) - {src_name}
    kept = tuple(t for t in ir.tensors if t.name not in drop or t.name in used)
    return Ok(ir.model_copy(update={"tensors": kept, "body": new_body}))
