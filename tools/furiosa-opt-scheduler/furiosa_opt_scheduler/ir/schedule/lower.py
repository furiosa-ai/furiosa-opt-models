"""Pure AST lowering primitives for `Rewrite` replay: elision, multicast, and tensor merges."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ..mapping import Broadcast, Mapping, Pair
from .format import strip_pipeline_suffix
from .layout import DmTensor, HbmTensor, Tensor, TrfTensor, VrfTensor, rewrite_tile
from .method import DirectMethod, TdmaMethod
from .names import (
    SKIP_TOKS,
    ZERO_INIT_TOKS,
    collect_locals,
    collect_uses,
    has_zero_init,
    is_indexed_call,
    pack_tuple,
    raw_slots,
    sub_packed,
    unpack_names,
    zip_tuple_map,
)
from .order import StepDag, StepMeta, build_step_dag, check_order, order_steps, step_key
from .peel import epilogue_unbound, shift_nested_each, unroll_pingpong
from .shift import peel_shift
from .terms import At, Index, Operand, OpRole, Position
from .tree import Each, Run, ScheduleIr, Step, Tu

__all__ = [
    "SKIP_TOKS", "StepDag", "StepMeta", "ZERO_INIT_TOKS", "build_step_dag", "check_order",
    "collect_locals", "collect_uses", "dm_to_hbm", "elide_steps", "epilogue_unbound",
    "expand_multicast", "has_zero_init", "hbm_to_dm", "is_indexed_call", "merge_regime_tensors",
    "order_steps", "pack_tuple", "peel_shift", "raw_slots", "shift_nested_each", "step_key",
    "sub_packed", "trf_to_dm", "unpack_names", "unroll_pingpong", "zip_tuple_map",
]  # fmt: skip


def dm_to_hbm(tensor: DmTensor, name: str | None = None) -> HbmTensor:
    """Converts a `DmTensor` layout into a flat `HbmTensor` preserving non-trivial spatial axes."""
    factors = [
        m
        for m in (tensor.cluster, tensor.slice, tensor.element)
        if not (isinstance(m, Broadcast) and m.size == 1)
    ]
    el: Mapping = tensor.element
    if factors:
        el = factors[-1]
        for f in reversed(factors[:-1]):
            el = Pair(left=f, right=el)
    return HbmTensor(name=name or tensor.name, scalar=tensor.scalar, chip=tensor.chip, element=el)


def hbm_to_dm(tensor: HbmTensor) -> DmTensor:
    """Converts a flat `HbmTensor` into a single-slice `DmTensor` with matching element layout."""
    one = Broadcast(size=1)
    return DmTensor(
        name=tensor.name, scalar=tensor.scalar, chip=tensor.chip,
        cluster=one, slice=one, element=tensor.element,
    )  # fmt: skip


def trf_to_dm(tensor: TrfTensor | VrfTensor, name: str) -> DmTensor:
    """Projects a register-file tensor onto a matching `DmTensor` staging layout."""
    el: Mapping = (
        Pair(left=tensor.lane, right=tensor.element)
        if isinstance(tensor, TrfTensor)
        and not (isinstance(tensor.lane, Broadcast) and tensor.lane.size == 1)
        else tensor.element
    )
    return DmTensor(
        name=name, scalar=tensor.scalar, chip=tensor.chip,
        cluster=tensor.cluster, slice=tensor.slice, element=el,
    )  # fmt: skip


def elide_steps(
    steps: tuple[Step, ...],
    loop_var: str,
    tile: int,
    subs: PyMapping[str, str],
    base_tile: int | tuple[int, str] | None = None,
) -> tuple[Step, ...]:
    """Drops `loop_var` coords, substitutes `{tile}` args, and applies elementwise carry renames."""
    bt, t_ax = base_tile if isinstance(base_tile, tuple) else (base_tile, None)

    def walk(body: tuple[Step, ...], mapping: PyMapping[str, str]) -> tuple[Step, ...]:
        rewritten: list[Step] = []
        for step in body:
            if isinstance(step, Run):
                if loop_var:
                    indexed = is_indexed_call(step.call)
                    kept = tuple(
                        At(step=c.shift) if (indexed and isinstance(c, Index) and c.var == loop_var)
                        else c for c in step.position
                        if indexed or not (isinstance(c, Index) and c.var == loop_var)
                    )  # fmt: skip
                    pos: tuple[Position, ...] = kept if kept else (At(step=0),)
                else:
                    pos = step.position
                op_str = rewrite_tile(step.op, tile, bt, t_ax) if tile > 0 else step.op
                targs = (
                    tuple(rewrite_tile(a, tile, bt, t_ax) for a in step.type_args)
                    if tile > 0 and step.type_args else step.type_args
                )  # fmt: skip
                ops = tuple(
                    Operand(name=mapping.get(o.name, o.name), access=o.access)
                    for o in step.operands
                )
                moves = tuple(mapping.get(m, m) for m in step.move_operands)
                rewritten.append(step.model_copy(update={
                    "op": op_str, "position": pos, "type_args": targs,
                    "operands": ops, "move_operands": moves,
                }))  # fmt: skip
            elif isinstance(step, Each):
                carry_set = frozenset(unpack_names(step.carry))
                inner_map = {k: v for k, v in mapping.items() if k not in carry_set}
                rewritten.append(step.model_copy(update={
                    "init": sub_packed(step.init, mapping),
                    "result": sub_packed(step.result, inner_map),
                    "body": walk(step.body, inner_map),
                }))  # fmt: skip
            else:
                rewritten.append(step.model_copy(update={
                    "then_body": walk(step.then_body, mapping),
                    "else_body": walk(step.else_body, mapping),
                }))  # fmt: skip
        return tuple(rewritten)

    return walk(steps, subs)


def expand_multicast(
    run: Run, layouts: PyMapping[str, Tensor], unit: Tu = Tu.MAIN
) -> tuple[tuple[Run, ...], tuple[Tensor, ...]] | None:
    """Expands a `Dm -> Dm|Trf|Vrf` transfer into 2-step or 3-step `HbmMulticast` `Run`s."""
    if len(run.operands) != 1:
        return None
    src_nm, base_out = run.operands[0].name, strip_pipeline_suffix(run.output)
    src_t = layouts.get(src_nm) or layouts.get(strip_pipeline_suffix(src_nm))
    dst_t = layouts.get(base_out)
    if not isinstance(src_t, DmTensor) or not isinstance(dst_t, DmTensor | TrfTensor | VrfTensor):
        return None
    hbm_name, hbm_bind = f"{base_out}_hbm", f"{run.bind}_hbm"
    extra: list[Tensor] = [dm_to_hbm(src_t, hbm_name)]
    if isinstance(src_sc := layouts.get(f"{src_t.name}_scales"), DmTensor):
        extra.append(dm_to_hbm(src_sc, f"{hbm_name}_scales"))
    step_hbm = Run(
        bind=hbm_bind, op="Transfer", named=f"{run.named}_hbm", position=run.position,
        operands=run.operands, output=hbm_bind, role=OpRole.STORE, call=run.call,
        axes=run.axes, exec_method=TdmaMethod(), synthesized_dst=True, dst_tensor=hbm_name,
    )  # fmt: skip
    if isinstance(dst_t, DmTensor):
        step_final = run.model_copy(update={
            "op": "Transfer", "operands": (Operand(name=hbm_bind),), "type_args": (),
            "tu": None, "dma": None, "switch": None, "exec_method": TdmaMethod(),
            "synthesized_dst": True, "dst_tensor": base_out,
        })  # fmt: skip
        return (step_hbm, step_final), tuple(extra)
    dm_name, dm_bind = f"{base_out}_dm", f"{run.bind}_dm"
    extra.append(trf_to_dm(dst_t, dm_name))
    if isinstance(dst_sc := layouts.get(f"{dst_t.name}_scales"), VrfTensor):
        extra.append(trf_to_dm(dst_sc, f"{dm_name}_scales"))
    step_dm = Run(
        bind=dm_bind, op="Transfer", named=f"{run.named}_dm", position=run.position,
        operands=(Operand(name=hbm_bind),), output=dm_bind, role=OpRole.LOAD, call=run.call,
        axes=run.axes, exec_method=TdmaMethod(), synthesized_dst=True, dst_tensor=dm_name,
    )  # fmt: skip
    step_final = run.model_copy(update={
        "op": "Transfer", "operands": (Operand(name=dm_bind),), "type_args": (),
        "tu": None, "dma": None, "switch": None, "exec_method": DirectMethod(tu=unit),
        "synthesized_dst": True, "dst_tensor": base_out,
    })  # fmt: skip
    return (step_hbm, step_dm, step_final), tuple(extra)


def merge_regime_tensors(
    base: ScheduleIr, schedules: tuple[ScheduleIr, ...]
) -> tuple[tuple[Tensor, ...], tuple[ScheduleIr, ...]]:
    """Merges per-regime updated/extra tensors, disambiguating conflicting layouts per regime."""
    orig, variants = {t.name: t for t in base.tensors}, dict[str, list[Tensor]]()
    for sched in schedules:
        for t in sched.tensors:
            if orig.get(t.name) != t and t not in (bkt := variants.setdefault(t.name, [])):
                bkt.append(t)
    single = {nm: vs[0] for nm, vs in variants.items() if len(vs) == 1}
    multi = {nm for nm, vs in variants.items() if len(vs) > 1}
    merged: list[Tensor] = [single.get(t.name, t) for t in base.tensors]
    seen = {t.name for t in merged}
    for nm, t in single.items():
        if nm not in seen:
            seen.add(nm)
            merged.append(t)

    def patch_steps(steps: tuple[Step, ...], rmap: PyMapping[str, str]) -> tuple[Step, ...]:
        def patch_run(r: Run) -> Run:
            key = r.dst_tensor or strip_pipeline_suffix(r.output)
            if r.synthesized_dst and key in rmap:
                return r.model_copy(update={"dst_tensor": rmap[key]})
            return r

        return tuple(
            patch_run(s) if isinstance(s, Run)
            else s.model_copy(update={"body": patch_steps(s.body, rmap)}) if isinstance(s, Each)
            else s.model_copy(update={
                "then_body": patch_steps(s.then_body, rmap),
                "else_body": patch_steps(s.else_body, rmap),
            }) for s in steps
        )  # fmt: skip

    rewritten: list[ScheduleIr] = []
    for idx, sched in enumerate(schedules):
        ren: dict[str, str] = {}
        for t in sched.tensors:
            if t.name in multi and orig.get(t.name) != t:
                ren[t.name] = alias = f"{t.name}_r{idx}"
                if alias not in seen:
                    seen.add(alias)
                    merged.append(t.model_copy(update={"name": alias}))
        rewritten.append(
            sched.model_copy(update={"body": patch_steps(sched.body, ren)}) if ren else sched
        )
    return tuple(merged), tuple(rewritten)
