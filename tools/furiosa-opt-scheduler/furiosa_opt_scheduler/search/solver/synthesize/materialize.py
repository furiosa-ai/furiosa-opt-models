"""Materializes CP-SAT chosen `(TensorMapping, ExecMethod, HbmMulticast)` into `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ....ir.schedule import (
    ClusterSwapMethod,
    DirectMethod,
    Each,
    ExecMethod,
    Operand,
    OpRole,
    PdmaMethod,
    Run,
    ScheduleIr,
    Step,
    SwitchMethod,
    TdmaMethod,
)
from ....ir.schedule.format import strip_pipeline_suffix
from ....ir.schedule.layout import DmTensor, HbmTensor, Tensor, TrfTensor, VrfTensor
from ....ir.work import MemorySpace
from ...program.assignment import Choice
from ...space.transfer import TransferKind
from .order import PlanMap, lookup_plan
from .project import unpack_names
from .tensors import dm_to_hbm, hbm_to_dm, trf_to_dm

__all__ = [
    "choose_method",
    "choose_tensor",
    "materialize_schedule",
    "needs_hbm_multicast",
]


def choose_method(run: Run, choice: Choice, dual_unit: bool) -> ExecMethod:
    """Resolves the concrete `ExecMethod` selected by `choice` for `run`."""
    mapping = choice.mapping
    if mapping is not None and mapping.replaces_base and len(mapping.transfers) == 1:
        tp = mapping.transfers[0]
        match tp.kind:
            case TransferKind.SWITCH if tp.switch is not None:
                return SwitchMethod(tu=choice.unit, switch=tp.switch)
            case TransferKind.CLUSTER_SWAP:
                return ClusterSwapMethod()
            case TransferKind.DMA_COPY:
                return TdmaMethod()
            case TransferKind.DIRECT:
                return DirectMethod(tu=choice.unit)
            case TransferKind.HBM_MULTICAST:
                if isinstance(mapping.output, TrfTensor | VrfTensor):
                    return DirectMethod(tu=choice.unit)
                return TdmaMethod()
            case _:
                pass
    match run.method:
        case DirectMethod() if dual_unit or run.tu is not None or run.exec_method is not None:
            return DirectMethod(tu=choice.unit)
        case SwitchMethod(switch=sw) if (
            dual_unit or run.tu is not None or run.exec_method is not None
        ):
            return SwitchMethod(tu=choice.unit, switch=sw)
        case other:
            return other


def needs_hbm_multicast(run: Run, choice: Choice, layouts: PyMapping[str, Tensor]) -> bool:
    """Returns `True` iff `choice` replaces a DM transfer with a 2/3-step `HbmMulticast`."""
    mapping = choice.mapping
    if (
        mapping is None
        or isinstance(run.method, PdmaMethod)
        or not mapping.replaces_base
        or len(mapping.transfers) != 1
        or mapping.transfers[0].kind is not TransferKind.HBM_MULTICAST
        or len(run.operands) != 1
    ):
        return False
    src_nm, dst_nm = run.operands[0].name, run.output
    src_t = layouts.get(src_nm) or layouts.get(strip_pipeline_suffix(src_nm))
    dst_t = layouts.get(dst_nm) or layouts.get(strip_pipeline_suffix(dst_nm))
    return isinstance(src_t, DmTensor) and isinstance(dst_t, DmTensor | TrfTensor | VrfTensor)


def choose_tensor(choice: Choice, orig: Tensor | None, protected: frozenset[str]) -> Tensor | None:
    """Returns the rewritten destination `Tensor` if `choice` changed layout or residency."""
    if orig is None:
        return None
    if choice.mapping is not None:
        if choice.mapping.output != orig:
            return choice.mapping.output
        if choice.mapping.replaces_base:
            return None
    if orig.name in protected:
        return None
    if isinstance(orig, DmTensor) and choice.memory is MemorySpace.HBM:
        return dm_to_hbm(orig)
    if isinstance(orig, HbmTensor) and choice.memory is MemorySpace.DM:
        return hbm_to_dm(orig)
    return None


def materialize_schedule(
    schedule: ScheduleIr, orig_layouts: PyMapping[str, Tensor], plans: PlanMap
) -> ScheduleIr:
    """Writes chosen `(TensorMapping, ExecMethod)` and `HbmMulticast` expansions into `schedule`."""
    protected: set[str] = set()
    first_hbm = next((t.name for t in schedule.tensors if isinstance(t, HbmTensor)), None)
    if first_hbm is not None:
        protected.add(first_hbm)

    def collect_protected(steps: tuple[Step, ...], bound: set[str]) -> None:
        for s in steps:
            if isinstance(s, Run):
                for o in s.operands:
                    if o.name not in bound:
                        protected.add(strip_pipeline_suffix(o.name))
                bound.update(s.lhs_names())
            elif isinstance(s, Each):
                for field_s in (s.carry, s.init, s.result, s.bind):
                    for tok in unpack_names(field_s):
                        protected.add(strip_pipeline_suffix(tok))
                collect_protected(s.body, set(bound) | set(unpack_names(s.carry)))
                bound.update(unpack_names(s.bind))
            else:
                collect_protected(s.then_body, set(bound))
                collect_protected(s.else_body, set(bound))

    collect_protected(schedule.body, set())
    prot = frozenset(protected)
    updated: dict[str, Tensor] = {}
    extra: dict[str, Tensor] = {}

    def expand_mc(r: Run, choice: Choice, base_out: str) -> tuple[Run, ...]:
        src_nm = r.operands[0].name
        src_t = orig_layouts.get(src_nm) or orig_layouts[strip_pipeline_suffix(src_nm)]
        assert isinstance(src_t, DmTensor)
        dst_t = updated.get(base_out) or orig_layouts[base_out]
        hbm_name, hbm_bind = f"{base_out}_hbm", f"{r.bind}_hbm"
        extra.setdefault(hbm_name, dm_to_hbm(src_t, hbm_name))
        if isinstance(src_sc := orig_layouts.get(f"{src_t.name}_scales"), DmTensor):
            extra.setdefault(f"{hbm_name}_scales", dm_to_hbm(src_sc, f"{hbm_name}_scales"))
        step_hbm = Run(
            bind=hbm_bind, op="Transfer", named=f"{r.named}_hbm", position=r.position,
            operands=r.operands, output=hbm_bind, role=OpRole.STORE, call=r.call,
            axes=r.axes, exec_method=TdmaMethod(), synthesized_dst=True, dst_tensor=hbm_name,
        )  # fmt: skip
        if isinstance(dst_t, DmTensor):
            step_final = r.model_copy(
                update={
                    "op": "Transfer", "operands": (Operand(name=hbm_bind),), "type_args": (),
                    "tu": None, "dma": None, "switch": None, "exec_method": TdmaMethod(),
                    "synthesized_dst": True, "dst_tensor": base_out,
                }
            )  # fmt: skip
            return (step_hbm, step_final)
        assert isinstance(dst_t, TrfTensor | VrfTensor)
        dm_name, dm_bind = f"{base_out}_dm", f"{r.bind}_dm"
        extra.setdefault(dm_name, trf_to_dm(dst_t, dm_name))
        if isinstance(dst_sc := orig_layouts.get(f"{dst_t.name}_scales"), VrfTensor):
            extra.setdefault(f"{dm_name}_scales", trf_to_dm(dst_sc, f"{dm_name}_scales"))
        step_dm = Run(
            bind=dm_bind, op="Transfer", named=f"{r.named}_dm", position=r.position,
            operands=(Operand(name=hbm_bind),), output=dm_bind, role=OpRole.LOAD, call=r.call,
            axes=r.axes, exec_method=TdmaMethod(), synthesized_dst=True, dst_tensor=dm_name,
        )  # fmt: skip
        step_final = r.model_copy(
            update={
                "op": "Transfer", "operands": (Operand(name=dm_bind),), "type_args": (),
                "tu": None, "dma": None, "switch": None,
                "exec_method": DirectMethod(tu=choice.unit),
                "synthesized_dst": True, "dst_tensor": base_out,
            }
        )  # fmt: skip
        return (step_hbm, step_dm, step_final)

    def walk(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                plan = lookup_plan(plans, s)
                if plan is None:
                    out.append(s)
                    continue
                base_out = strip_pipeline_suffix(s.output)
                orig_t = orig_layouts.get(base_out)
                if (new_t := choose_tensor(plan.choice, orig_t, prot)) is not None:
                    updated[base_out] = new_t
                    if (
                        isinstance(orig_t, DmTensor)
                        and isinstance(new_t, HbmTensor)
                        and isinstance(sc_t := orig_layouts.get(f"{base_out}_scales"), DmTensor)
                    ):
                        updated[f"{base_out}_scales"] = dm_to_hbm(sc_t)
                    s = s.model_copy(update={"synthesized_dst": True})
                if needs_hbm_multicast(s, plan.choice, orig_layouts):
                    out.extend(expand_mc(s, plan.choice, base_out))
                else:
                    new_m = choose_method(s, plan.choice, plan.dual_unit)
                    if new_m != s.method:
                        s = s.model_copy(
                            update={"tu": None, "dma": None, "switch": None, "exec_method": new_m}
                        )
                    out.append(s)
            elif isinstance(s, Each):
                out.append(s.model_copy(update={"body": walk(s.body)}))
            else:
                out.append(
                    s.model_copy(
                        update={"then_body": walk(s.then_body), "else_body": walk(s.else_body)}
                    )
                )
        return tuple(out)

    new_body = walk(schedule.body)
    seen: set[str] = set()
    tensors: list[Tensor] = []
    for t in schedule.tensors:
        seen.add(t.name)
        tensors.append(updated.get(t.name, t))
    for nm, t in extra.items():
        if nm not in seen:
            seen.add(nm)
            tensors.append(t)
    return schedule.model_copy(update={"tensors": tuple(tensors), "body": new_body})
