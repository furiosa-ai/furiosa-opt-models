"""Neutral `Choice -> (ExecMethod, Tensor, Hoist)` projection shared by `derivation` and `proof`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...ir.schedule import (
    ClusterSwapMethod,
    DirectMethod,
    Each,
    ExecMethod,
    PdmaMethod,
    Run,
    ScheduleIr,
    Step,
    SwitchMethod,
    TdmaMethod,
)
from ...ir.schedule.format import strip_pipeline_suffix
from ...ir.schedule.layout import (
    DmTensor,
    DpeTensor,
    HbmTensor,
    SpmTensor,
    Tensor,
    TrfTensor,
    VrfTensor,
)
from ...ir.schedule.lower import dm_to_hbm, hbm_to_dm, unpack_names
from ...ir.work import MemorySpace
from ..space.transfer import TransferKind
from .assignment import Choice, is_load, is_store

__all__ = [
    "choose_method",
    "choose_tensor",
    "hoisted_carry",
    "layout_memory",
    "needs_hbm_multicast",
    "protected_tensors",
]


def layout_memory(tensor: Tensor) -> MemorySpace:
    """Returns the `MemorySpace` corresponding to a structured device `Tensor` layout."""
    match tensor:
        case HbmTensor():
            return MemorySpace.HBM
        case DmTensor() | DpeTensor():
            return MemorySpace.DM
        case TrfTensor():
            return MemorySpace.TRF
        case VrfTensor():
            return MemorySpace.VRF
        case SpmTensor():
            return MemorySpace.SPM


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


def protected_tensors(schedule: ScheduleIr) -> frozenset[str]:
    """Collects external inputs, carry handles, and primary HBM tensors protected from spill."""
    protected: set[str] = set()
    first_hbm = next((t.name for t in schedule.tensors if isinstance(t, HbmTensor)), None)
    if first_hbm is not None:
        protected.add(first_hbm)

    def walk(steps: tuple[Step, ...], bound: set[str]) -> None:
        for s in steps:
            if isinstance(s, Run):
                for o in s.operands:
                    if o.name not in bound:
                        protected.add(o.name)
                        protected.add(strip_pipeline_suffix(o.name))
                bound.update(s.lhs_names())
            elif isinstance(s, Each):
                for field_s in (s.carry, s.init, s.result, s.bind):
                    for tok in unpack_names(field_s):
                        protected.add(tok)
                        protected.add(strip_pipeline_suffix(tok))
                walk(s.body, set(bound) | set(unpack_names(s.carry)))
                bound.update(unpack_names(s.bind))
            else:
                walk(s.then_body, set(bound))
                walk(s.else_body, set(bound))

    walk(schedule.body, set())
    return frozenset(protected)


def hoisted_carry(
    each: Each, hoisted_binds: frozenset[str], layouts: PyMapping[str, Tensor]
) -> tuple[Run | None, Run | None]:
    """Finds a hoisted `(load, store)` carry pair directly inside `each.body`."""
    cin, cout = None, None
    for step in each.body:
        if not isinstance(step, Run) or step.bind not in hoisted_binds:
            continue
        ops = step.operands
        if is_load(step, layouts) and len(ops) == 1 and ops[0].name == each.carry:
            cin = step
        elif (
            is_store(step, layouts) and step.bind == each.result
            and len(ops) == 2 and ops[1].name == each.carry
        ):  # fmt: skip
            cout = step
    return (cin, cout) if cin is not None and cout is not None else (None, None)
