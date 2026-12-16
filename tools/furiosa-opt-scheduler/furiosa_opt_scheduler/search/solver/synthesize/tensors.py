"""Residency conversions and multi-regime tensor merging for synthesized `ScheduleIr`s."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ....ir.mapping import Broadcast, Mapping, Pair
from ....ir.schedule import Each, Run, ScheduleIr, Step
from ....ir.schedule.format import strip_pipeline_suffix
from ....ir.schedule.layout import DmTensor, HbmTensor, Tensor, TrfTensor, VrfTensor

__all__ = ["dm_to_hbm", "hbm_to_dm", "merge_regime_tensors", "trf_to_dm"]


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
        name=tensor.name,
        scalar=tensor.scalar,
        chip=tensor.chip,
        cluster=one,
        slice=one,
        element=tensor.element,
    )


def trf_to_dm(tensor: TrfTensor | VrfTensor, name: str) -> DmTensor:
    """Projects a register-file tensor onto a matching `DmTensor` staging layout."""
    if isinstance(tensor, TrfTensor) and not (
        isinstance(tensor.lane, Broadcast) and tensor.lane.size == 1
    ):
        el: Mapping = Pair(left=tensor.lane, right=tensor.element)
    else:
        el = tensor.element
    return DmTensor(
        name=name,
        scalar=tensor.scalar,
        chip=tensor.chip,
        cluster=tensor.cluster,
        slice=tensor.slice,
        element=el,
    )


def merge_regime_tensors(
    base: ScheduleIr, schedules: tuple[ScheduleIr, ...]
) -> tuple[tuple[Tensor, ...], tuple[ScheduleIr, ...]]:
    """Merges per-regime updated/extra tensors, disambiguating conflicting layouts per regime."""
    orig = {t.name: t for t in base.tensors}
    variants: dict[str, list[Tensor]] = {}
    for sched in schedules:
        for t in sched.tensors:
            if orig.get(t.name) == t:
                continue
            bucket = variants.setdefault(t.name, [])
            if t not in bucket:
                bucket.append(t)
    single = {nm: vs[0] for nm, vs in variants.items() if len(vs) == 1}
    multi = {nm for nm, vs in variants.items() if len(vs) > 1}
    merged: list[Tensor] = [single.get(t.name, t) for t in base.tensors]
    seen = {t.name for t in merged}
    for nm, t in single.items():
        if nm not in seen:
            seen.add(nm)
            merged.append(t)

    def patch_steps(steps: tuple[Step, ...], rmap: PyMapping[str, str]) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                k = s.dst_tensor or strip_pipeline_suffix(s.output)
                out.append(
                    s.model_copy(update={"dst_tensor": rmap[k]})
                    if s.synthesized_dst and k in rmap
                    else s
                )
            elif isinstance(s, Each):
                out.append(s.model_copy(update={"body": patch_steps(s.body, rmap)}))
            else:
                out.append(
                    s.model_copy(
                        update={
                            "then_body": patch_steps(s.then_body, rmap),
                            "else_body": patch_steps(s.else_body, rmap),
                        }
                    )
                )
        return tuple(out)

    rewritten: list[ScheduleIr] = []
    for idx, sched in enumerate(schedules):
        ren: dict[str, str] = {}
        for t in sched.tensors:
            if t.name in multi and orig.get(t.name) != t:
                alias = f"{t.name}_r{idx}"
                ren[t.name] = alias
                if alias not in seen:
                    seen.add(alias)
                    merged.append(t.model_copy(update={"name": alias}))
        rewritten.append(
            sched.model_copy(update={"body": patch_steps(sched.body, ren)}) if ren else sched
        )
    return tuple(merged), tuple(rewritten)
