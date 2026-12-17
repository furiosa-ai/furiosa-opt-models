"""Shared tensor-layout equality, companion scale derivation, and `OpRole` helpers."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ..mapping import Broadcast
from . import layout as ly
from . import method as sm
from .lower import dm_to_hbm, hbm_to_dm
from .method import ExecMethod
from .terms import OpRole

__all__ = ["find_scale", "role_from_method", "same_layout", "scale_for_dst"]


def same_layout(a: ly.Tensor, b: ly.Tensor) -> bool:
    """Returns `True` iff `a` and `b` share memory space, scalar, and layout ignoring name."""
    return type(a) is type(b) and a.model_copy(update={"name": b.name}) == b


def role_from_method(method: ExecMethod, src: ly.Tensor | None, dst: ly.Tensor) -> OpRole:
    """Derives `OpRole` for a synthesized `Transfer` from its `ExecMethod` and endpoints."""
    match method:
        case sm.TdmaMethod() | sm.PdmaMethod() | sm.HbmMulticastMethod() | sm.ClusterSwapMethod():
            if isinstance(dst, ly.HbmTensor) and not isinstance(src, ly.HbmTensor):
                return OpRole.STORE
            is_ld = isinstance(src, ly.HbmTensor) and not isinstance(dst, ly.HbmTensor)
            return OpRole.LOAD if is_ld else OpRole.STAGE
        case sm.DirectMethod() | sm.SwitchMethod():
            return OpRole.STAGE if isinstance(dst, ly.TrfTensor | ly.VrfTensor) else OpRole.COMPUTE


def find_scale(tensors: PyMapping[str, ly.Tensor], *names: str) -> ly.Tensor | None:
    """Finds the companion `_scales`/`_scale` layout for the first matching tensor name."""
    for nm in names:
        if (hit := tensors.get(f"{nm}_scales") or tensors.get(f"{nm}_scale")) is not None:
            return hit
    return None


def scale_for_dst(src_sc: ly.Tensor, dst: ly.Tensor, name: str) -> ly.Tensor:
    """Derives the companion scale tensor layout matching `dst`'s memory space and sharding."""
    if isinstance(src_sc, ly.DpeTensor):
        return src_sc.model_copy(update={"name": name})
    if isinstance(dst, ly.HbmTensor):
        if isinstance(src_sc, ly.DmTensor):
            return dm_to_hbm(src_sc, name)
        return ly.HbmTensor(name=name, scalar=src_sc.scalar, chip=dst.chip, element=src_sc.element)
    one, sc_ax = Broadcast(size=1), src_sc.axes()
    has_cs = isinstance(src_sc, ly.DmTensor | ly.VrfTensor | ly.TrfTensor)
    if isinstance(dst, ly.DmTensor):
        if isinstance(src_sc, ly.HbmTensor):
            return hbm_to_dm(src_sc).model_copy(update={"name": name})
        if has_cs:
            cl_ok = isinstance(dst.cluster, Broadcast) or dst.cluster.axes() <= sc_ax
            sl_ok = isinstance(dst.slice, Broadcast) or dst.slice.axes() <= sc_ax
            return ly.DmTensor(
                name=name,
                scalar=src_sc.scalar,
                chip=dst.chip,
                cluster=dst.cluster if cl_ok else src_sc.cluster,
                slice=dst.slice if sl_ok else src_sc.slice,
                element=src_sc.element,
            )
    if isinstance(dst, ly.TrfTensor | ly.VrfTensor):
        cl_ok = isinstance(dst.cluster, Broadcast) or dst.cluster.axes() <= sc_ax
        cl = dst.cluster if cl_ok else (src_sc.cluster if has_cs else one)
        return ly.VrfTensor(
            name=name,
            scalar=src_sc.scalar,
            chip=dst.chip,
            cluster=cl,
            slice=src_sc.slice if has_cs else one,
            element=src_sc.element,
        )
    return src_sc.model_copy(update={"name": name})
