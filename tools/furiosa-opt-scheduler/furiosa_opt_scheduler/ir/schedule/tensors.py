"""Nameless canonical device tensor layouts (`Hbm | Dm | Spm | Trf | Vrf | Dpe`)."""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping as PyMapping
from typing import Annotated, Literal, Protocol, Self, runtime_checkable

from pydantic import BeforeValidator, Field

from ..mapping import (
    Broadcast,
    Mapping,
    MappingNode,
    Modulo,
    MoveRule,
    Padding,
    Pair,
    Scalar,
    Stride,
    Symbol,
    factors_to_mapping,
    move_factors,
    to_factors,
)
from ..mapping import render as render_mapping
from ..mapping.nodes import RawDict
from ..schema import StrictModel

CLUSTER_SLICE_LIMIT = 256

__all__ = [
    "DeviceTensor",
    "Dm",
    "Dpe",
    "Hbm",
    "Spm",
    "Trf",
    "UnscaledTensor",
    "Vrf",
    "unwrap_tagged",
]


@runtime_checkable
class RawSeq(Protocol):
    def __iter__(self) -> Iterator[object]: ...


def unwrap_tagged(value: object, *, freeze_lists: bool = True) -> object:
    """Normalizes externally-tagged `{Tag: body}` objects and optionally freezes lists."""
    unwrapped = MappingNode.unwrap(value)
    if not freeze_lists or not isinstance(unwrapped, RawDict):
        return unwrapped

    def freeze(node: object) -> object:
        if isinstance(node, RawDict):
            return {str(k): freeze(v) for k, v in node.items()}
        if isinstance(node, RawSeq) and not isinstance(node, str | bytes):
            return tuple(freeze(x) for x in node)
        return node

    return freeze(unwrapped)


class DeviceTensor(StrictModel):
    """Nameless base for structured device tensor layouts keyed externally by `ValId`."""

    scalar: Scalar
    chip: Mapping

    def fields(self) -> tuple[tuple[str, Mapping], ...]:
        match self:
            case Hbm():
                return (("chip", self.chip), ("element", self.element))
            case Dm() | Vrf():
                return (
                    ("chip", self.chip), ("cluster", self.cluster),
                    ("slice", self.slice), ("element", self.element),
                )  # fmt: skip
            case Spm():
                return (
                    ("chip", self.chip), ("cluster", self.cluster),
                    ("pe", self.pe), ("element", self.element),
                )  # fmt: skip
            case Trf():
                return (
                    ("chip", self.chip), ("cluster", self.cluster), ("slice", self.slice),
                    ("lane", self.lane), ("element", self.element),
                )  # fmt: skip
            case Dpe():
                return (
                    ("chip", self.chip), ("cluster", self.cluster), ("slice", self.slice),
                    ("time", self.time), ("lane", self.lane), ("packet", self.packet),
                )  # fmt: skip
            case _:
                return (("chip", self.chip),)

    def axes(self) -> frozenset[str]:
        return frozenset(ax for _, m in self.fields() for ax in m.axes())

    def axis_sizes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for _, m in self.fields():
            for sym, sz in m.axis_sizes().items():
                out[sym] = max(out.get(sym, 0), sz)
        return out

    def rescale(self, axis: str, old: int, new: int) -> Self:
        pairs = self.fields()
        upd = {k: m.rescale(axis, old, new) for k, m in pairs}
        if isinstance(self, Hbm) and axis in self.axes():
            el = upd["element"]
            if (
                isinstance(el, Pair)
                and isinstance(st_l := el.left, Stride)
                and isinstance(st_l.inner, Symbol)
                and st_l.stride == old
                and st_l.inner.size % new == 0
            ):
                upd["element"] = Pair(left=Stride(inner=st_l.inner, stride=new), right=el.right)
            return self if all(upd[k] == m for k, m in pairs) else self.model_copy(update=upd)

        def cap_stride(node: Mapping) -> tuple[Mapping, bool]:
            if isinstance(node, Padding | Modulo):
                return node, False
            if (
                isinstance(node, Stride)
                and isinstance(node.inner, Symbol)
                and node.inner.symbol == axis
            ):
                if node.stride < old and old % node.stride == 0:
                    return Modulo(inner=node, modulo=old // node.stride), True
                return node, False
            if isinstance(node, Pair):
                lf, hit_l = cap_stride(node.left)
                if hit_l:
                    return Pair(left=lf, right=node.right), True
                rt, hit_r = cap_stride(node.right)
                if hit_r:
                    return Pair(left=node.left, right=rt), True
            return node, False

        def collapse(node: Mapping) -> Mapping:
            if (
                isinstance(node, Modulo)
                and isinstance(st := node.inner, Stride)
                and isinstance(st.inner, Symbol)
                and st.inner.symbol == axis
                and st.stride < new
                and new % st.stride == 0
                and node.modulo == new // st.stride
            ):
                return st
            if isinstance(node, Pair):
                lf, rt = collapse(node.left), collapse(node.right)

                def is_triv(m: Mapping) -> bool:
                    return (
                        isinstance(m, Stride)
                        and isinstance(m.inner, Symbol)
                        and m.inner.symbol == axis
                        and m.stride == new
                    )

                return rt if is_triv(lf) else lf if is_triv(rt) else Pair(left=lf, right=rt)
            return node

        if new > old and new % old == 0:
            k_fac = new // old
            split_ms: set[int] = set()
            mod_ms: set[int] = set()

            def find_splits(node: Mapping) -> None:
                if (
                    isinstance(node, Stride)
                    and isinstance(node.inner, Symbol)
                    and node.inner.symbol == axis
                    and node.stride > 8
                    and old % node.stride == 0
                ):
                    split_ms.add(node.stride)
                elif (
                    isinstance(node, Modulo)
                    and isinstance(node.inner, Symbol)
                    and node.inner.symbol == axis
                    and node.modulo > 8
                    and old % node.modulo == 0
                ):
                    mod_ms.add(node.modulo)
                elif isinstance(node, Pair):
                    find_splits(node.left)
                    find_splits(node.right)
                elif isinstance(node, Padding | Stride | Modulo):
                    find_splits(node.inner)

            for m_val in upd.values():
                find_splits(m_val)
            common_ms = sorted(split_ms & mod_ms)
            if common_ms:
                m0 = common_ms[0]

                def scale_split(node: Mapping) -> Mapping:
                    if (
                        isinstance(node, Stride)
                        and isinstance(node.inner, Symbol)
                        and node.inner.symbol == axis
                        and node.stride == m0
                    ):
                        return Stride(inner=node.inner, stride=m0 * k_fac)
                    if (
                        isinstance(node, Modulo)
                        and isinstance(node.inner, Symbol)
                        and node.inner.symbol == axis
                        and node.modulo == m0
                    ):
                        return Modulo(inner=node.inner, modulo=m0 * k_fac)
                    if isinstance(node, Pair):
                        return Pair(left=scale_split(node.left), right=scale_split(node.right))
                    if isinstance(node, Stride):
                        return Stride(inner=scale_split(node.inner), stride=node.stride)
                    if isinstance(node, Modulo):
                        return Modulo(inner=scale_split(node.inner), modulo=node.modulo)
                    if isinstance(node, Padding):
                        n_in = scale_split(node.inner)
                        if n_in.allocated() <= node.padding:
                            return Padding(
                                inner=n_in, padding=node.padding, padding_kind=node.padding_kind
                            )
                        return node
                    return node

                cand_upd = {k: scale_split(m_val) for k, m_val in upd.items()}
                if (
                    isinstance(self, Dm | Vrf)
                    and cand_upd["slice"].allocated() > CLUSTER_SLICE_LIMIT
                ):
                    sz_c = {**self.axis_sizes(), axis: new}
                    over_k = cand_upd["slice"].allocated() // CLUSTER_SLICE_LIMIT
                    if (
                        cand_upd["slice"].allocated() % CLUSTER_SLICE_LIMIT == 0
                        and (sf_c := to_factors(cand_upd["slice"], sz_c)) is not None
                        and (
                            mv_c := move_factors(
                                sf_c,
                                (),
                                over_k,
                                MoveRule(
                                    exclude=frozenset(sz_c),
                                    allow_pad=True,
                                    allow_bcast=False,
                                ),
                            )
                        )
                        is not None
                    ):
                        cand_upd["slice"] = factors_to_mapping(mv_c[0], sz_c)
                if isinstance(self, Trf):
                    el_c = cand_upd["element"]
                    if isinstance(el_c, Pair):
                        over_m = Stride(
                            inner=Modulo(inner=Symbol(symbol=axis, size=new), modulo=m0 * k_fac),
                            stride=m0,
                        )
                        cand_upd["element"] = Pair(left=over_m, right=upd["element"])
                if (
                    not isinstance(self, Dm | Vrf | Trf)
                    or cand_upd["slice"].allocated() <= CLUSTER_SLICE_LIMIT
                ):
                    upd = cand_upd

            over = Stride(inner=Symbol(symbol=axis, size=new), stride=old)
            if isinstance(self, Dm | Vrf | Trf) and upd["slice"].allocated() > CLUSTER_SLICE_LIMIT:
                sizes_new = {**self.axis_sizes(), axis: new}
                if (
                    isinstance(self, Dm | Vrf)
                    and (sl_f := to_factors(upd["slice"], sizes_new)) is not None
                    and (el_f := to_factors(upd["element"], sizes_new)) is not None
                    and (
                        mv := move_factors(
                            sl_f,
                            el_f,
                            k_fac,
                            MoveRule(exclude=frozenset({axis}), require_dst_axis=True),
                        )
                    )
                    is not None
                ):
                    new_sl = factors_to_mapping(mv[0], sizes_new)
                    if new_sl.allocated() <= CLUSTER_SLICE_LIMIT:
                        upd["slice"] = new_sl
                        upd["element"] = factors_to_mapping(mv[1], sizes_new)
                if upd["slice"].allocated() > CLUSTER_SLICE_LIMIT:
                    sl_new, capped = cap_stride(upd["slice"])
                    if capped and sl_new.allocated() <= CLUSTER_SLICE_LIMIT:
                        upd["slice"] = sl_new
                        el = upd["element"]
                        if isinstance(self, Trf):
                            upd["element"] = Pair(left=over, right=el)
                        elif axis in el.axes():
                            if (
                                isinstance(el, Pair)
                                and axis in el.left.axes()
                                and axis not in el.right.axes()
                            ):
                                upd["element"] = Pair(
                                    left=Pair(left=el.left, right=over), right=el.right
                                )
                            else:
                                upd["element"] = Pair(left=el, right=over)
            elif isinstance(self, Trf):
                el = upd["element"]
                if isinstance(el, Pair) and axis not in el.left.axes():
                    rt_new, capped = cap_stride(el.right)
                    if capped:
                        upd["element"] = Pair(
                            left=over, right=Pair(left=el.left, right=rt_new)
                        )
        elif new < old and old % new == 0:
            was_full = (
                isinstance(self, Dm | Vrf)
                and self.slice.allocated() == CLUSTER_SLICE_LIMIT
            )
            upd = {
                k: m if (isinstance(self, Trf) and k == "element") else collapse(m)
                for k, m in upd.items()
            }
            if was_full and upd["slice"].allocated() < CLUSTER_SLICE_LIMIT:
                k_down = CLUSTER_SLICE_LIMIT // max(1, upd["slice"].allocated())

                def is_ax_stride(m: Mapping) -> bool:
                    if not (isinstance(m, Stride) and m.stride < new):
                        return False
                    if isinstance(m.inner, Symbol):
                        return m.inner.symbol == axis
                    return (
                        isinstance(m.inner, Modulo)
                        and isinstance(m.inner.inner, Symbol)
                        and m.inner.inner.symbol == axis
                    )

                def pad_down(node: Mapping) -> tuple[Mapping, bool]:
                    if isinstance(node, Padding):
                        return node, False
                    if isinstance(node, Pair):
                        if is_ax_stride(node.left) and isinstance(node.right, Broadcast):
                            return (
                                Pair(
                                    left=node.left,
                                    right=Broadcast(size=node.right.size * k_down),
                                ),
                                True,
                            )
                        if isinstance(node.left, Broadcast) and is_ax_stride(node.right):
                            return (
                                Pair(
                                    left=Broadcast(size=node.left.size * k_down),
                                    right=node.right,
                                ),
                                True,
                            )
                        if is_ax_stride(node.left) and not isinstance(node.right, Padding):
                            return (
                                Pair(
                                    left=Pair(left=node.left, right=Broadcast(size=k_down)),
                                    right=node.right,
                                ),
                                True,
                            )
                        lf, hl = pad_down(node.left)
                        if hl:
                            return Pair(left=lf, right=node.right), True
                        rt, hr = pad_down(node.right)
                        if hr:
                            return Pair(left=node.left, right=rt), True
                    if is_ax_stride(node) and isinstance(node, Stride):
                        live = new // node.stride
                        return Padding(inner=node, padding=live * k_down), True
                    return node, False

                p_sl, hit_p = pad_down(upd["slice"])
                if hit_p and p_sl.allocated() == CLUSTER_SLICE_LIMIT:
                    upd["slice"] = p_sl
        return self if all(upd[k] == m for k, m in pairs) else self.model_copy(update=upd)

    def slice_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        match self:
            case Hbm() | Dm() | Spm() | Vrf():
                return self.scalar.byte_size(self.element.allocated(sizes))
            case Trf():
                return self.scalar.byte_size(
                    self.lane.allocated(sizes) * self.element.allocated(sizes)
                )
            case Dpe():
                elems = (
                    self.time.allocated(sizes)
                    * self.lane.allocated(sizes)
                    * self.packet.allocated(sizes)
                )
                return self.scalar.byte_size(elems)
            case _:
                return 0

    def per_chip_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        match self:
            case Hbm():
                spatial = 1
            case Dm():
                spatial = self.cluster.logical(sizes) * self.slice.logical(sizes)
            case Trf() | Vrf() | Dpe():
                spatial = self.cluster.allocated(sizes) * self.slice.allocated(sizes)
            case Spm():
                spatial = self.cluster.allocated(sizes) * self.pe.allocated(sizes)
            case _:
                spatial = 1
        return spatial * self.slice_size(sizes)

    def total_size(self, sizes: PyMapping[str, int] | None = None) -> int:
        return self.chip.allocated(sizes) * self.per_chip_size(sizes)

    def format_rust(self) -> str:
        """Formats this tensor layout in Rust `XxxTensor<...>` type syntax."""
        args = ", ".join((self.scalar.value, *(render_mapping(m) for _, m in self.fields())))
        return f"{type(self).__name__}Tensor<{args}>"


class Hbm(DeviceTensor):
    """Exact mirror of `HbmTensor<D, Chip, Element>`."""

    kind: Literal["Hbm"] = "Hbm"
    element: Mapping


class Dm(DeviceTensor):
    """Exact mirror of `DmTensor<D, Chip, Cluster, Slice, Element>`."""

    kind: Literal["Dm"] = "Dm"
    cluster: Mapping
    slice: Mapping
    element: Mapping


class Spm(DeviceTensor):
    """Exact mirror of `SpmTensor<D, Chip, Cluster, Pe, Element>`."""

    kind: Literal["Spm"] = "Spm"
    cluster: Mapping
    pe: Mapping
    element: Mapping


class Trf(DeviceTensor):
    """Exact mirror of `TrfTensor<D, Chip, Cluster, Slice, Lane, Element>`."""

    kind: Literal["Trf"] = "Trf"
    cluster: Mapping
    slice: Mapping
    lane: Mapping
    element: Mapping


class Vrf(DeviceTensor):
    """Exact mirror of `VrfTensor<D, Chip, Cluster, Slice, Element>`."""

    kind: Literal["Vrf"] = "Vrf"
    cluster: Mapping
    slice: Mapping
    element: Mapping


class Dpe(DeviceTensor):
    """Exact mirror of `DpeTensor<D, Chip, Cluster, Slice, Time, Lane, Packet>`."""

    kind: Literal["Dpe"] = "Dpe"
    cluster: Mapping
    slice: Mapping
    time: Mapping
    lane: Mapping
    packet: Mapping


UnscaledTensor = Annotated[
    Hbm | Dm | Spm | Trf | Vrf | Dpe,
    Field(discriminator="kind"),
    BeforeValidator(unwrap_tagged),
]

for model in (Hbm, Dm, Spm, Trf, Vrf, Dpe):
    model.model_rebuild()
