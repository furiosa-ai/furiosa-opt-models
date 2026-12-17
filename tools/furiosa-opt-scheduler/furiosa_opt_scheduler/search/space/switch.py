"""Exact structural intra-cluster `SwitchConfig` legality matcher."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...ir.mapping import Broadcast, Mapping, Padding, Pair
from ...ir.schedule import layout as ly
from ...machine import Machine
from .route_match import factorized_route

__all__ = ["SliceDelta", "configs"]


@dataclass(frozen=True, slots=True)
class SliceDelta:
    """Source and destination `(slice, element)` mappings inside one cluster."""

    src_slice: Mapping
    src_elem: Mapping
    dst_slice: Mapping
    dst_elem: Mapping


def configs(
    delta: SliceDelta, sizes: PyMapping[str, int], machine: Machine
) -> tuple[tuple[ly.SwitchConfig, int], ...]:
    """Returns all structurally legal `(SwitchConfig, ring_size)` realizations for `delta`."""

    def split(m: Mapping) -> tuple[Mapping, Mapping]:
        return (m.left, m.right) if isinstance(m, Pair) else (Broadcast(size=1), m)

    pe_slices, pes = machine.chip.cluster.pe.slices, machine.chip.cluster.pes
    cluster_slices = pes * pe_slices
    source_slice, target_slice = delta.src_slice, delta.dst_slice
    source_elem, target_elem = delta.src_elem, delta.dst_elem
    src_out, src_in = split(source_slice)
    dst_out, dst_in = split(target_slice)
    src_slice_sz = max(1, source_slice.allocated(sizes))
    dst_slice_sz = max(1, target_slice.allocated(sizes))
    src_out_sz, src_in_sz = max(1, src_out.allocated(sizes)), max(1, src_in.allocated(sizes))
    dst_out_sz, dst_in_sz = max(1, dst_out.allocated(sizes)), max(1, dst_in.allocated(sizes))
    src_elem_sz, dst_elem_sz = (
        max(1, source_elem.allocated(sizes)),
        max(1, target_elem.allocated(sizes)),
    )
    dst_elem_axes = target_elem.axes()
    fits = dst_slice_sz <= cluster_slices
    found: list[tuple[ly.SwitchConfig, int]] = []

    def real_axis(m: Mapping) -> bool:
        return (
            not isinstance(m, Padding | Broadcast)
            and bool(m.axes())
            and (not isinstance(m, Pair) or (real_axis(m.left) and real_axis(m.right)))
        )

    def expands_time(moved: Mapping, ratio: int) -> bool:
        return (
            ratio > 1
            and dst_elem_sz == ratio * src_elem_sz
            and real_axis(moved)
            and moved.axes() <= dst_elem_axes
        )

    if dst_out == src_out and dst_in == src_in and src_slice_sz == dst_slice_sz and fits:
        found.append((ly.Forwarding(), 1))

    if (
        isinstance(dst_out, Broadcast)
        and dst_in == src_in
        and src_out_sz <= dst_out.size
        and dst_out.size * dst_in_sz <= cluster_slices
        and expands_time(src_out, dst_out.size)
    ):
        found.append(
            (ly.Broadcast1(slice1=dst_out.size, slice0=dst_in_sz), min(pes, max(2, dst_out.size)))
        )

    b01_inner = (
        dst_out == src_out and src_in_sz <= dst_in_sz and expands_time(src_in, dst_in.size)
        if isinstance(dst_in, Broadcast)
        else False
    )
    b01_full = (
        isinstance(dst_out, Broadcast)
        and isinstance(dst_in, Broadcast)
        and (
            (src_out_sz <= dst_out.size and src_in_sz <= dst_in_sz)
            if isinstance(source_slice, Pair)
            else src_slice_sz <= dst_out.size * dst_in.size
        )
        and expands_time(source_slice, dst_out.size * dst_in.size)
    )
    if (
        isinstance(target_slice, Pair)
        and isinstance(dst_in, Broadcast)
        and dst_in.size > 1
        and fits
        and (b01_inner or b01_full)
    ):
        t0 = max(1, dst_elem_sz // max(1, dst_in.size))
        cfg = ly.Broadcast01(slice1=dst_out_sz, slice0=dst_in.size, time0=t0)
        found.append((cfg, min(pes, max(2, dst_out_sz))))

    if (
        isinstance(source_slice, Pair)
        and isinstance(target_slice, Pair)
        and dst_out == src_in
        and dst_in == src_out
        and src_elem_sz == dst_elem_sz
        and fits
    ):
        found.append(
            (ly.Transpose(slice1=dst_out_sz, slice0=dst_in_sz), min(pes, max(2, dst_out_sz)))
        )

    if (
        isinstance(dst_out, Broadcast)
        and isinstance(source_slice, Pair)
        and dst_in == src_out
        and src_in_sz <= dst_out.size
        and dst_out.size * dst_in_sz <= cluster_slices
        and expands_time(src_in, dst_out.size)
    ):
        cfg_tb = ly.TransposedBroadcast1(slice1=dst_out.size, slice0=dst_in_sz)
        found.append((cfg_tb, min(pes, max(2, dst_out.size))))

    s0 = max(src_in_sz, dst_in_sz)
    if (
        src_out == dst_out
        and bool(src_in.axes())
        and bool(dst_in.axes())
        and src_in.axes() <= target_elem.axes()
        and dst_in.axes() <= source_elem.axes()
        and src_in.axes().isdisjoint(dst_in.axes())
        and 1 < s0 <= pe_slices
        and dst_out_sz * s0 <= cluster_slices
        and fits
    ):
        t0 = max(1, target_elem.allocated(sizes) // s0)
        cfg_it = ly.InterTranspose(slice1=dst_out_sz, slice0=s0, time0=t0)
        found.append((cfg_it, min(pes, max(2, dst_out_sz))))
    if (
        not found
        and (
            fit := factorized_route(
                (source_slice, target_slice), (source_elem, target_elem), sizes, pes, cluster_slices
            )
        )
        is not None
    ):
        found.append(fit)

    if (
        isinstance(target_slice, Broadcast)
        and pe_slices < target_slice.size <= cluster_slices
        and source_slice == Broadcast(size=1)
        and not any(isinstance(cfg, ly.CustomBroadcast) for cfg, _ in found)
    ):
        found.append((ly.CustomBroadcast(ring_size=target_slice.size), target_slice.size))

    return tuple(found)
