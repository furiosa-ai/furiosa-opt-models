"""Exact structural intra-cluster `SwitchConfig` legality matcher."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...ir.mapping import Broadcast, Mapping, Pair
from ...ir.schedule import layout as ly
from ...machine import Machine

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
    fits = dst_slice_sz <= cluster_slices
    found: list[tuple[ly.SwitchConfig, int]] = []

    if dst_out == src_out and dst_in == src_in and src_slice_sz == dst_slice_sz and fits:
        found.append((ly.Forwarding(), 1))

    if (
        isinstance(dst_out, Broadcast)
        and dst_out.size > 1
        and dst_in == src_in
        and src_out_sz <= dst_out.size
        and dst_out.size * dst_in_sz <= cluster_slices
    ):
        found.append(
            (ly.Broadcast1(slice1=dst_out.size, slice0=dst_in_sz), min(pes, max(2, dst_out.size)))
        )
    elif (
        isinstance(target_slice, Broadcast)
        and 1 < target_slice.size <= pe_slices
        and source_slice == Broadcast(size=1)
    ):
        found.append(
            (ly.Broadcast1(slice1=target_slice.size, slice0=1), min(pes, max(2, target_slice.size)))
        )

    b01_ok = (dst_out == src_out and src_in_sz <= dst_in_sz) or (
        isinstance(dst_out, Broadcast)
        and (
            src_slice_sz == 1
            or (
                src_out_sz <= dst_out.size
                and src_in_sz <= dst_in_sz
                and source_slice.axes() <= target_elem.axes()
            )
        )
    )
    if (
        isinstance(target_slice, Pair)
        and isinstance(dst_in, Broadcast)
        and dst_in.size > 1
        and fits
        and b01_ok
    ):
        t0 = max(1, target_elem.allocated(sizes) // max(1, dst_in.size))
        cfg = ly.Broadcast01(slice1=dst_out_sz, slice0=dst_in.size, time0=t0)
        found.append((cfg, min(pes, max(2, dst_out_sz))))

    if (
        isinstance(source_slice, Pair)
        and isinstance(target_slice, Pair)
        and dst_out == src_in
        and dst_in == src_out
        and fits
    ):
        found.append(
            (ly.Transpose(slice1=dst_out_sz, slice0=dst_in_sz), min(pes, max(2, dst_out_sz)))
        )

    if (
        isinstance(dst_out, Broadcast)
        and dst_out.size > 1
        and isinstance(source_slice, Pair)
        and dst_in == src_out
        and src_in_sz <= dst_out.size
        and dst_out.size * dst_in_sz <= cluster_slices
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
        isinstance(target_slice, Broadcast)
        and pe_slices < target_slice.size <= cluster_slices
        and source_slice == Broadcast(size=1)
    ):
        found.append((ly.CustomBroadcast(ring_size=target_slice.size), min(pes, target_slice.size)))

    return tuple(found)
