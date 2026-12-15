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
    s_sl, d_sl = delta.src_slice, delta.dst_slice
    s_el, d_el = delta.src_elem, delta.dst_elem
    s_out, s_in = split(s_sl)
    d_out, d_in = split(d_sl)
    s_sl_sz, d_sl_sz = max(1, s_sl.allocated(sizes)), max(1, d_sl.allocated(sizes))
    s_out_sz, s_in_sz = max(1, s_out.allocated(sizes)), max(1, s_in.allocated(sizes))
    d_out_sz, d_in_sz = max(1, d_out.allocated(sizes)), max(1, d_in.allocated(sizes))
    fits = d_sl_sz <= cluster_slices
    found: list[tuple[ly.SwitchConfig, int]] = []

    if d_out == s_out and d_in == s_in and s_sl_sz == d_sl_sz and fits:
        found.append((ly.Forwarding(), 1))

    if (
        isinstance(d_out, Broadcast)
        and d_out.size > 1
        and d_in == s_in
        and s_out_sz <= d_out.size
        and d_out.size * d_in_sz <= cluster_slices
    ):
        found.append(
            (ly.Broadcast1(slice1=d_out.size, slice0=d_in_sz), min(pes, max(2, d_out.size)))
        )
    elif isinstance(d_sl, Broadcast) and 1 < d_sl.size <= pe_slices and s_sl == Broadcast(size=1):
        found.append((ly.Broadcast1(slice1=d_sl.size, slice0=1), min(pes, max(2, d_sl.size))))

    b01_ok = (d_out == s_out and s_in_sz <= d_in_sz) or (
        isinstance(d_out, Broadcast)
        and (
            s_sl_sz == 1
            or (s_out_sz <= d_out.size and s_in_sz <= d_in_sz and s_sl.axes() <= d_el.axes())
        )
    )
    if isinstance(d_sl, Pair) and isinstance(d_in, Broadcast) and d_in.size > 1 and fits and b01_ok:
        t0 = max(1, d_el.allocated(sizes) // max(1, d_in.size))
        cfg = ly.Broadcast01(slice1=d_out_sz, slice0=d_in.size, time0=t0)
        found.append((cfg, min(pes, max(2, d_out_sz))))

    if (
        isinstance(s_sl, Pair)
        and isinstance(d_sl, Pair)
        and d_out == s_in
        and d_in == s_out
        and fits
    ):
        found.append((ly.Transpose(slice1=d_out_sz, slice0=d_in_sz), min(pes, max(2, d_out_sz))))

    if (
        isinstance(d_out, Broadcast)
        and d_out.size > 1
        and isinstance(s_sl, Pair)
        and d_in == s_out
        and s_in_sz <= d_out.size
        and d_out.size * d_in_sz <= cluster_slices
    ):
        cfg_tb = ly.TransposedBroadcast1(slice1=d_out.size, slice0=d_in_sz)
        found.append((cfg_tb, min(pes, max(2, d_out.size))))

    s0 = max(s_in_sz, d_in_sz)
    if (
        s_out == d_out
        and bool(s_in.axes())
        and bool(d_in.axes())
        and s_in.axes() <= d_el.axes()
        and d_in.axes() <= s_el.axes()
        and s_in.axes().isdisjoint(d_in.axes())
        and 1 < s0 <= pe_slices
        and d_out_sz * s0 <= cluster_slices
        and fits
    ):
        t0 = max(1, d_el.allocated(sizes) // s0)
        cfg_it = ly.InterTranspose(slice1=d_out_sz, slice0=s0, time0=t0)
        found.append((cfg_it, min(pes, max(2, d_out_sz))))

    if (
        isinstance(d_sl, Broadcast)
        and pe_slices < d_sl.size <= cluster_slices
        and s_sl == Broadcast(size=1)
    ):
        found.append((ly.CustomBroadcast(ring_size=d_sl.size), min(pes, d_sl.size)))

    return tuple(found)
