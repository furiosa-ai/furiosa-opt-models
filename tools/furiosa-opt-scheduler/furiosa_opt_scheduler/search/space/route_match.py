"""Sole packet and switch relation with 1:1 Rust `route.rs` / `map.rs` resolution order."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...cost.route import (
    covers_slice,
    factorized_route,
    local_slice_cover,
    packet_elems,
    switch_route,
    trf_switch_pair,
)
from ...ir import mapping as mp
from ...ir.schedule import ir as sc
from ...ir.schedule import method as ly
from ...machine import Machine
from . import coordinates as co

__all__ = [
    "covers_slice",
    "factorized_inter_transpose",
    "factorized_route",
    "local_slice_cover",
    "packet_elems",
    "switch_route",
    "switch_weight_config",
    "trf_switch_config",
    "trf_switch_pair",
]


def factorized_inter_transpose(
    slices_pair: tuple[mp.Mapping, mp.Mapping],
    elems_pair: tuple[mp.Mapping, mp.Mapping],
    sizes: PyMapping[str, int],
    pes: int,
    cluster_slices: int,
) -> tuple[ly.InterTranspose, int] | None:
    hit = factorized_route(slices_pair, elems_pair, sizes, pes, cluster_slices)
    return (hit[0], hit[1]) if hit is not None and isinstance(hit[0], ly.InterTranspose) else None


def trf_switch_config(
    src_v: sc.ValueType, dst_v: sc.ValueType, eff: PyMapping[str, int], mach: Machine
) -> tuple[ly.SwitchConfig, int] | None:
    pair = trf_switch_pair(src_v, dst_v, eff, mach)
    return pair[0] if pair is not None else None


def switch_weight_config(
    act_dm: sc.Dm, wt_trf: sc.Trf, eff: PyMapping[str, int], mach: Machine
) -> ly.SwitchConfig | None:
    if (
        act_dm.cluster.allocated(eff) != wt_trf.cluster.allocated(eff)
        or act_dm.slice.allocated(eff) != wt_trf.slice.allocated(eff)
        or not isinstance(act_dm.element, mp.Pair)
        or not isinstance(st := act_dm.element.left, mp.Stride)
        or not isinstance(st.inner, mp.Symbol)
        or st.stride < 2
    ):
        return None
    pe, pes = mach.chip.cluster.pe, mach.chip.cluster.pes
    wt_el = wt_trf.element.left if isinstance(wt_trf.element, mp.Pair) else wt_trf.element
    if pe.tu.dpe.mac_rows * st.stride * wt_el.allocated(eff) * 4 > pe.sram.vrf // 2:
        return None
    hit = switch_route(
        (act_dm.slice, wt_trf.slice),
        (st, co.pair(st, co.modulo(st.inner, st.stride))),
        eff,
        (pes, pes * pe.slices),
        pkt_elems=1,
    )
    return hit[0] if hit is not None else None
