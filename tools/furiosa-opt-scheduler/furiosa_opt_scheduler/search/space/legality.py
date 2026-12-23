"""Single upfront hardware and fixed-scheduler legality checker (`is_legal`)."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...cost.route import packet_elems, switch_route, trf_switch_pair
from ...ir import mapping as mp
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...machine import Machine

__all__ = [
    "contract_row_coverage_legal",
    "direct_dm_vrf_legal",
    "dma_transfer_legal",
    "hbm_load_elem_preserved",
    "large_dm_scratch_limit",
    "max_replicated_weight_dm",
    "pinned_dm_budget",
    "route_dm_for_trf",
    "switch_transfer_legal",
    "trf_switch_legal",
    "vrf_half_cap",
]


def switch_transfer_legal(
    src: sc.Dm,
    dst: sc.Dm | sc.Vrf,
    mach: Machine,
    ext: PyMapping[str, int] | None = None,
) -> mt.SwitchConfig | None:
    """Returns legal `SwitchConfig` iff hardware route, packet alignment, and ratio hold."""
    eff = {**src.axis_sizes(), **dst.axis_sizes(), **(ext or {})}
    pes = mach.chip.cluster.pes
    cl_sl = pes * mach.chip.cluster.pe.slices
    pkt = mach.chip.cluster.switch.packet_bytes
    if (
        src.scalar != dst.scalar
        or src.slice_size(eff) % pkt != 0
        or dst.slice_size(eff) % pkt != 0
    ):
        return None
    hit = switch_route(
        (src.slice, dst.slice),
        (src.element, dst.element),
        eff,
        (pes, cl_sl),
        packet_elems(src.scalar, mach),
    )
    return hit[0] if hit is not None else None


def trf_switch_legal(
    src: sc.ValueType,
    dst: sc.ValueType,
    mach: Machine,
    ext: PyMapping[str, int] | None = None,
) -> bool:
    """Verifies `Dm -> Trf` Switch route matches Rust `route.rs` (`InTime` prefix + `K_slice`)."""
    eff = {**src.axis_sizes(), **dst.axis_sizes(), **(ext or {})}
    return trf_switch_pair(src, dst, eff, mach) is not None


def route_dm_for_trf(
    src: sc.Dm,
    dst: sc.Trf,
    mach: Machine,
    ext: PyMapping[str, int] | None = None,
) -> sc.Dm | None:
    """Builds a legal 1-hop `ActRouteDm` when `src` and `dst` differ in `K_slice` after tiling."""
    eff = {**src.axis_sizes(), **dst.axis_sizes(), **(ext or {})}
    if (
        src.scalar != dst.scalar
        or src.cluster != dst.cluster
        or not isinstance(src.element, mp.Pair)
        or not isinstance(src.element.right, mp.Modulo)
        or not isinstance(src.element.right.inner, mp.Symbol)
    ):
        return None
    k_ax = src.element.right.inner.symbol
    s_k = next(
        (
            f
            for f in (mp.to_factors(src.slice, eff) or ())
            if f.kind is mp.FactorKind.AXIS and f.axis == k_ax
        ),
        None,
    )
    d_k = next(
        (
            f
            for f in (mp.to_factors(dst.slice, eff) or ())
            if f.kind is mp.FactorKind.AXIS and f.axis == k_ax
        ),
        None,
    )
    if s_k is None or d_k is None or s_k.stride <= d_k.stride or s_k.stride % d_k.stride != 0:
        return None
    k_ratio = s_k.stride // d_k.stride
    s_row = next(
        (
            f
            for f in (mp.to_factors(src.slice, eff) or ())
            if f.kind is mp.FactorKind.AXIS and f.axis != k_ax and f.extent % k_ratio == 0
        ),
        None,
    )
    if s_row is None:
        return None
    d_row = next(
        (
            f
            for f in (mp.to_factors(dst.slice, eff) or ())
            if f.kind is mp.FactorKind.AXIS and f.axis == s_row.axis
        ),
        None,
    )
    row_sl_fs: tuple[mp.Factor, ...]
    if d_row is not None and d_row.stride > s_row.stride and s_row.extent >= d_row.extent * k_ratio:
        r_keep = d_row.extent
        inner_tot = s_row.extent // r_keep
        inner_keep = inner_tot // k_ratio
        row_over = mp.Factor(s_row.axis, s_row.stride * inner_keep, k_ratio)
        row_sl_fs = (
            d_row,
            mp.Factor(s_row.axis, s_row.stride, inner_keep),
        )
    elif (sp := mp.split_factor(s_row, s_row.extent // k_ratio)) is not None:
        row_over, row_in = sp
        row_sl_fs = (row_in,)
    else:
        return None
    new_sl_list: list[mp.Factor] = []
    for f in mp.to_factors(src.slice, eff) or ():
        if f == s_row:
            new_sl_list.extend(row_sl_fs)
        elif f == s_k:
            new_sl_list.append(d_k)
        else:
            new_sl_list.append(f)
    new_sl = mp.factors_to_mapping(new_sl_list, eff)
    new_el = mp.Pair(
        left=mp.Pair(left=src.element.left, right=mp.factor_to_mapping(row_over, eff)),
        right=mp.Modulo(inner=src.element.right.inner, modulo=d_k.stride),
    )
    cand = src.model_copy(update={"slice": new_sl, "element": new_el})
    return cand if trf_switch_legal(cand, dst, mach, eff) else None


def contract_row_coverage_legal(
    act: tuple[sc.Trf, sc.Vrf],
    dst: sc.Dm,
    axis: str,
    ext: PyMapping[str, int] | None = None,
    weight: tuple[sc.Dm, sc.Vrf] | None = None,
) -> bool:
    """Enforces `fp8_channel.rs:791-792`: `DstSlice + ActScale/WeightScale` cover `Rows` & `Out`."""
    act_trf, act_sc = act
    w_dm, w_sc = weight if weight is not None else (None, None)
    eff = {
        **act_trf.axis_sizes(),
        **act_sc.axis_sizes(),
        **dst.axis_sizes(),
        **(w_dm.axis_sizes() if w_dm is not None else {}),
        **(w_sc.axis_sizes() if w_sc is not None else {}),
        **(ext or {}),
    }

    def ax_prod(node: mp.Mapping, ax: str) -> int:
        fs = mp.to_factors(node, eff)
        if fs is None:
            return 0
        prod = 1
        for f in fs:
            if f.kind is mp.FactorKind.AXIS and f.axis == ax:
                prod *= f.extent
        return prod

    need = ax_prod(act_trf.lane, axis) * ax_prod(act_trf.element, axis)
    if need > 1:
        cov = ax_prod(dst.slice, axis) * ax_prod(act_sc.element, axis)
        if cov < need or dst.slice.allocated(eff) != act_sc.slice.allocated(eff):
            return False
    if w_dm is not None and w_sc is not None:
        trf_axes = act_trf.element.axes() | act_trf.lane.axes()
        for out_ax in w_dm.element.axes() - trf_axes:
            need_o = ax_prod(w_dm.slice, out_ax) * ax_prod(w_dm.element, out_ax)
            cov_o = ax_prod(dst.slice, out_ax) * ax_prod(w_sc.element, out_ax)
            if cov_o < need_o:
                return False
    return True


def direct_dm_vrf_legal(
    src: sc.Dm, dst: sc.Vrf, ext: PyMapping[str, int] | None = None
) -> bool:
    """Enforces Rust `ops/transfer.rs:467` (`Direct Dm -> Vrf` cluster, slice, elem size match)."""
    eff = {**src.axis_sizes(), **dst.axis_sizes(), **(ext or {})}
    return (
        src.cluster.allocated(eff) == dst.cluster.allocated(eff)
        and src.slice.allocated(eff) == dst.slice.allocated(eff)
        and src.element.allocated(eff) == dst.element.allocated(eff)
    )


def hbm_load_elem_preserved(
    src: sc.Hbm, dst: sc.Dm, axis: str, ext: PyMapping[str, int] | None = None
) -> bool:
    """Enforces `assert_element_preserved` on non-tiled 1D HBM -> DM loads (e.g. norm gains)."""
    if axis in src.axes():
        return True
    eff = {**src.axis_sizes(), **dst.axis_sizes(), **(ext or {})}
    return src.element.allocated(eff) == dst.slice.allocated(eff) * dst.element.allocated(eff) or (
        dst.element.allocated(eff) <= src.element.allocated(eff)
    )


def dma_transfer_legal(src: sc.Dm, dst: sc.Dm) -> bool:
    """Rejects sub-8B unaligned inner element mismatches across DM transfers."""
    return not (src.element != dst.element and src.scalar.byte_size(1) < 8)


def vrf_half_cap(mach: Machine) -> int:
    """Half VRF capacity per slice: scratch above this cannot share VRF with live tensors."""
    return mach.chip.cluster.pe.sram.vrf // 2


def pinned_dm_budget(mach: Machine) -> int:
    """Max outer-pinned DM bytes/slice across an inner `Fold` (10/16 physical pages)."""
    return mach.chip.cluster.pe.sram.dm * 5 // 8


def large_dm_scratch_limit(mach: Machine | None = None) -> int:
    """Scratch threshold above which post-op weights must not be `1+n+1` carried across the op."""
    return (mach or Machine()).chip.cluster.pe.sram.dm // 3


def max_replicated_weight_dm(mach: Machine) -> int:
    """Max per-slice DM size for replicated (`k > 1`) weight layouts (`1/8` slice DM)."""
    return mach.chip.cluster.pe.sram.dm // 8
