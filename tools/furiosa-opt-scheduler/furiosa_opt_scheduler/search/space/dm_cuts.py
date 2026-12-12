"""Physical DM replication accounting and partitioned DM cut builders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from ...ir.program import AxisCut, ShapeTemplate, Space, TensorSpec, dtype_bytes


class AppliedCuts(NamedTuple):
    cluster: int
    slice: int


def applied_spatial_cuts(tpl: ShapeTemplate) -> AppliedCuts:
    if not tpl.dims:
        cl_p = math.prod((c.factor for c in tpl.cuts if c.level == "cluster"), start=1)
        pe_p = max(1, min(4, math.prod((c.factor for c in tpl.cuts if c.level == "pe"), start=1)))
        sl_p = pe_p * math.prod((c.factor for c in tpl.cuts if c.level == "slice"), start=1)
        return AppliedCuts(cl_p, sl_p)
    eff_cl, eff_sl = 1, 1
    for ax, sz in tpl.dims:
        rem = sz
        f_seq = math.prod(
            (c.factor for c in tpl.cuts if c.axis == ax and c.level == "time"), start=1
        )
        if f_seq > 1 and rem >= f_seq and rem % f_seq == 0:
            rem //= f_seq
        f_cl = math.prod(
            (c.factor for c in tpl.cuts if c.axis == ax and c.level == "cluster"), start=1
        )
        if f_cl > 1 and rem >= f_cl and rem % f_cl == 0:
            eff_cl *= f_cl
            rem //= f_cl
        f_sl = math.prod(
            (c.factor for c in tpl.cuts if c.axis == ax and c.level in ("pe", "slice")), start=1
        )
        if f_sl > 1 and rem >= f_sl and rem % f_sl == 0:
            eff_sl *= f_sl
            rem //= f_sl
    return AppliedCuts(eff_cl, eff_sl)


def pow2_div(val: int, cap: int) -> int:
    f = 1
    while f * 2 <= cap and val >= f * 2 and val % (f * 2) == 0:
        f *= 2
    return f


def dm_physical_copies(tpl: ShapeTemplate) -> int:
    """Count physical SRAM replicas emitted for a DM ShapeTemplate (512 when uncut)."""
    if tpl.space != Space.DM:
        return 1
    act = max(1, min(512, tpl.active_slices))
    cl_c = [c.factor for c in tpl.cuts if c.level == "cluster"]
    pe_c = [c.factor for c in tpl.cuts if c.level == "pe"]
    sl_c = [c.factor for c in tpl.cuts if c.level == "slice"]
    cl_p, pe_p = math.prod(cl_c, start=1), max(1, min(4, math.prod(pe_c, start=1)))
    sl_p = pe_p * math.prod(sl_c, start=1)
    cluster = 2 if (cl_p >= 2 or act > 256 or sl_p > 256) else 1
    sl = min(
        256,
        max(1, math.ceil(sl_p / cluster))
        if sl_p > 256
        else (sl_p if sl_p > 1 else max(1, act // cluster)),
    )
    app = applied_spatial_cuts(tpl)
    return (1 if app.cluster > 1 else cluster) * (1 if app.slice > 1 else sl)


def dm_physical_bytes(tpl: ShapeTemplate, logical_bytes: int = 0) -> int:
    base = logical_bytes if logical_bytes > 0 else tpl.nbytes
    return max(0, base) * dm_physical_copies(tpl)


def dm_run_bytes(
    dims: Sequence[tuple[str, int]],
    cuts: Sequence[AxisCut],
    dtype: str = "bf16",
    sp: Space = Space.DM,
) -> int:
    """Compute contiguous inner-row bytes per slice (<=256 B) for width-partitioned DM."""
    if sp != Space.DM or not dims or not cuts:
        return 256
    w_ax, width = dims[-1]
    lvls = ("time", "cluster", "pe", "slice")
    w_cut = math.prod((c.factor for c in cuts if c.axis == w_ax and c.level in lvls), start=1)
    return (
        256 if w_cut <= 1 else min(256, max(1, round(max(1, width // w_cut) * dtype_bytes(dtype))))
    )


def dm_data_slices(tpl: ShapeTemplate, max_slices: int = 512) -> int:
    """Count spatial slices holding distinct partitions of a DM template."""
    if tpl.space != Space.DM or not tpl.cuts:
        return max(1, min(max_slices, tpl.active_slices))
    app = applied_spatial_cuts(tpl)
    sp = app.cluster * app.slice
    return max(1, min(max_slices, sp if sp > 1 else tpl.active_slices))


def width_256b_cuts(
    ts: TensorSpec | None, fallback_width: int = 0, dtype: str = "bf16"
) -> Sequence[AxisCut]:
    """Partition trailing width with >=256 B contiguous inner run and 1x physical DM."""
    min_w = max(16, math.ceil(256.0 / max(0.5, dtype_bytes(ts.dtype if ts is not None else dtype))))
    return width_partition_cuts(ts, fallback_width, min_in_slice=min_w)


def width_partition_cuts(
    ts: TensorSpec | None, fallback_width: int = 0, *, min_in_slice: int = 16
) -> Sequence[AxisCut]:
    """Partition trailing width axis across cluster/PE/slice with 1x physical DM copies."""
    if ts is not None and len(ts.axes) >= 2:
        w_ax, width = list(ts.axes.items())[-1]
    elif fallback_width >= 16:
        w_ax, width = "Hidden", fallback_width
    else:
        return ()
    if width < max(16, min_in_slice) or width % 16 != 0:
        return ()
    out, rem = [], width
    for lvl, cap in (("cluster", 2), ("pe", 4), ("slice", 16)):
        f = pow2_div(rem // min_in_slice, cap) if rem >= 2 * min_in_slice else 1
        if f > 1 and rem % f == 0:
            out.append(AxisCut(w_ax, f, lvl))
            rem //= f
    has_cl = any(c.level == "cluster" for c in out)
    has_sl = any(c.level in ("pe", "slice") for c in out)
    return tuple(out) if (has_cl and has_sl and rem >= 8 and rem % 8 == 0) else ()


def row_partition_cuts(ts: TensorSpec | None, *, min_in_slice_rows: int = 2) -> Sequence[AxisCut]:
    """Partition leading row axis across cluster/slice keeping width unsplit and 1x DM copies."""
    if ts is None or len(ts.axes) < 2:
        return ()
    dims = list(ts.axes.items())
    r_ax, rows, width = dims[0][0], dims[0][1], dims[-1][1]
    if rows < 4 * min_in_slice_rows or width < 8 or rows % (2 * min_in_slice_rows) != 0:
        return ()
    cf = pow2_div(rows // min_in_slice_rows, 2)
    sf = pow2_div((rows // cf) // min_in_slice_rows, 256) if cf >= 2 else 1
    if cf < 2 or sf < 2 or (rows // cf) % sf != 0:
        return ()
    return (AxisCut(r_ax, cf, "cluster"), AxisCut(r_ax, sf, "slice"))


def rebind_cuts(t: TensorSpec | None, cuts: Sequence[AxisCut], axis_slot: int) -> Sequence[AxisCut]:
    if not cuts or t is None or len(t.axes) < 2:
        return tuple(cuts)
    ax_name, ax_size = list(t.axes.items())[axis_slot]
    prod = math.prod((c.factor for c in cuts), start=1)
    if ax_size < prod or ax_size % prod != 0:
        return ()
    return tuple(AxisCut(ax_name, c.factor, c.level) for c in cuts)


def make_cut_tpl(
    t: TensorSpec | None, sp: Space, cuts: Sequence[AxisCut], slot: int
) -> ShapeTemplate:
    eff_sp = t.space if (t and t.space in (Space.TRF, Space.VRF)) else sp
    eff_c = tuple(rebind_cuts(t, cuts, slot)) if (eff_sp == Space.DM and cuts) else ()
    dims, dt = (tuple(t.axes.items()) if t else ()), (t.dtype if t else "bf16")
    rb, nb = dm_run_bytes(dims, eff_c, dt, eff_sp), (t.nbytes or None) if t else None
    return ShapeTemplate(eff_sp, dt, dims, eff_c, 512, rb, False, nb)
