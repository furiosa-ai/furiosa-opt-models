"""DM variant expansion, norm VRF capacity guard, and PCIe DM IO resolution."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final, NamedTuple

from ...ir.program import AxisCut, Program, ShapeTemplate, Space, TensorSpec
from .dm_cuts import (
    dm_data_slices as dm_data_slices,
    dm_physical_bytes as dm_physical_bytes,
    dm_physical_copies as dm_physical_copies,
    dm_run_bytes as dm_run_bytes,
    make_cut_tpl as make_cut_tpl,
    pow2_div as pow2_div,
    rebind_cuts as rebind_cuts,
    row_partition_cuts as row_partition_cuts,
    width_256b_cuts as width_256b_cuts,
    width_partition_cuts as width_partition_cuts,
)

VRF_BANK_BYTES: Final[int] = 8_192


class InSliceDims(NamedTuple):
    rows: int
    width: int
    width_unsplit: bool


class DmCutVariant(NamedTuple):
    suffix: str
    cuts: Sequence[AxisCut]
    axis_slot: int


class PcieDmIo(NamedTuple):
    in_cuts: Sequence[ShapeTemplate]
    out_cuts: Sequence[ShapeTemplate]
    eff_pay: int


class TaggedIo(NamedTuple):
    suffix: str
    in_cuts: Sequence[ShapeTemplate]
    out_cuts: Sequence[ShapeTemplate]


def spread_norm_cuts(ts: TensorSpec | None, tile_rows: int) -> Sequence[AxisCut]:
    """Width-split Spread DM cuts when unsplit-width norm overflows the 8 KiB VRF bank."""
    if ts is None or len(ts.axes) < 2:
        return ()
    w_ax, width = list(ts.axes.items())[-1]
    if width < 128 or width % 16 != 0:
        return ()
    chunk = 16
    while chunk < width and (width % chunk != 0 or width // chunk > 256):
        chunk += 16
    if chunk >= width or width % chunk != 0:
        return ()
    if 4 * chunk + 32 * max(1, min(tile_rows, 64)) > VRF_BANK_BYTES:
        return ()
    parts = width // chunk
    if parts >= 4 and parts % 2 == 0:
        return (AxisCut(w_ax, 2, "cluster"), AxisCut(w_ax, parts // 2, "slice"))
    return (AxisCut(w_ax, parts, "slice"),)


def norm_in_slice_dims(tpl: ShapeTemplate, tile_rows: int) -> InSliceDims:
    if len(tpl.dims) < 2:
        return InSliceDims(max(1, tile_rows), 0, True)
    (r_ax, rows), (w_ax, width) = tpl.dims[0], tpl.dims[-1]
    lvls = ("cluster", "pe", "slice")
    r_cut = math.prod((c.factor for c in tpl.cuts if c.axis == r_ax and c.level in lvls), start=1)
    w_cut = math.prod((c.factor for c in tpl.cuts if c.axis == w_ax and c.level in lvls), start=1)
    return InSliceDims(
        max(1, math.ceil(min(rows, max(1, tile_rows)) / r_cut)),
        max(1, math.ceil(width / w_cut)),
        w_cut == 1,
    )


def norm_dm_vrf_bytes(tpl: ShapeTemplate, tile_rows: int) -> int:
    dims = norm_in_slice_dims(tpl, tile_rows)
    return 4 * dims.width + 32 * dims.rows if dims.width > 0 else 0


def norm_dm_vrf_fits(tpl: ShapeTemplate, tile_rows: int) -> bool:
    return norm_dm_vrf_bytes(tpl, tile_rows) <= VRF_BANK_BYTES


def uses_partitioned_dm(prog: Program) -> bool:
    return any(
        o.op_type.lower() in ("expert_combine", "moe_combine")
        or str(o.attrs.get("moe_leaf", "")).lower() == "combine"
        for o in prog.all_ops()
    )


def ve_dm_variants(
    is_norm: bool,
    is_quant: bool,
    ot: TensorSpec | None,
    tile_rows: int,
    *,
    has_topo: bool,
    part_dm: bool = False,
) -> Sequence[DmCutVariant]:
    """Return legal DM cut variants for VE/ACT/ADD/NORM enforcing norm B16 VRF capacity."""
    if has_topo or is_quant:
        return (DmCutVariant("", (), -1),)
    out: list[DmCutVariant] = []
    if is_norm:
        base_tpl = ShapeTemplate(Space.DM, "bf16", tuple(ot.axes.items()) if ot else (), (), 512)
        if part_dm and (r_cuts := tuple(row_partition_cuts(ot))):
            if norm_dm_vrf_fits(
                ShapeTemplate(Space.DM, "bf16", base_tpl.dims, r_cuts, 512), tile_rows
            ):
                out.append(DmCutVariant("_row", r_cuts, 0))
        if norm_dm_vrf_fits(base_tpl, tile_rows) and not (part_dm and out):
            out.append(DmCutVariant("", (), -1))
        elif not out and (sp_cuts := tuple(spread_norm_cuts(ot, tile_rows))):
            out.append(DmCutVariant("", sp_cuts, -1))
        if (w256 := tuple(width_256b_cuts(ot))) and not any(v.cuts == w256 for v in out):
            if norm_dm_vrf_fits(
                ShapeTemplate(Space.DM, "bf16", base_tpl.dims, w256, 512), min(tile_rows, 64)
            ):
                out.append(DmCutVariant("_w256", w256, -1))
        return tuple(out)
    if part_dm:
        if r_cuts := tuple(row_partition_cuts(ot)):
            out.append(DmCutVariant("_row", r_cuts, 0))
        w_cuts = tuple(width_partition_cuts(ot))
        if (w256 := tuple(width_256b_cuts(ot))) and w256 != w_cuts:
            out.append(DmCutVariant("_w256", w256, -1))
        if w_cuts:
            out.append(DmCutVariant("_part", w_cuts, -1))
        if out:
            return tuple(out)
    return (DmCutVariant("", (), -1),)


def expand_ve_dm_ios(
    dm_vars: Sequence[DmCutVariant],
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    fb_in: Sequence[ShapeTemplate],
    fb_out: Sequence[ShapeTemplate],
    *,
    out_sp: Space = Space.DM,
) -> Sequence[TaggedIo]:
    out_l: list[TaggedIo] = []
    for dv in dm_vars:
        if dv.cuts:
            ic = tuple(make_cut_tpl(t, Space.DM, dv.cuts, dv.axis_slot) for t in ins)
            oc = tuple(make_cut_tpl(t, out_sp, dv.cuts, dv.axis_slot) for t in outs) or (
                make_cut_tpl(None, out_sp, dv.cuts, dv.axis_slot),
            )
            out_l.append(TaggedIo(dv.suffix, ic, oc))
        else:
            out_l.append(TaggedIo(dv.suffix, fb_in, fb_out))
    return out_l


def resolve_pcie_dm_io(
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    fb_in: Sequence[ShapeTemplate],
    fb_out: Sequence[ShapeTemplate],
    pay: int,
    *,
    hbm: bool,
    has_topo: bool,
) -> PcieDmIo:
    """Build partitioned DM IO (when legal) and return physical DM payload bytes."""
    if hbm:
        return PcieDmIo(fb_in, fb_out, pay)
    ref = (outs[0] if outs else None) or (ins[0] if ins else None)
    dm_c = () if has_topo else (tuple(width_partition_cuts(ref)) or tuple(row_partition_cuts(ref)))
    if dm_c:
        slot = 0 if (ref and len(ref.axes) >= 2 and dm_c[0].axis == next(iter(ref.axes))) else -1
        ic = tuple(make_cut_tpl(t, Space.DM, dm_c, slot) for t in ins)
        oc = tuple(make_cut_tpl(t, Space.DM, dm_c, slot) for t in outs) or (
            make_cut_tpl(None, Space.DM, dm_c, slot),
        )
    else:
        ic, oc = tuple(fb_in), tuple(fb_out)
    return PcieDmIo(ic, oc, dm_physical_bytes(ic[0], pay) if ic else pay)
