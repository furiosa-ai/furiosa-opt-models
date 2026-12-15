"""Per-shape choice cost pricing over hardware work items, DM liveness, and realizations."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from ...cost import duration
from ...ir import work
from ...ir.schedule import layout as ly
from ...ir.visa import VisaIr
from ...ir.visa.liveness import DmScale
from ...ir.work import Allocation, Engine, MemorySpace, scale_count
from ...machine import Compiler, Interval, Machine, MemoryContention
from ...structures.interval import DemandSpan, peak_load
from . import law, loops, tiling
from .assignment import ShapeCost
from .law import ResourceId, ppn_subunits
from .loops import RunSite
from .model import Parameters
from .spacetime.tensor_space import TensorRealization, realization_delta

__all__ = ["OpContext", "TileMetrics", "dm_sizes", "price_shape", "static_dm_laws"]


@dataclass(frozen=True, slots=True)
class OpContext:
    """Static per-operation hardware attributes shared across choice variants."""

    name: str
    origin_key: str
    items: tuple[work.Item, ...]
    dm_allocs: tuple[Allocation, ...]
    ax_keys: frozenset[str]
    has_hbm: bool
    has_dpe: bool
    has_sw: bool
    is_dma: bool
    has_dm: bool
    is_inv: bool
    is_carry: bool
    outer_layers: int
    engine: ResourceId | None
    visa: VisaIr
    machine: Machine
    compiler: Compiler


@dataclass(frozen=True, slots=True)
class TileMetrics:
    """Per-tile rescaled DM, register, trip, and split factors for one shape index."""

    raw_tb: int
    tb: int
    work_frac: float
    dm_frac: float
    outer_trips: int
    trips: int
    lift: int
    trf: int
    vrf: int
    scale: float
    dm_scale: float
    group_scale: float
    tile: int = 0
    slice_dm: int = 0


def dm_sizes(
    tensors: tuple[ly.Tensor | None, ly.Tensor | None],
    ext: Mapping[str, int],
    scale: float,
    fallback: int,
    step: tiling.TileStep | None = None,
) -> tuple[int, int]:
    """Computes `(per_chip_bytes, per_slice_bytes)` for a tensor and optional companion scales."""
    main, extra = tensors
    chip_b = loops.scaled_dm(main, ext, scale, fallback, step)
    if isinstance(extra, ly.DmTensor):
        chip_b += loops.scaled_dm(extra, ext, scale, 0, step)
    slice_b = 0
    for tensor in (main, extra):
        if isinstance(tensor, ly.DmTensor) and (
            tensor.cluster.allocated(ext) * tensor.slice.allocated(ext) > 1
        ):
            slice_b += tiling.reg_bytes(tensor, ext, step)
    return chip_b, slice_b


def static_dm_laws(
    params: Parameters,
    sites: Sequence[RunSite],
    compiler: Compiler,
    shape_idx: int,
) -> Iterator[law.Capacity]:
    """Yields static DM and per-slice SRAM laws for hoisted groups and single-op peaks."""
    chs, machine = params.choices, params.machine
    dm_lim, slice_lim = compiler.dm_limit(machine), compiler.slice_dm_limit(machine)
    for tid in sorted({st.tiled_id for st in sites if st.tiled_id is not None}):
        members = tuple(i for i, st in enumerate(sites) if st.tiled_id == tid)
        hoist_dm = tuple(
            law.Demand(None, (), ch.costs[shape_idx].out_dm, int(ch.id), False, i)
            for i in members
            for ch in chs[i]
            if ch.hoisted and ch.memory is MemorySpace.DM and ch.costs[shape_idx].out_dm > 0
        )
        if hoist_dm:
            yield law.Capacity(
                f"cap_hdm_t{tid}_s{shape_idx}", ResourceId.DM, shape_idx, dm_lim, hoist_dm
            )
        hoist_sl = tuple(
            law.Demand(None, (), ch.costs[shape_idx].slice_dm, int(ch.id), False, i)
            for i in members
            for ch in chs[i]
            if ch.hoisted and ch.memory is MemorySpace.DM and ch.costs[shape_idx].slice_dm > 0
        )
        if hoist_sl:
            yield law.Capacity(
                f"cap_hsl_t{tid}_s{shape_idx}", ResourceId.DM, shape_idx, slice_lim, hoist_sl
            )
    for i, row in enumerate(chs):
        over_dm = tuple(
            law.Demand(
                None, (), ch.costs[shape_idx].out_dm + ch.costs[shape_idx].scratch_dm,
                int(ch.id), False, i,
            )
            for ch in row
            if ch.costs[shape_idx].out_dm + ch.costs[shape_idx].scratch_dm > dm_lim
        )  # fmt: skip
        if over_dm:
            yield law.Capacity(
                f"cap_pdm_o{i}_s{shape_idx}", ResourceId.DM, shape_idx, dm_lim, over_dm
            )
        over_sl = tuple(
            law.Demand(None, (), ch.costs[shape_idx].slice_dm, int(ch.id), False, i)
            for ch in row
            if ch.memory is MemorySpace.DM and ch.costs[shape_idx].slice_dm > slice_lim
        )
        if over_sl:
            yield law.Capacity(
                f"cap_psl_o{i}_s{shape_idx}", ResourceId.DM, shape_idx, slice_lim, over_sl
            )


def price_shape(
    ctx: OpContext,
    tm: TileMetrics,
    choice_cfg: tuple[MemoryContention, MemorySpace, bool, int],
    real: TensorRealization | None,
) -> ShapeCost:
    """Prices one `(bus, memory, hoisted, buf, realization)` option at one shape."""
    bus, mem, hoisted, buf = choice_cfg
    dm_b, scratch = DmScale(ctx.ax_keys, tm.dm_scale, ctx.is_inv, tm.raw_tb, tm.tile).footprint(
        ctx.visa, ctx.origin_key, ctx.dm_allocs, mem
    )
    if tm.dm_frac < 1.0:
        dm_b = max(1, math.ceil(dm_b * tm.dm_frac)) if dm_b > 0 else 0
        scratch = math.ceil(scratch * tm.dm_frac)
    ot = max(1, tm.outer_trips)
    trips_eff = (
        1.0 / max(1, ctx.outer_layers)
        if (hoisted and ctx.is_carry)
        else float(ot if (hoisted and ctx.is_inv) else max(1, ot * tm.trips))
    )
    w_fac = tm.scale * tm.work_frac * tm.lift
    rc = realization_delta(real, w_fac, bus, ctx.machine)
    rep = real is not None and real.replaces_base
    base = (
        Interval.ZERO
        if rep
        else sum((duration(it.scale(w_fac), bus, ctx.machine) for it in ctx.items), Interval.ZERO)
        * tm.group_scale
    )
    total = base + rc.duration
    if mem is MemorySpace.HBM and ctx.has_dm and tm.tb > 0:
        spill = work.Hbm(ctx.name, tm.tb, 256, work.HbmDirection.WRITE, Engine.TDMA)
        total = total + duration(spill, bus, ctx.machine)
    uses_hbm = (
        (False if rep else ctx.has_hbm)
        or rc.uses_hbm
        or (mem is MemorySpace.HBM and ctx.has_dm and tm.tb > 0)
    )
    uses_sw = (False if rep else ctx.has_sw) or rc.uses_switch
    uncont = bus == MemoryContention.UNCONTENDED
    dm_p = (
        (3 if uncont else 1)
        if (ctx.has_dpe and not ctx.has_hbm)
        else int(uses_hbm and ctx.engine == ResourceId.TDMA)
    )
    ppn_bytes, ppn_units = ctx.compiler.dm_ppn_bytes, ctx.compiler.dm_ppn_subunits
    single_ppn = ppn_subunits(dm_b, ppn_bytes, ppn_units) if mem is MemorySpace.DM else 0
    if ctx.origin_key in ctx.visa.origin_peak_ppns:
        peak_ppn = scale_count(
            ctx.visa.origin_peak_ppns[ctx.origin_key], 1.0 if ctx.is_inv else tm.dm_scale
        )
        if tm.dm_frac < 1.0 and peak_ppn > 0:
            peak_ppn = max(1, math.ceil(peak_ppn * tm.dm_frac))
        scratch_ppn = max(0, peak_ppn - single_ppn)
    elif lives := tuple(lv for lv in ctx.visa.dm_lives if lv.origin == ctx.origin_key):
        live_spans = (
            DemandSpan(
                lv.def_stmt,
                lv.last_use_stmt + 1,
                ppn_subunits(
                    lv.scaled_size(tm.dm_scale, ctx.ax_keys, tm.tile), ppn_bytes, ppn_units
                ),
            )
            for lv in lives
        )
        peak_ppn = peak_load(live_spans)
        if tm.dm_frac < 1.0 and peak_ppn > 0:
            peak_ppn = max(1, math.ceil(peak_ppn * tm.dm_frac))
        scratch_ppn = max(0, peak_ppn - single_ppn)
    else:
        scratch_ppn = ppn_subunits(scratch, ppn_bytes, ppn_units)
    return ShapeCost(
        total * trips_eff,
        (dm_b * buf) if mem is MemorySpace.DM else 0,
        scratch,
        max(tm.trf, rc.trf_bytes) * buf,
        tm.vrf * buf,
        (2 if uncont else 1) if uses_hbm else 0,
        int((False if rep else ctx.is_dma) or rc.uses_dma or uses_hbm),
        dm_p,
        int(uses_sw),
        single_ppn * buf,
        scratch_ppn,
        (tm.slice_dm * buf) if mem is MemorySpace.DM else 0,
    )
