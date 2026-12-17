"""Per-shape choice cost pricing over hardware work items, DM liveness, and realizations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from ...cost import Shape, duration
from ...cost.scale import TileScale, scale_item
from ...ir import work
from ...ir.schedule import Each
from ...ir.visa import VisaIr
from ...ir.visa.liveness import DmLive, DmScale
from ...ir.work import Allocation, ComputeUnit, Engine, MemorySpace, scale_count
from ...machine import Compiler, Interval, Machine, MemoryContention
from .assignment import ShapeCost
from .law import ResourceId, ppn_subunits
from .model import Envelope
from .spacetime.tensor_space import TensorRealization, realization_delta

__all__ = ["ChoiceConfig", "ChoiceDomain", "OpContext", "TileMetrics", "price_shape"]


@dataclass(frozen=True, slots=True)
class ChoiceDomain:
    """Loop nest, corner shapes, envelope, and target machine for `build_choices`."""

    tiled: tuple[Each, ...]
    tile_opts: tuple[tuple[int, ...], ...]
    shapes: tuple[Shape, ...]
    envelope: Envelope
    machine: Machine
    has_loop: bool
    count_bounds: Mapping[str, int] = field(default_factory=dict[str, int])
    compiler: Compiler = field(default_factory=Compiler)
    split_axes: frozenset[str] = frozenset()
    lifted_origins: Mapping[str, tuple[Each, int]] = field(
        default_factory=dict[str, tuple[Each, int]]
    )


@dataclass(frozen=True, slots=True)
class ChoiceConfig:
    """Per-choice contention, residency, hoisting, buffering, and compute-unit selection."""

    bus: MemoryContention
    memory: MemorySpace
    hoisted: bool
    buf: int
    unit: ComputeUnit = ComputeUnit.MAIN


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
    """Per-tile rescaled DM, register, trip, layer, and output-size factors for one shape."""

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
    outer_layers: int | None = None
    out_sizes: tuple[int, ...] = ()
    slice_tb: int = 0
    tile: int = 0
    dump_tile: int = 0


def price_shape(
    ctx: OpContext,
    tm: TileMetrics,
    choice_cfg: ChoiceConfig,
    real: TensorRealization | None,
) -> ShapeCost:
    """Prices one `ChoiceConfig` and optional `TensorRealization` at one shape."""
    bus, mem, hoisted, buf, unit = (
        choice_cfg.bus,
        choice_cfg.memory,
        choice_cfg.hoisted,
        choice_cfg.buf,
        choice_cfg.unit,
    )
    dm_b, scratch = DmScale(ctx.ax_keys, tm.dm_scale, ctx.is_inv, tm.raw_tb, tm.tile).footprint(
        ctx.visa, ctx.origin_key, ctx.dm_allocs, mem
    )
    sl_dm, sl_scr = DmScale(ctx.ax_keys, tm.dm_scale, ctx.is_inv, tm.slice_tb, tm.tile).footprint(
        ctx.visa, ctx.origin_key, ctx.dm_allocs, mem, per_slice=True
    )
    if tm.dm_frac < 1.0:
        dm_b = max(1, math.ceil(dm_b * tm.dm_frac)) if dm_b > 0 else 0
        scratch = math.ceil(scratch * tm.dm_frac)
        sl_dm = max(1, math.ceil(sl_dm * tm.dm_frac)) if sl_dm > 0 else 0
        sl_scr = math.ceil(sl_scr * tm.dm_frac)
    n_sl = max(1, ctx.machine.chip.slices)
    if mem is MemorySpace.DM and dm_b > 0:
        sl_dm = max(sl_dm, math.ceil(dm_b / n_sl))
    if scratch > 0:
        sl_scr = max(sl_scr, math.ceil(scratch / n_sl))
    ot = max(0, tm.outer_trips)
    eff_layers = tm.outer_layers if tm.outer_layers is not None else ctx.outer_layers
    trips_eff = (
        0.0
        if ot == 0
        else 1.0 / max(1, eff_layers)
        if (hoisted and ctx.is_carry)
        else float(ot if (hoisted and ctx.is_inv) else ot * max(0, tm.trips))
    )
    w_fac = tm.scale * tm.work_frac * tm.lift
    rc = realization_delta(real, w_fac, bus, ctx.machine)
    rep = real is not None and real.replaces_base
    dpe_sat = ctx.machine.chip.cluster.pe.tu.dpe.fp8_cols
    ts = TileScale(w_fac, tm.dump_tile, tm.tile, ctx.ax_keys)

    def price_item(it: work.Item) -> Interval:
        scaled = scale_item(it, ts, dpe_sat)
        if isinstance(scaled, work.Switch) or (
            isinstance(scaled, work.Sram) and scaled.slice_bytes is not None
        ):
            scaled = replace(scaled, unit=unit)
        return duration(scaled, bus, ctx.machine, ctx.compiler)

    base = (
        Interval.ZERO
        if rep or w_fac <= 0.0
        else sum((price_item(it) for it in ctx.items), Interval.ZERO) * tm.group_scale
    )
    total = base + rc.duration
    if mem is MemorySpace.HBM and ctx.has_dm and tm.tb > 0:
        spill = work.Hbm(ctx.name, tm.tb, 256, work.HbmDirection.WRITE, Engine.TDMA)
        total = total + duration(spill, bus, ctx.machine, ctx.compiler)
    uses_hbm = (
        (False if rep else ctx.has_hbm)
        or rc.uses_hbm
        or (mem is MemorySpace.HBM and ctx.has_dm and tm.tb > 0)
    )
    uses_sw = (False if rep else ctx.has_sw) or rc.uses_switch
    uses_ve = (
        any(isinstance(it, work.Ve) for tp in real.transfers for it in tp.items)
        if rep and real is not None else any(isinstance(it, work.Ve) for it in ctx.items)
    )  # fmt: skip
    uses_dpe = False if rep else ctx.has_dpe
    uncont = bus == MemoryContention.UNCONTENDED
    dm_p = (
        (3 if uncont else 1)
        if (ctx.has_dpe and not ctx.has_hbm)
        else int(uses_hbm and ctx.engine == ResourceId.TDMA)
    )
    ppn_bytes, ppn_units = ctx.compiler.ppn_bytes(ctx.machine), ctx.compiler.dm_ppn_subunits
    lives = tuple(p for lv in ctx.visa.dm_lives if (p := lv.for_origin(ctx.origin_key)) is not None)
    eff_scale = 1.0 if ctx.is_inv else tm.dm_scale

    def to_ppn(sz: int) -> int:
        if tm.dm_frac < 1.0 and sz > 0:
            sz = max(1, math.ceil(sz * tm.dm_frac))
        return ppn_subunits(sz, ppn_bytes, ppn_units)

    def is_escaping(lv: DmLive) -> bool:
        return any(uo != ctx.origin_key and uo != ctx.visa.function for uo in lv.use_origins)

    out_lives = tuple(lv for lv in lives if is_escaping(lv))
    scr_lives = tuple(lv for lv in lives if not is_escaping(lv))
    layout_out_ppn = (
        sum(ppn_subunits(sz, ppn_bytes, ppn_units) for sz in tm.out_sizes if sz > 0)
        if tm.out_sizes
        else ppn_subunits(dm_b, ppn_bytes, ppn_units)
    )
    ax_sz = ctx.visa.origin_axes.get(ctx.origin_key)
    tgt = (tm.tile, ax_sz) if (tm.tile > 0 and ax_sz) else None
    live_out_ppn = DmLive.sweep_peak(
        out_lives, scale=eff_scale, scale_axes=ctx.ax_keys, transform=to_ppn, target=tgt
    )
    slice_page = ctx.machine.chip.cluster.pe.sram.page
    slice_out_ppn = ppn_subunits(sl_dm, slice_page, ppn_units) if sl_dm > 0 else 0
    single_ppn = max(layout_out_ppn, live_out_ppn, slice_out_ppn) if mem is MemorySpace.DM else 0
    has_obs = ctx.origin_key in ctx.visa.origin_peak_ppns
    obs_peak = (
        scale_count(
            ctx.visa.origin_peak_ppns[ctx.origin_key],
            1.0 if ctx.is_inv else max(1.0, tm.dm_scale),
        )
        if has_obs
        else 0
    )
    if lives:
        peak_all = DmLive.sweep_peak(
            lives, scale=eff_scale, scale_axes=ctx.ax_keys, transform=to_ppn, target=tgt
        )
        peak_scr = DmLive.sweep_peak(
            scr_lives, scale=eff_scale, scale_axes=ctx.ax_keys, transform=to_ppn, target=tgt
        )
        live_scr = max(peak_scr, peak_all - single_ppn) if mem is MemorySpace.DM else peak_all
        scratch_ppn = max(live_scr, max(0, obs_peak - single_ppn)) if has_obs else live_scr
    elif has_obs:
        scratch_ppn = max(0, obs_peak - single_ppn)
    else:
        scratch_ppn = ppn_subunits(scratch, ppn_bytes, ppn_units)
    if sl_scr > 0:
        scratch_ppn = max(scratch_ppn, ppn_subunits(sl_scr, slice_page, ppn_units))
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
        int(uses_ve),
        int(uses_dpe),
        (sl_dm * buf) if mem is MemorySpace.DM else 0,
        sl_scr,
    )
