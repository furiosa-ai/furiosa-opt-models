"""Normalized choice-space builder precomputing durations and footprints onto each `Choice`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ...cost import Shape, duration
from ...ir import work
from ...ir.schedule import Access, Each
from ...ir.schedule import layout as ly
from ...ir.schedule import method as sm
from ...ir.visa import VisaIr
from ...ir.visa.liveness import DmScale
from ...ir.work import Engine, MemorySpace
from ...machine import Interval, Machine, MemoryContention
from . import loops, tiling
from .assignment import Choice, ChoiceId, ShapeCost
from .law import ResourceId
from .loops import HoistKind, RunSite
from .model import Envelope, Operation
from .spacetime.plans import split_scales
from .spacetime.tensor_space import TensorRealization, contraction_realizations, realization_delta

__all__ = ["ChoiceDomain", "build_choices"]

DMA_RESOURCES: dict[Engine, ResourceId] = {
    Engine.TDMA: ResourceId.TDMA, Engine.PDMA: ResourceId.PDMA, Engine.PCIE: ResourceId.PCIE,
}  # fmt: skip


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
    dm_limit: int = 0
    split_axes: frozenset[str] = frozenset()
    lifted_origins: Mapping[str, tuple[Each, int]] = field(
        default_factory=dict[str, tuple[Each, int]]
    )


def build_choices(
    sites: Sequence[RunSite],
    operations: tuple[Operation, ...],
    visa: VisaIr,
    layouts: Mapping[str, ly.Tensor],
    domain: ChoiceDomain,
) -> tuple[tuple[Choice, ...], ...]:
    """Builds normalized per-operation `Choice`s carrying precomputed per-shape costs."""
    indirect = frozenset(
        int(use.tensor) for op in operations for use in op.inputs if use.access == Access.INDIRECT
    )
    dm_allocs = visa.group_allocs(MemorySpace.DM)
    trf_allocs, vrf_allocs = visa.group_allocs(MemorySpace.TRF), visa.group_allocs(MemorySpace.VRF)
    ext_list, cb = tuple(dict(sh.axes) for sh in domain.shapes), domain.count_bounds
    n_tiled, n_sh = len(domain.tiled), len(domain.shapes)

    def for_op(site: RunSite, op: Operation, is_indirect: bool) -> tuple[Choice, ...]:
        run = site.run
        items = visa.by_origin(op.named) or visa.by_origin(run.bind)
        layout, dma_only = layouts.get(run.output), site.is_dma
        has_hbm = any(isinstance(it, work.Hbm) for it in items)
        has_dpe = any(isinstance(it, work.Dpe) for it in items)
        fb_eng = (
            ResourceId.PCIE if isinstance(run.method, sm.PdmaMethod)
            else ResourceId.TDMA if sm.is_dma_method(run.method)
            else None
        )  # fmt: skip
        is_dma = fb_eng is not None or any(
            isinstance(it, work.Hbm | work.Switch | work.Link)
            or (isinstance(it, work.Sram) and it.slice_bytes is None)
            for it in items
        )
        pure_io = bool(items) and all(isinstance(it, work.Hbm | work.Link) for it in items)
        has_orig = op.named in visa.origin_peak_dm or op.named in visa.origin_output_dm
        origin_key = op.named if has_orig else run.bind
        dm_ok = not is_indirect and visa.origin_output_dm.get(origin_key, 0) > 0
        io_mem = MemorySpace.DM if dm_ok else MemorySpace.HBM
        mems = (
            layout.legal_memories(dma_only=dma_only, indirect=is_indirect, pure_io=pure_io)
            if layout is not None
            else (io_mem,) if (dma_only or is_indirect or pure_io)
            else (MemorySpace.DM, MemorySpace.HBM)
        )  # fmt: skip
        has_dm = MemorySpace.DM in mems
        contend = has_hbm or has_dpe or dma_only or MemorySpace.HBM in mems
        buses = (
            (MemoryContention.UNCONTENDED, MemoryContention.CONTENDED)
            if contend
            else (MemoryContention.UNCONTENDED,)
        )
        each = domain.tiled[site.tiled_id] if site.tiled_id is not None else None
        tiles = domain.tile_opts[site.tiled_id] if site.tiled_id is not None else (1,)
        base_tile = each.tile if each is not None and each.tile else 1
        max_ext = loops.max_extent(each, domain.envelope, n_tiled, cb) if each else 1
        is_inv = site.hoist_kind == HoistKind.INVARIANT
        is_carry = site.hoist_kind in (HoistKind.CARRY_IN, HoistKind.CARRY_OUT)
        dm_al = dm_allocs.get(op.named) or dm_allocs.get(run.bind) or ()
        trf_al = trf_allocs.get(op.named) or trf_allocs.get(run.bind) or ()
        vrf_al = vrf_allocs.get(op.named) or vrf_allocs.get(run.bind) or ()
        fallback_dm = max((a.live for a in dm_al), default=0)
        ax_keys = frozenset({each.axis.lower(), each.count.lower()}) if each else frozenset[str]()
        code_size = len(items) * domain.machine.chip.cluster.pe.instruction_size
        uses_dma_eng = (
            fb_eng is not None or (run.tu is None and run.exec_method is None)
            or any(isinstance(it, work.Hbm | work.Link) for it in items)
        )  # fmt: skip
        eng = (
            next((DMA_RESOURCES[it.engine] for it in items if it.engine in DMA_RESOURCES), fb_eng)
            if len(op.legal_units) == 1 and uses_dma_eng else None
        )  # fmt: skip
        trf_t = layout if isinstance(layout, ly.TrfTensor) else None
        vrf_t = layout if isinstance(layout, ly.VrfTensor) else None
        trf_live, vrf_live = trf_t is not None, vrf_t is not None
        trf_max = max((a.live for a in trf_al), default=0)
        vrf_max = max((a.live for a in vrf_al), default=0)
        trf_by_s = tuple(max(trf_t.slice_size(e) if trf_t else 0, trf_max) for e in ext_list)
        vrf_by_s = tuple(max(vrf_t.slice_size(e) if vrf_t else 0, vrf_max) for e in ext_list)
        outer_by_s = tiling.outer_trips(site.enclosing, each, ext_list, n_tiled, cb)
        lifted = domain.lifted_origins.get(run.named) if site.tiled_id is None else None
        lift_by_s = tuple(
            loops.trips_for(lifted[0], ext, lifted[0].tile or 1, lifted[1], cb)
            if lifted else 1 for ext in ext_list
        )  # fmt: skip
        real_opts: tuple[tuple[TensorRealization, ...] | None, ...] = contraction_realizations(
            run, layouts, ext_list, domain.machine, has_dpe
        ) or (None,)
        real_s: tuple[TensorRealization, ...] | None = None

        def shape_cost(
            bus: MemoryContention, mem: MemorySpace, hoisted: bool, s: int, buf: int = 1
        ) -> ShapeCost:
            raw_tb, tb, (wf, df) = raw_tb_by_s[s], tb_by_s[s], sp_by_s[s]
            dm_b, scratch = DmScale(ax_keys, scale, is_inv, raw_tb).footprint(
                visa, origin_key, dm_al, mem
            )
            if df < 1.0:
                dm_b = max(1, math.ceil(dm_b * df)) if dm_b > 0 else 0
                scratch = math.ceil(scratch * df)
            ot = max(1, outer_by_s[s])
            trips_eff = (
                1.0 / max(1, site.outer_layers) if (hoisted and is_carry)
                else float(ot if (hoisted and is_inv) else max(1, ot * trips_by_s[s]))
            )  # fmt: skip
            w_fac = scale * wf * lift_by_s[s]
            base = sum(
                (duration(item.scale(w_fac), bus, domain.machine) for item in items), Interval.ZERO
            ) * group_scale  # fmt: skip
            r_cur = real_s[s] if real_s is not None else None
            r_dur, r_hbm, r_dma, r_trf = realization_delta(r_cur, w_fac, bus, domain.machine)
            total = base + r_dur
            if mem is MemorySpace.HBM and has_dm and tb > 0:
                spill = work.Hbm(op.named, tb, 256, work.HbmDirection.WRITE, Engine.TDMA)
                total = total + duration(spill, bus, domain.machine)
            uses_hbm = has_hbm or r_hbm or (mem is MemorySpace.HBM and has_dm and tb > 0)
            uncont = bus == MemoryContention.UNCONTENDED
            dm_p = (
                (3 if uncont else 1)
                if (has_dpe and not has_hbm)
                else int(uses_hbm and eng == ResourceId.TDMA)
            )
            return ShapeCost(
                total * trips_eff, (dm_b * buf) if mem is MemorySpace.DM else 0, scratch,
                max(trf_by_s[s], r_trf) * buf, vrf_by_s[s] * buf,
                (2 if uncont else 1) if uses_hbm else 0, int(is_dma or r_dma or uses_hbm), dm_p,
            )  # fmt: skip

        pe = domain.machine.chip.cluster.pe
        sram, narrow = pe.sram, pe.tu.te.narrow_rows
        axis_dep = each is not None and not is_inv and each.axis in {ax for ax, _ in run.axes}
        dm_lim = domain.dm_limit or domain.machine.chip.dm
        reg_db_ok = all(
            2 * t <= sram.trf and 2 * v <= sram.vrf for t, v in zip(trf_by_s, vrf_by_s, strict=True)
        )
        in_e = site.enclosing[-1] if site.enclosing else None
        cnt_b = cb.get(in_e.count) if in_e and in_e.tile is None else None
        trf_ok = (not trf_live and trf_max == 0) or bool(cnt_b and cnt_b >= 2 and cnt_b % 2 == 0)
        built: list[Choice] = []
        for tile in tiles:
            trips_by_s = tuple(
                loops.trips_for(each, ext, tile, n_tiled, cb) if each else 1 for ext in ext_list
            )
            one_trip = each is None or all(t == 1 for t in trips_by_s)
            carry_ok = all(
                loops.max_extent(e, domain.envelope, n_tiled, cb) <= (tile if e is each else e.tile)
                for e in site.enclosing if e.tile is not None and e.tile > 0
            )  # fmt: skip
            can_hoist = (is_inv and max_ext > tile) or (is_carry and carry_ok)
            hoist_opts = (False, True) if can_hoist else (False,)
            scale = loops.tile_scale(base_tile, tile, is_inv, narrow)
            tmap = {each.axis: tile} if each is not None else {}
            sp_by_s = tuple(
                split_scales(run, site.enclosing, domain.split_axes, tmap, {**cb, **ext})
                for ext in ext_list
            )
            raw_tb_by_s = tuple(
                loops.scaled_dm(layout, ext, scale, fallback_dm) for ext in ext_list
            )
            tb_by_s = tuple(
                max(1, math.ceil(raw * sp[1])) if raw > 0 and sp[1] < 1.0 else raw
                for raw, sp in zip(raw_tb_by_s, sp_by_s, strict=True)
            )
            dm_db_ok = all(2 * tb <= dm_lim for tb in tb_by_s)
            no_sub = narrow not in tiles and tile > narrow and max_ext <= narrow
            groups = (narrow, 0) if (axis_dep and no_sub) else (0,)
            tile_grps = max(1, (max(narrow, tile) + narrow - 1) // narrow)
            db_base = op.inner_shift and trf_ok and reg_db_ok
            for grp in groups:
                group_scale = 1.0 / tile_grps if grp > 0 else 1.0
                for hoisted in hoist_opts:
                    can_sh = loops.can_outer_shift(site, one_trip, hoisted, op.inner_shift)
                    outer_smax = int(domain.has_loop and can_sh)
                    for unit in op.legal_units:
                        for mem in mems:
                            db_ok = db_base and (mem is not MemorySpace.DM or dm_db_ok)
                            variants = ((0, 1), (1, 2)) if db_ok else ((outer_smax, 1),)
                            for bus in buses:
                                if (
                                    bus == MemoryContention.CONTENDED and mem is not MemorySpace.HBM
                                    and not (has_hbm or has_dpe or dma_only)
                                ):  # fmt: skip
                                    continue
                                for smax, buf in variants:
                                    for real_s in real_opts:
                                        costs = tuple(
                                            shape_cost(bus, mem, hoisted, s, buf)
                                            for s in range(n_sh)
                                        )
                                        built.append(Choice(
                                            ChoiceId(len(built)), unit, bus, mem, tile, hoisted,
                                            smax, costs, code_size, eng, trf_live, vrf_live, grp,
                                            real_s[-1] if real_s is not None else None,
                                        ))  # fmt: skip
        return tuple(built)

    return tuple(
        for_op(sites[i], op, int(op.output) in indirect) for i, op in enumerate(operations)
    )
