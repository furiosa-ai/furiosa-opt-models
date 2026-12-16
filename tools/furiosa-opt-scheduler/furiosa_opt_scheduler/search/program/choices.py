"""Normalized choice-space builder precomputing durations and footprints onto each `Choice`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from ...ir import work
from ...ir.schedule import Access
from ...ir.schedule import layout as ly
from ...ir.schedule import method as sm
from ...ir.visa import VisaIr
from ...machine import MemoryContention
from ..space import dominance, ops
from . import loops, tiling
from .assignment import Choice, ChoiceId
from .law import ResourceId
from .model import Operation
from .pricing import ChoiceConfig, ChoiceDomain, OpContext, TileMetrics, price_shape
from .spacetime import op_realizations
from .spacetime.plans import split_scales

__all__ = ["ChoiceDomain", "build_choices"]

DMA_RESOURCES: dict[work.Engine, ResourceId] = {
    work.Engine.TDMA: ResourceId.TDMA, work.Engine.PDMA: ResourceId.PDMA,
    work.Engine.PCIE: ResourceId.PCIE,
}  # fmt: skip


def build_choices(
    sites: Sequence[loops.RunSite], operations: tuple[Operation, ...], visa: VisaIr,
    layouts: Mapping[str, ly.Tensor], domain: ChoiceDomain,
) -> tuple[tuple[Choice, ...], ...]:  # fmt: skip
    """Builds normalized Pareto-tightened per-operation `Choice`s with per-shape costs."""
    indirect = frozenset(
        int(use.tensor) for op in operations for use in op.inputs if use.access == Access.INDIRECT
    )
    ga, ms = visa.group_allocs, work.MemorySpace
    dm_allocs, trf_allocs, vrf_allocs = ga(ms.DM), ga(ms.TRF), ga(ms.VRF)
    ext_list, cb = tuple(dict(sh.axes) for sh in domain.shapes), domain.count_bounds
    n_tiled, n_sh, pe = len(domain.tiled), len(domain.shapes), domain.machine.chip.cluster.pe
    sram, narrow, comp = pe.sram, pe.tu.te.narrow_rows, domain.compiler
    dm_lim, sl_lim = comp.dm_limit(domain.machine), comp.slice_dm_limit(domain.machine)

    def for_op(site: loops.RunSite, op: Operation, is_indirect: bool) -> tuple[Choice, ...]:
        run = site.run
        in_outer = any(e.tile is None for e in site.enclosing)
        items = visa.items_for(op.named, normalize_outer=in_outer) or visa.items_for(
            run.bind, normalize_outer=in_outer
        )
        layout, dma_only = layouts.get(run.output), site.is_dma
        has_hbm = any(isinstance(it, work.Hbm) for it in items)
        has_dpe = any(isinstance(it, work.Dpe) for it in items)
        has_sw = any(
            isinstance(x, work.Switch) or (isinstance(x, work.Ve) and x.inter_slice) for x in items
        )
        fb_eng = (
            ResourceId.PCIE if isinstance(run.method, sm.PdmaMethod)
            else ResourceId.TDMA if sm.is_dma_method(run.method) else None
        )  # fmt: skip
        is_dma = fb_eng is not None or any(
            isinstance(x, work.Hbm | work.Switch | work.Link)
            or (isinstance(x, work.Sram) and x.slice_bytes is None) for x in items
        )  # fmt: skip
        pure_io = bool(items) and all(isinstance(it, work.Hbm | work.Link) for it in items)
        has_orig = (
            op.named in visa.origin_peak_dm or op.named in visa.origin_output_dm
            or op.named in visa.origin_peak_ppns or op.named in visa.origin_peak_trf
            or op.named in visa.origin_peak_vrf or any(v.origin == op.named for v in visa.dm_lives)
        )  # fmt: skip
        origin_key = op.named if has_orig else run.bind
        out_dm = visa.origin_output_dm.get(origin_key, 0)
        io_mem = ms.DM if not is_indirect and out_dm > 0 else ms.HBM
        mems = (
            layout.legal_memories(dma_only=dma_only, indirect=is_indirect, pure_io=pure_io)
            if layout is not None
            else (io_mem,) if (dma_only or is_indirect or pure_io) else (ms.DM, ms.HBM)
        )  # fmt: skip
        has_dm = ms.DM in mems
        contend = has_hbm or has_dpe or dma_only or ms.HBM in mems
        buses = (
            (MemoryContention.UNCONTENDED, MemoryContention.CONTENDED) if contend
            else (MemoryContention.UNCONTENDED,)
        )  # fmt: skip
        each = domain.tiled[site.tiled_id] if site.tiled_id is not None else None
        tiles = domain.tile_opts[site.tiled_id] if site.tiled_id is not None else (1,)
        base_tile = each.tile if each is not None and each.tile else 1
        max_ext = loops.max_extent(each, domain.envelope, n_tiled, cb) if each else 1
        is_inv = site.hoist_kind == loops.HoistKind.INVARIANT
        is_carry = site.hoist_kind in (loops.HoistKind.CARRY_IN, loops.HoistKind.CARRY_OUT)
        scale_inv = is_inv or loops.is_axis_invariant(run, each, layout)
        dm_al = dm_allocs.get(op.named) or dm_allocs.get(run.bind) or ()
        trf_al = trf_allocs.get(op.named) or trf_allocs.get(run.bind) or ()
        vrf_al = vrf_allocs.get(op.named) or vrf_allocs.get(run.bind) or ()
        fb_dm = max((a.live for a in dm_al), default=0)
        fb_sl = max((a.slice_allocated for a in dm_al), default=0)
        ax_keys = frozenset({each.axis.lower(), each.count.lower()}) if each else frozenset[str]()
        uses_dma_eng = (
            fb_eng is not None or (run.tu is None and run.exec_method is None)
            or any(isinstance(it, work.Hbm | work.Link) for it in items)
        )  # fmt: skip
        eng = (
            next((DMA_RESOURCES[it.engine] for it in items if it.engine in DMA_RESOURCES), fb_eng)
            if len(op.legal_units) == 1 and uses_dma_eng else None
        )  # fmt: skip
        outs = tuple(
            layouts[n] for n in dict.fromkeys(
                nm for out in run.all_outputs() for nm in (out, f"{out}_scales") if nm in layouts
            )
        )  # fmt: skip
        trf_outs = tuple(t for t in outs if isinstance(t, ly.TrfTensor))
        vrf_outs = tuple(t for t in outs if isinstance(t, ly.VrfTensor))
        dm_outs = tuple(t for t in outs if isinstance(t, ly.DmTensor))
        trf_live, vrf_live = bool(trf_outs), bool(vrf_outs)
        s_trf = max((a.slice_allocated or a.live for a in trf_al), default=0)
        s_vrf = max((a.slice_allocated or a.live for a in vrf_al), default=0)
        trf_max = max(visa.origin_peak_trf.get(origin_key, 0), s_trf)
        vrf_max = max(visa.origin_peak_vrf.get(origin_key, 0), s_vrf)
        sub_t = (
            math.prod(
                cb.get(e.count, cb.get(e.axis, 1))
                for e in site.enclosing[site.enclosing.index(each) + 1 :]
            )
            if each is not None and each in site.enclosing else 1
        )  # fmt: skip
        dump_t = (visa.tile_of(op.named) or visa.tile_of(run.bind)) if each is not None else None
        work_base = tiling.work_base_tile(base_tile, dump_t, layout, sub_t)
        outer_by_s = tiling.outer_trips(site.enclosing, each, ext_list, n_tiled, cb)
        oe = site.enclosing[0] if site.enclosing and site.enclosing[0].tile is None else None
        layers_by_s = tuple(
            max(1, e.get(oe.axis, e.get(oe.count, site.outer_layers))) if oe else site.outer_layers
            for e in ext_list
        )
        lifted = domain.lifted_origins.get(run.named) if site.tiled_id is None else None
        lift_by_s = tuple(
            loops.trips_for(lifted[0], e, lifted[0].tile or 1, lifted[1], cb) if lifted else 1
            for e in ext_list
        )
        real_opts = op_realizations(run, layouts, ext_list, domain.machine, items)
        ctx = OpContext(
            op.named, origin_key, items, dm_al, ax_keys, has_hbm, has_dpe, has_sw, is_dma,
            has_dm, scale_inv, is_carry, site.outer_layers, eng, visa, domain.machine, comp,
        )  # fmt: skip
        axis_dep = each is not None and not scale_inv and each.axis in {ax for ax, _ in run.axes}
        in_e = site.enclosing[-1] if site.enclosing else None
        cnt_b = cb.get(in_e.count) if in_e and in_e.tile is None else None
        trf_ok = (not trf_live and trf_max == 0) or bool(cnt_b and cnt_b >= 2 and cnt_b % 2 == 0)
        built: list[Choice] = []
        inv_ax = tiling.invariant_axes(layouts, ax_keys)
        for tile in tiles:
            step = tiling.TileStep(each.axis, base_tile, tile) if each is not None else None
            rb = tiling.reg_bytes
            v_sc = 1.0 if (scale_inv or work_base <= 0) else tile / work_base
            vrf_scr = tiling.scaled_vrf(vrf_al, vrf_max, v_sc, ax_keys, inv_ax)
            trf_by_s = tuple(max(sum(rb(t, e, step) for t in trf_outs), trf_max) for e in ext_list)
            vrf_by_s = tuple(max(sum(rb(t, e, step) for t in vrf_outs), vrf_scr) for e in ext_list)
            reg_db_ok = all(
                2 * t <= sram.trf and 2 * v <= sram.vrf_usable
                for t, v in zip(trf_by_s, vrf_by_s, strict=True)
            )
            trips_by_s = tuple(
                loops.trips_for(each, e, tile, n_tiled, cb) if each else 1 for e in ext_list
            )
            one_trip = each is None or all(t <= 1 for t in trips_by_s)
            carry_ok = all(
                loops.max_extent(e, domain.envelope, n_tiled, cb) <= (tile if e is each else e.tile)
                for e in site.enclosing if e.tile is not None and e.tile > 0
            )  # fmt: skip
            can_h = (is_inv and max_ext > tile) or (is_carry and carry_ok)
            hoist_opts = (False, True) if can_h else (False,)
            scale = loops.tile_scale(work_base, tile, scale_inv, narrow)
            dm_scale = 1.0 if (scale_inv or (step and step.keeps_weight(layout))) else scale
            tmap = {each.axis: tile} if each is not None else {}
            sp_by_s = tuple(
                split_scales(run, site.enclosing, domain.split_axes, tmap, {**cb, **e})
                for e in ext_list
            )
            raw_tb_by_s = tuple(loops.scaled_dm(layout, e, dm_scale, fb_dm, step) for e in ext_list)
            tb_by_s = tuple(
                max(1, math.ceil(r * s[1])) if r > 0 and s[1] < 1.0 else r
                for r, s in zip(raw_tb_by_s, sp_by_s, strict=True)
            )
            outs_by_s = tuple(
                tuple(
                    max(1, math.ceil(sz * sp[1])) if sz > 0 and sp[1] < 1.0 else sz
                    for t in dm_outs if (sz := loops.scaled_dm(t, ext, dm_scale, 0, step)) > 0
                ) for ext, sp in zip(ext_list, sp_by_s, strict=True)
            )  # fmt: skip
            sl_tb_by_s = tuple(
                sum(tiling.scaled_slice_dm(t, e, dm_scale, 0, step) for t in dm_outs)
                if dm_outs else tiling.scaled_slice_dm(layout, e, dm_scale, fb_sl, step)
                for e in ext_list
            )  # fmt: skip
            dm_db_ok = all(
                2 * t <= dm_lim and 2 * (math.ceil(sl * sp[1]) if sp[1] < 1.0 else sl) <= sl_lim
                for t, sl, sp in zip(tb_by_s, sl_tb_by_s, sp_by_s, strict=True)
            )
            can_g = axis_dep and narrow not in tiles and tile > narrow >= max_ext
            groups = (narrow, 0) if can_g else (0,)
            tile_grps = max(1, (max(narrow, tile) + narrow - 1) // narrow)
            db_base, cand_t = op.inner_shift and trf_ok and reg_db_ok, (tile if each else 0)
            for grp in groups:
                g_scale = 1.0 / tile_grps if grp > 0 else 1.0
                tms = tuple(
                    TileMetrics(
                        raw_tb_by_s[s], tb_by_s[s], sp_by_s[s][0], sp_by_s[s][1], outer_by_s[s],
                        trips_by_s[s], lift_by_s[s], trf_by_s[s], vrf_by_s[s], scale, dm_scale,
                        g_scale, layers_by_s[s], outs_by_s[s], sl_tb_by_s[s], cand_t,
                        work_base if each else 0,
                    ) for s in range(n_sh)
                )  # fmt: skip
                for hoisted in hoist_opts:
                    can_sh = loops.can_outer_shift(site, one_trip, hoisted, op.inner_shift)
                    outer_smax = int(domain.has_loop and can_sh and not trf_live and not vrf_live)
                    for unit in op.legal_units:
                        for mem in mems:
                            dm_ok = mem is not work.MemorySpace.DM or dm_db_ok
                            db = not hoisted and db_base and dm_ok
                            variants = ((0, 1), (1, 2)) if db else ((outer_smax, 1),)
                            for bus in buses:
                                if (
                                    bus == MemoryContention.CONTENDED and not (has_hbm or has_dpe)
                                    and mem is not work.MemorySpace.HBM and not dma_only
                                ):  # fmt: skip
                                    continue
                                for smax, buf in variants:
                                    cfg = ChoiceConfig(bus, mem, hoisted, buf, unit)
                                    for rs in real_opts:
                                        cs = tuple(
                                            price_shape(ctx, tms[s], cfg, rs[s] if rs else None)
                                            for s in range(n_sh)
                                        )
                                        built.append(Choice(
                                            ChoiceId(len(built)), unit, bus, mem, tile, hoisted,
                                            smax, cs, eng, trf_live, vrf_live, grp,
                                            rs[-1] if rs is not None else None,
                                        ))  # fmt: skip
        feas = [
            c for c in built if all(
                s.out_dm + s.scratch_dm <= dm_lim and s.out_slice_dm + s.scratch_slice_dm <= sl_lim
                for s in c.costs
            )
        ]  # fmt: skip
        pruned = ops.pareto(ops.of(feas or built), dominance.choice).items
        return tuple(replace(c, id=ChoiceId(i)) for i, c in enumerate(pruned))

    pairs = zip(sites, operations, strict=True)
    return tuple(for_op(s, o, int(o.output) in indirect) for s, o in pairs)
