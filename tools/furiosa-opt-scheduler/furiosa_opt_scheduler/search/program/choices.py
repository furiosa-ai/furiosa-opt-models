"""Normalized choice-space builder precomputing durations and footprints onto each `Choice`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ...cost import Shape, duration
from ...ir import work
from ...ir.schedule import Access, Dma, Each
from ...ir.schedule import layout as ly
from ...ir.visa import VisaIr
from ...ir.visa.liveness import DmScale
from ...ir.work import Engine, MemorySpace
from ...machine import Interval, Machine, MemoryContention
from .assignment import Choice, ChoiceId, ShapeCost
from .law import ResourceId
from .loops import HoistKind, RunSite, max_extent, scaled_dm, tile_scale, trips_for
from .model import Envelope, Operation

__all__ = ["ChoiceDomain", "build_choices"]

DMA_RESOURCES: dict[Engine, ResourceId] = {
    Engine.TDMA: ResourceId.TDMA,
    Engine.PDMA: ResourceId.PDMA,
    Engine.PCIE: ResourceId.PCIE,
}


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
    trf_allocs = visa.group_allocs(MemorySpace.TRF)
    vrf_allocs = visa.group_allocs(MemorySpace.VRF)
    ext_list = tuple(dict(sh.axes) for sh in domain.shapes)

    def for_op(site: RunSite, op: Operation, is_indirect: bool) -> tuple[Choice, ...]:
        run = site.run
        items = visa.by_origin(op.named) or visa.by_origin(run.bind)
        layout = layouts.get(run.output)
        dma_only = site.is_dma
        has_hbm = any(isinstance(it, work.Hbm) for it in items)
        has_dpe = any(isinstance(it, work.Dpe) for it in items)
        is_dma = run.dma is not None or any(
            isinstance(it, work.Hbm | work.Sram | work.Switch | work.Link) for it in items
        )
        pure_io = bool(items) and all(isinstance(it, work.Hbm | work.Link) for it in items)
        in_dm = op.named in visa.origin_peak_dm or op.named in visa.origin_output_dm
        origin_key = op.named if in_dm else run.bind
        dm_out = not is_indirect and visa.origin_output_dm.get(origin_key, 0) > 0
        io_mem = MemorySpace.DM if dm_out else MemorySpace.HBM
        mems = (
            layout.legal_memories(dma_only=dma_only, indirect=is_indirect, pure_io=pure_io)
            if layout is not None
            else (io_mem,)
            if (dma_only or is_indirect or pure_io)
            else (MemorySpace.DM, MemorySpace.HBM)
        )
        has_dm = MemorySpace.DM in mems
        buses = (
            (MemoryContention.UNCONTENDED, MemoryContention.CONTENDED)
            if (has_hbm or has_dpe or dma_only or MemorySpace.HBM in mems)
            else (MemoryContention.UNCONTENDED,)
        )
        each = domain.tiled[site.tiled_id] if site.tiled_id is not None else None
        tiles = domain.tile_opts[site.tiled_id] if site.tiled_id is not None else (1,)
        base_tile = each.tile if each is not None and each.tile else 1
        max_ext = (
            max_extent(each, domain.envelope, len(domain.tiled), domain.count_bounds)
            if each is not None
            else 1
        )
        is_inv = site.hoist_kind == HoistKind.INVARIANT
        is_carry = site.hoist_kind in (HoistKind.CARRY_IN, HoistKind.CARRY_OUT)
        dm_al = dm_allocs.get(op.named) or dm_allocs.get(run.bind) or ()
        trf_al = trf_allocs.get(op.named) or trf_allocs.get(run.bind) or ()
        vrf_al = vrf_allocs.get(op.named) or vrf_allocs.get(run.bind) or ()
        fallback_dm = max((a.live for a in dm_al), default=0)
        ax_keys: frozenset[str] = (
            frozenset({each.axis.lower(), each.count.lower()}) if each is not None else frozenset()
        )
        code_size = len(items) * domain.machine.chip.cluster.pe.instruction_size
        fb_eng = (ResourceId.PCIE if run.dma == Dma.PCIE else ResourceId.TDMA) if run.dma else None
        uses_dma_eng = (
            run.dma is not None
            or run.tu is None
            or any(isinstance(it, work.Hbm | work.Link) for it in items)
        )
        eng = (
            next((DMA_RESOURCES[it.engine] for it in items if it.engine in DMA_RESOURCES), fb_eng)
            if len(op.legal_units) == 1 and uses_dma_eng
            else None
        )
        trf_live, vrf_live = isinstance(layout, ly.TrfTensor), isinstance(layout, ly.VrfTensor)
        trf_max = max((a.live for a in trf_al), default=0)
        vrf_max = max((a.live for a in vrf_al), default=0)
        trf_by_s = tuple(
            max(layout.slice_size(e) if isinstance(layout, ly.TrfTensor) else 0, trf_max)
            for e in ext_list
        )
        vrf_by_s = tuple(
            max(layout.slice_size(e) if isinstance(layout, ly.VrfTensor) else 0, vrf_max)
            for e in ext_list
        )

        def enc_trips(idx: int, e: Each, ext: Mapping[str, int]) -> int:
            if e is each:
                return 1
            if e.tile is not None and e.tile > 0:
                return trips_for(e, ext, e.tile, len(domain.tiled))
            if idx > 0:
                b = domain.count_bounds.get(e.count, domain.count_bounds.get(e.axis, 1))
                return max(1, ext.get(e.count, ext.get(e.axis, b)))
            return 1

        outer_by_s = tuple(
            math.prod(enc_trips(idx, e, ext) for idx, e in enumerate(site.enclosing))
            for ext in ext_list
        )

        def shape_cost(
            bus: MemoryContention, mem: MemorySpace, hoisted: bool, s: int, buf: int = 1
        ) -> ShapeCost:
            tb = tb_by_s[s]
            dm_b, scratch = DmScale(ax_keys, scale, is_inv, tb).footprint(
                visa, origin_key, dm_al, mem
            )
            ot = max(1, outer_by_s[s])
            trips_eff = (
                1.0 / max(1, site.outer_layers)
                if (hoisted and is_carry)
                else float(ot if (hoisted and is_inv) else max(1, ot * trips_by_s[s]))
            )
            total = (
                sum(
                    (duration(item.scale(scale), bus, domain.machine) for item in items),
                    Interval.ZERO,
                )
                * group_scale
            )
            if mem is MemorySpace.HBM and has_dm and tb > 0:
                spill = work.Hbm(op.named, tb, 256, work.HbmDirection.WRITE, Engine.TDMA)
                total = total + duration(spill, bus, domain.machine)
            uses_hbm = has_hbm or (mem is MemorySpace.HBM and has_dm and tb > 0)
            uncont = bus == MemoryContention.UNCONTENDED
            tdma_h = uses_hbm and eng == ResourceId.TDMA
            dm_p = (3 if uncont else 1) if (has_dpe and not has_hbm) else int(tdma_h)
            return ShapeCost(
                total * trips_eff,
                (dm_b * buf) if mem is MemorySpace.DM else 0,
                scratch,
                trf_by_s[s] * buf,
                vrf_by_s[s] * buf,
                (2 if uncont else 1) if uses_hbm else 0,
                int(is_dma or uses_hbm),
                dm_p,
            )

        sram = domain.machine.chip.cluster.pe.sram
        narrow = domain.machine.chip.cluster.pe.tu.te.narrow_rows
        axis_dep = each is not None and not is_inv and each.axis in {ax for ax, _ in run.axes}
        dm_lim = domain.dm_limit or domain.machine.chip.dm
        reg_db_ok = all(
            2 * t <= sram.trf and 2 * v <= sram.vrf for t, v in zip(trf_by_s, vrf_by_s, strict=True)
        )
        in_e = site.enclosing[-1] if site.enclosing else None
        cnt_b = domain.count_bounds.get(in_e.count) if in_e and in_e.tile is None else None
        trf_ok = (not trf_live and trf_max == 0) or bool(cnt_b and cnt_b >= 2 and cnt_b % 2 == 0)
        built: list[Choice] = []
        for tile in tiles:
            one_trip = each is None or all(
                trips_for(each, ext, tile, len(domain.tiled)) == 1 for ext in ext_list
            )
            carry_ok = all(
                max_extent(e, domain.envelope, len(domain.tiled), domain.count_bounds)
                <= (tile if e is each else e.tile)
                for e in site.enclosing
                if e.tile is not None and e.tile > 0
            )
            can_hoist = (is_inv and max_ext > tiles[0]) or (is_carry and carry_ok)
            hoist_opts = (False, True) if can_hoist else (False,)
            scale = tile_scale(base_tile, tile, is_inv)
            tb_by_s = tuple(scaled_dm(layout, ext, scale, fallback_dm) for ext in ext_list)
            trips_by_s = tuple(
                trips_for(each, ext, tile, len(domain.tiled)) if each is not None else 1
                for ext in ext_list
            )
            dm_db_ok = all(2 * tb <= dm_lim for tb in tb_by_s)
            groups = (narrow, 0) if (axis_dep and tile > narrow and max_ext <= narrow) else (0,)
            base_grps = max(1, (base_tile + narrow - 1) // narrow)
            for grp in groups:
                group_scale = 1.0 / base_grps if grp > 0 else 1.0
                for hoisted in hoist_opts:
                    outer_smax = int(domain.has_loop and not run.operands and (hoisted or one_trip))
                    for unit in op.legal_units:
                        for mem in mems:
                            db_ok = (
                                op.inner_shift and trf_ok and reg_db_ok
                                and (mem is not MemorySpace.DM or dm_db_ok)
                            )  # fmt: skip
                            variants = ((0, 1), (1, 2)) if db_ok else ((outer_smax, 1),)
                            for bus in buses:
                                if (
                                    bus == MemoryContention.CONTENDED
                                    and mem is not MemorySpace.HBM
                                    and not (has_hbm or has_dpe or dma_only)
                                ):
                                    continue
                                for smax, buf in variants:
                                    costs = tuple(
                                        shape_cost(bus, mem, hoisted, s, buf)
                                        for s in range(len(domain.shapes))
                                    )
                                    built.append(Choice(
                                        ChoiceId(len(built)), unit, bus, mem, tile, hoisted, smax,
                                        costs, code_size, eng, trf_live, vrf_live, grp,
                                    ))  # fmt: skip
        return tuple(built)

    return tuple(
        for_op(sites[i], op, int(op.output) in indirect) for i, op in enumerate(operations)
    )
