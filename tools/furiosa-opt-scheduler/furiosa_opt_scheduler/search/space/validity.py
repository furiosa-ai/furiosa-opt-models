"""Fast pre-CP-SAT hardware validity filter with minimal DM-OOM `Nogood` extraction."""

from __future__ import annotations

import math
from dataclasses import replace

from ...ir.schedule import ScheduleIr
from ...ir.schedule import layout as ly
from ...ir.schedule import method as sm
from ...ir.visa import VisaIr
from ...ir.visa.liveness import DmScale
from ...ir.work import MemorySpace
from ...result import Err, Ok, Result
from ..program import Envelope, Target, loops
from ..program.spacetime.plans import split_scales
from .proof import Infeasible, Nogood, Pruned
from .topology import Topology
from .transfer import Transfer

__all__ = ["check"]


def check(
    cand: Topology, visa: VisaIr, envelope: Envelope, target: Target
) -> Result[Topology, Pruned]:
    """Validates TRF, VRF, slice power-of-2, switch bounds, transfer reachability, and DM."""
    sched: ScheduleIr = cand.schedule
    machine = target.machine
    pe = machine.chip.cluster.pe
    sram = pe.sram
    cluster_slices = machine.chip.cluster.pes * pe.slices
    dm_limit = target.compiler.dm_limit(machine)
    layouts = {t.name: t for t in sched.tensors}
    sites, _, tiled = loops.collect_sites(sched.body, sched.counts, layouts)
    c_bounds = {k: max(1, b) for ax, nm, b in sched.counts if b is not None for k in (ax, nm)}
    corners = envelope.corners()
    ext_list = tuple(dict(sh.axes) for sh in corners)
    hi_ext = ext_list[-1] if ext_list else {}
    n_tiled = len(tiled)
    narrow = pe.tu.te.narrow_rows
    tile_opts = tuple(loops.tile_candidates(e, envelope, n_tiled, narrow, layouts) for e in tiled)

    for tensor in sched.tensors:
        if isinstance(tensor, ly.DmTensor | ly.TrfTensor | ly.VrfTensor | ly.DpeTensor):
            sl = tensor.slice.allocated(hi_ext)
            if sl < 1 or sl > cluster_slices:
                return Err(Infeasible(f"slice_limit:{tensor.name}:{sl}>{cluster_slices}"))
            if sl & (sl - 1) != 0:
                return Err(Infeasible(f"slice_pow2:{tensor.name}:{sl}"))
        if isinstance(tensor, ly.TrfTensor):
            trf_b = min((tensor.slice_size(e) for e in ext_list), default=tensor.slice_size())
            if trf_b > sram.trf:
                return Err(Infeasible(f"trf_limit:{tensor.name}:{trf_b}>{sram.trf}"))
        elif isinstance(tensor, ly.VrfTensor):
            vrf_b = min((tensor.slice_size(e) for e in ext_list), default=tensor.slice_size())
            if vrf_b > sram.vrf_usable:
                return Err(Infeasible(f"vrf_limit:{tensor.name}:{vrf_b}>{sram.vrf_usable}"))

    for site in sites:
        run = site.run
        if isinstance(run.method, sm.SwitchMethod):
            sw = run.method.switch
            if isinstance(sw, ly.SliceSwitch) and sw.slice1 * sw.slice0 > cluster_slices:
                return Err(Infeasible(f"switch_limit:{run.named}"))
            if isinstance(sw, ly.CustomBroadcast) and sw.ring_size > cluster_slices:
                return Err(Infeasible(f"switch_ring:{run.named}"))
        if len(run.operands) == 1:
            src_t = layouts.get(run.operands[0].name)
            dst_t = layouts.get(run.output)
            if src_t is not None and dst_t is not None:
                if machine.chips == 1 and src_t.chip != dst_t.chip:
                    return Err(Infeasible(f"inter_chip:{run.named}"))
                if isinstance(run.method, sm.SwitchMethod):
                    alts = Transfer(src_t, dst_t, run.named).alternatives(hi_ext, machine)
                    if not alts.items:
                        return Err(Infeasible(f"unreachable:{run.named}"))

    dm_allocs = visa.group_allocs(MemorySpace.DM)
    split_axes = frozenset(sp.axis for sp in cand.splits)
    mandatory_dm: dict[str, tuple[str, int]] = {}
    live_keys: set[str] = set()
    op_scratch: dict[str, int] = {}

    for site in sites:
        run = site.run
        layout = layouts.get(run.output)
        each = tiled[site.tiled_id] if site.tiled_id is not None else None
        base_tile = each.tile if each is not None and each.tile else 1
        min_tile = min(tile_opts[site.tiled_id]) if site.tiled_id is not None else 1
        is_inv = site.hoist_kind == loops.HoistKind.INVARIANT or loops.is_axis_invariant(
            run, each, layout
        )
        scale = loops.tile_scale(base_tile, min_tile, is_inv, narrow)
        al = dm_allocs.get(run.named) or dm_allocs.get(run.bind) or ()
        fb = max((a.live for a in al), default=0)
        key = (
            run.named
            if run.named in visa.origin_peak_dm or run.named in visa.origin_output_dm
            else run.bind
        )
        ax_keys = frozenset({each.axis.lower(), each.count.lower()}) if each else frozenset[str]()
        step = loops.TileStep(each.axis, base_tile, min_tile) if each is not None else None
        tb = loops.scaled_dm(layout, hi_ext, scale, fb, step)
        tmap = {each.axis: min_tile} if each is not None else {}
        _, df = split_scales(run, site.enclosing, split_axes, tmap, {**c_bounds, **hi_ext})
        out_dm, scratch = DmScale(ax_keys, scale, is_inv, tb).footprint(
            visa, key, al, MemorySpace.DM
        )
        if df < 1.0:
            out_dm = max(1, math.ceil(out_dm * df)) if out_dm > 0 else 0
            scratch = math.ceil(scratch * df)
        op_scratch[run.named] = scratch
        if scratch > dm_limit:
            k = f"{run.named}@{scratch}"
            return Err(Infeasible(f"cap_dm_scratch:{run.named}", Nogood(frozenset({k}))))
        mems = (
            layout.legal_memories(dma_only=site.is_dma)
            if layout is not None
            else (MemorySpace.DM,)
            if site.is_dma and visa.origin_output_dm.get(key, 0) > 0
            else (MemorySpace.DM, MemorySpace.HBM)
        )
        if mems == (MemorySpace.DM,) and out_dm > 0:
            tag = f"{run.output}@{out_dm}"
            live_keys.add(tag)
            mandatory_dm[run.output] = (tag, out_dm)
            mandatory_dm[run.bind] = (tag, out_dm)
            if out_dm + scratch > dm_limit:
                return Err(Infeasible(f"cap_dm_oom:{run.named}", Nogood(frozenset({tag}))))

    for site in sites:
        run = site.run
        co: dict[str, int] = {}
        for opnd in run.operands:
            if opnd.name in mandatory_dm:
                tag, amt = mandatory_dm[opnd.name]
                co[tag] = max(co.get(tag, 0), amt)
        if run.output in mandatory_dm:
            tag, amt = mandatory_dm[run.output]
            co[tag] = max(co.get(tag, 0), amt)
        sc = op_scratch.get(run.named, 0)
        if sum(co.values()) + sc > dm_limit:
            picked, acc = list[str](), sc
            for tag, amt in sorted(co.items(), key=lambda kv: kv[1], reverse=True):
                picked.append(tag)
                acc += amt
                if acc > dm_limit:
                    break
            return Err(Infeasible(f"cap_dm_colive:{run.named}", Nogood(frozenset(picked))))

    if c_bounds and not sites and tiled:
        return Err(Infeasible("empty_tiled"))
    return Ok(replace(cand, keys=frozenset(live_keys)))
