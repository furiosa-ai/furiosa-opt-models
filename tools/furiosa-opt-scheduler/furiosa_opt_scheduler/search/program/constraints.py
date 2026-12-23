"""16-resource `Capacity` constraint builder with factored minimal `Guard` compression."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...ir import work
from ...ir.schedule.ir import OpId
from ...machine import Compiler, Machine
from .law import Capacity, Demand, Guard, ResourceId, Span, ppn_subunits, resource_limits
from .model import Parameters, Variables

__all__ = ["CapContext", "build_capacities", "factored_demands", "resolve_consumers"]


def resolve_consumers(
    consumers_map: PyMapping[int, list[int]],
    elidable: frozenset[int],
    t_sets: tuple[frozenset[int], ...],
) -> dict[int, tuple[int, ...]]:
    """Propagates consumer liveness transitively through elidable transfers and tiled folds."""
    expanded: dict[int, set[int]] = {}
    for u, cl in consumers_map.items():
        seen_c = set(cl)
        queue = [c for c in cl if c in elidable]
        while queue:
            cur = queue.pop()
            for nxt in consumers_map.get(cur, ()):
                if nxt not in seen_c:
                    seen_c.add(nxt)
                    if nxt in elidable:
                        queue.append(nxt)
        expanded[u] = seen_c
    return {
        u: tuple(sorted({*cl, *(o for s in t_sets if u not in s and (s & cl) for o in s)}))
        for u, cl in expanded.items()
    }


@dataclass(frozen=True, slots=True)
class CapContext:
    """Target machine, compiler, static VISA footprint, and consumer adjacency for capacities."""

    consumers: PyMapping[int, tuple[int, ...]]
    static: work.Memory
    machine: Machine
    compiler: Compiler
    fold_ext_vrf: frozenset[int] = frozenset()


def factored_demands(
    oid: int,
    span: Span,
    by_key: dict[tuple[int, int, int, bool], int],
    dom_sizes: tuple[int, int, int, int],
) -> tuple[Demand, ...]:
    """Compresses per-`OpKey` demands into minimal-dimension `Guard` `Demand`s."""
    pos = {k: v for k, v in by_key.items() if v > 0}
    if not pos:
        return ()
    vals = set(by_key.values())
    if len(vals) == 1:
        amt = next(iter(vals))
        return (Demand(oid, span, amt, Guard()),) if amt > 0 else ()
    nt, nl, nm, nh = dom_sizes
    by_ax = (
        len({(k[0], v) for k, v in by_key.items()}) == len({k[0] for k in by_key}),
        len({(k[1], v) for k, v in by_key.items()}) == len({k[1] for k in by_key}),
        len({(k[2], v) for k, v in by_key.items()}) == len({k[2] for k in by_key}),
        len({(k[3], v) for k, v in by_key.items()}) == len({k[3] for k in by_key}),
    )
    if by_ax[2] and nm > 1:
        seen_m = {k[2]: v for k, v in by_key.items() if v > 0}
        return tuple(Demand(oid, span, v, Guard(method=m)) for m, v in sorted(seen_m.items()))
    if by_ax[1] and nl > 1:
        seen_l = {k[1]: v for k, v in by_key.items() if v > 0}
        return tuple(Demand(oid, span, v, Guard(layout=lu)) for lu, v in sorted(seen_l.items()))
    if by_ax[0] and nt > 1:
        seen_t = {k[0]: v for k, v in by_key.items() if v > 0}
        return tuple(Demand(oid, span, v, Guard(tile=t)) for t, v in sorted(seen_t.items()))
    if by_ax[3] and nh > 1:
        seen_h = {k[3]: v for k, v in by_key.items() if v > 0}
        return tuple(Demand(oid, span, v, Guard(hoist=h)) for h, v in sorted(seen_h.items()))
    out: list[Demand] = []
    for (t, lu, mu, ho), amt in pos.items():
        g = Guard(
            tile=t if nt > 1 else None,
            layout=lu if nl > 1 else None,
            method=mu if nm > 1 else None,
            hoist=ho if nh > 1 else None,
        )
        out.append(Demand(oid, span, amt, g))
    return tuple(out)


def build_capacities(
    vars_p: Variables, params: Parameters, ctx: CapContext
) -> tuple[Capacity, ...]:
    """Emits `Capacity` constraints for all 16 `ResourceId`s across every corner shape."""
    limits = resource_limits(ctx.machine, ctx.compiler)
    ppn_b, ppn_u = ctx.compiler.ppn_bytes(ctx.machine), ctx.compiler.dm_ppn_subunits
    ppn_on = ctx.compiler.enforce_ppn
    seq_v, ten_v, meth_v = vars_p.sequence, vars_p.tensor, vars_p.method
    n_shapes = len(params.shapes)
    eng_ids = (
        ResourceId.MAIN, ResourceId.SUB, ResourceId.TDMA, ResourceId.PDMA,
        ResourceId.PCIE, ResourceId.HBM_BUS, ResourceId.DMA_FIFO,
        ResourceId.DM_PORT, ResourceId.SWITCH, ResourceId.VE, ResourceId.DPE,
    )  # fmt: skip
    caps: list[Capacity] = []

    for s in range(n_shapes):
        by_res: dict[ResourceId, list[Demand]] = {r: [] for r in ResourceId}
        st = ctx.static
        if st.dm > 0:
            by_res[ResourceId.DM].append(Demand(None, Span(None, ()), st.dm))
        if st.slice_dm > 0:
            by_res[ResourceId.SLICE_DM].append(Demand(None, Span(None, ()), st.slice_dm))
        if st.trf > 0:
            by_res[ResourceId.TRF].append(Demand(None, Span(None, ()), st.trf))
        if st.vrf > 0:
            by_res[ResourceId.VRF].append(Demand(None, Span(None, ()), st.vrf))
        if ppn_on and st.dm > 0:
            by_res[ResourceId.DM_PPN].append(
                Demand(None, Span(None, ()), ppn_subunits(st.dm, ppn_b, ppn_u))
            )

        ext_vrf_by_f: dict[int, tuple[int, ...]] = {}
        for oid_r in vars_p.op_ids:
            if int(oid_r) in ctx.fold_ext_vrf and (f_i := seq_v.fold_of.get(oid_r)) is not None:
                ext_vrf_by_f[f_i] = (*ext_vrf_by_f.get(f_i, ()), int(oid_r))
        if ppn_on:
            vrf_lim = limits[int(ResourceId.VRF)]
            for v_grp in ext_vrf_by_f.values():
                if len(v_grp) > 1:
                    fv = sum(
                        min((r[s].output.vrf for r in params.op_costs[OpId(o)].values()), default=0)
                        for o in v_grp
                    )
                    if fv > vrf_lim:
                        by_res[ResourceId.VRF].append(Demand(None, Span(None, ()), fv))
        for oid_raw in vars_p.op_ids:
            oid = int(oid_raw)
            cost_tbl = params.op_costs[oid_raw]
            fid = seq_v.fold_of.get(oid_raw)
            nt = len(seq_v.folds[fid]) if fid is not None else 1
            nl, nm = len(ten_v.layouts[oid_raw]), len(meth_v.methods[oid_raw])
            nh = 2 if oid_raw in seq_v.hoistable else 1
            dsz = (nt, nl, nm, nh)
            cons = ctx.consumers.get(oid, ())
            has_sh = seq_v.shift_max.get(oid_raw, 0) > 0
            wrap = has_sh and bool(cons)
            self_sp = Span(oid, (oid,))
            live_sp = Span(oid, (oid, *cons), wrap=wrap) if cons else self_sp
            rf_sp = live_sp
            vrf_sp = rf_sp

            for er in eng_ids:
                vals = {k: int(er in v[s].engines) for k, v in cost_tbl.items()}
                by_res[er].extend(factored_demands(oid, self_sp, vals, dsz))

            mem_specs = (
                (ResourceId.DM, live_sp, {k: v[s].output.dm for k, v in cost_tbl.items()}),
                (ResourceId.DM, self_sp, {k: v[s].scratch.dm for k, v in cost_tbl.items()}),
                (
                    ResourceId.SLICE_DM,
                    live_sp,
                    {k: v[s].output.slice_dm for k, v in cost_tbl.items()},
                ),
                (
                    ResourceId.SLICE_DM,
                    self_sp,
                    {k: v[s].scratch.slice_dm for k, v in cost_tbl.items()},
                ),
                (ResourceId.TRF, rf_sp, {k: v[s].output.trf for k, v in cost_tbl.items()}),
                (ResourceId.TRF, self_sp, {k: v[s].scratch.trf for k, v in cost_tbl.items()}),
                (ResourceId.VRF, vrf_sp, {k: v[s].output.vrf for k, v in cost_tbl.items()}),
                (ResourceId.VRF, self_sp, {k: v[s].scratch.vrf for k, v in cost_tbl.items()}),
            )
            for rid, sp, vals in mem_specs:
                by_res[rid].extend(factored_demands(oid, sp, vals, dsz))
            if ppn_on:
                sl_page_b = ctx.machine.chip.cluster.pe.sram.page
                out_ppn = {
                    k: (v[s].output_ppn or ppn_subunits(v[s].output.dm, ppn_b, ppn_u))
                    for k, v in cost_tbl.items()
                }
                scr_ppn = {
                    k: max(
                        ppn_subunits(v[s].scratch.dm, ppn_b, ppn_u),
                        ppn_subunits(v[s].scratch.slice_dm, sl_page_b, ppn_u),
                    )
                    for k, v in cost_tbl.items()
                }
                by_res[ResourceId.DM_PPN].extend(factored_demands(oid, live_sp, out_ppn, dsz))
                by_res[ResourceId.DM_PPN].extend(factored_demands(oid, self_sp, scr_ppn, dsz))

        edge_rids = {
            rid
            for tbl in params.edge_costs.values()
            for rows in tbl.values()
            for rid, amt in rows[s].resource_demands
            if amt > 0
        }
        for rid in ResourceId:
            dems = tuple(by_res[rid])
            if dems or int(rid) in edge_rids:
                caps.append(Capacity(int(rid), s, limits[int(rid)], dems, rid.is_memory))
    return tuple(caps)
