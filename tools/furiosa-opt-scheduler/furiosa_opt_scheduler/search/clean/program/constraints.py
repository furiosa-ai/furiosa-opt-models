"""Clean 16-resource `Capacity` constraint builder with factored minimal `Guard` compression."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....ir import work
from ....machine import Compiler, Machine
from .law import Capacity, Demand, Guard, ResourceId, Span, ppn_subunits, resource_limits
from .model import Parameters, Variables

__all__ = ["CapContext", "build_capacities", "factored_demands"]


@dataclass(frozen=True, slots=True)
class CapContext:
    """Target machine, compiler, static VISA footprint, and consumer adjacency for capacities."""

    consumers: PyMapping[int, tuple[int, ...]]
    static: work.Memory
    machine: Machine
    compiler: Compiler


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

        for oid_raw in vars_p.op_ids:
            oid = int(oid_raw)
            cost_tbl = params.op_costs[oid_raw]
            fid = seq_v.fold_of.get(oid_raw)
            nt = len(seq_v.folds[fid]) if fid is not None else 1
            nl, nm = len(ten_v.layouts[oid_raw]), len(meth_v.methods[oid_raw])
            nh = 2 if oid_raw in seq_v.hoistable else 1
            dsz = (nt, nl, nm, nh)
            cons = ctx.consumers.get(oid, ())
            wrap = seq_v.shift_max.get(oid_raw, 0) > 0 and oid_raw not in seq_v.inner_shift
            self_sp = Span(oid, (oid,))
            live_sp = Span(oid, (oid, *cons), wrap=wrap) if cons else self_sp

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
                (ResourceId.TRF, live_sp, {k: v[s].output.trf for k, v in cost_tbl.items()}),
                (ResourceId.TRF, self_sp, {k: v[s].scratch.trf for k, v in cost_tbl.items()}),
                (ResourceId.VRF, live_sp, {k: v[s].output.vrf for k, v in cost_tbl.items()}),
                (ResourceId.VRF, self_sp, {k: v[s].scratch.vrf for k, v in cost_tbl.items()}),
            )
            for rid, sp, vals in mem_specs:
                by_res[rid].extend(factored_demands(oid, sp, vals, dsz))
            if ppn_on:
                out_ppn = {
                    k: ppn_subunits(v[s].output.dm, ppn_b, ppn_u) for k, v in cost_tbl.items()
                }
                scr_ppn = {
                    k: ppn_subunits(v[s].scratch.dm, ppn_b, ppn_u) for k, v in cost_tbl.items()
                }
                by_res[ResourceId.DM_PPN].extend(factored_demands(oid, live_sp, out_ppn, dsz))
                by_res[ResourceId.DM_PPN].extend(factored_demands(oid, self_sp, scr_ppn, dsz))

        for rid in ResourceId:
            dems = tuple(by_res[rid])
            if dems:
                caps.append(Capacity(int(rid), s, limits[int(rid)], dems, rid.is_memory))
    return tuple(caps)
