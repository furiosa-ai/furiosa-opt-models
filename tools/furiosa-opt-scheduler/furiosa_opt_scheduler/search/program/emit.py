"""Pure functional law generators composed from normalized per-operation `Choice` costs."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

from ...ir.visa import VisaIr
from ...ir.work import ComputeUnit, MemorySpace
from ...machine import Compiler
from . import law
from .assignment import Choice, ShapeCost
from .law import AllowedKind, ResourceId, ShiftScope
from .loops import HoistKind, RunSite, carry_edges
from .model import Parameters
from .pricing import static_dm_laws

__all__ = ["allowed_laws", "capacity_laws", "duration_laws", "precedence_laws"]


def allowed_laws(
    sites: Sequence[RunSite],
    choices: tuple[tuple[Choice, ...], ...],
    tile_opts: tuple[tuple[int, ...], ...],
) -> Iterator[law.Allowed]:
    """Yields per-op domain, tile-lock, and carry-pair hoist-lock `Allowed` laws."""
    for i, chs in enumerate(choices):
        yield law.Allowed(f"choice_op{i}", (i,), tuple((int(ch.id),) for ch in chs))
    for tid in (*range(len(tile_opts)), None):
        members = [i for i, site in enumerate(sites) if site.tiled_id == tid]
        if tid is not None and len(tile_opts[tid]) > 1 and len(members) >= 2:
            a = members[0]
            for k in members[1:]:
                pairs = tuple(
                    (int(c0.id), int(ck.id))
                    for c0 in choices[a] for ck in choices[k] if c0.tile == ck.tile
                )  # fmt: skip
                yield law.Allowed(f"tile_{a}_{k}", (a, k), pairs, AllowedKind.TILE_LOCK)
        grouped = [i for i in members if len({c.group_rows for c in choices[i]}) > 1]
        if len(grouped) >= 2:
            g0 = grouped[0]
            for gk in grouped[1:]:
                gpairs = tuple(
                    (int(c0.id), int(ck.id))
                    for c0 in choices[g0] for ck in choices[gk] if c0.group_rows == ck.group_rows
                )  # fmt: skip
                yield law.Allowed(f"group_{g0}_{gk}", (g0, gk), gpairs, AllowedKind.GROUP_LOCK)
        cin = next((i for i in members if sites[i].hoist_kind == HoistKind.CARRY_IN), None)
        cout = next((i for i in members if sites[i].hoist_kind == HoistKind.CARRY_OUT), None)
        if cin is not None and cout is not None:
            cpairs = tuple(
                (int(c0.id), int(c1.id)) for c0 in choices[cin] for c1 in choices[cout]
                if c0.hoisted == c1.hoisted and c0.tile == c1.tile
            )  # fmt: skip
            name = f"carry_hoist_{cin}_{cout}"
            yield law.Allowed(name, (cin, cout), cpairs, AllowedKind.CARRY_HOIST)


def duration_laws(
    choices: tuple[tuple[Choice, ...], ...], num_shapes: int
) -> Iterator[law.Duration]:
    """Yields per-`(operation, shape)` `Duration` lookup tables from precomputed `Choice.costs`."""
    for s in range(num_shapes):
        for i, chs in enumerate(choices):
            table = tuple((int(ch.id), ch.costs[s].duration) for ch in chs)
            yield law.Duration(f"dur_op{i}_s{s}", i, s, table)


def precedence_laws(
    params: Parameters, sites: Sequence[RunSite], visa: VisaIr
) -> Iterator[law.Precedence]:
    """Yields dataflow, loop-phase, phase-close, and VISA-edge `Precedence` laws across shapes."""
    ops, tensors = params.operations, params.tensors
    by_name: dict[str, int] = {}
    for i, op in enumerate(ops):
        by_name.setdefault(op.named, i)
    by_bind = {site.run.bind: i for i, site in enumerate(sites)}
    seen: set[tuple[int, int]] = set()
    edges: list[tuple[str, int, int, int, ShiftScope]] = []

    def edge_scope(src: int, dst: int) -> ShiftScope:
        if ops[src].inner_shift and sites[src].enclosing[-1] not in sites[dst].enclosing:
            return ShiftScope.NONE
        if ops[dst].inner_shift and sites[dst].enclosing[-1] not in sites[src].enclosing:
            return ShiftScope.PRODUCER
        return ShiftScope.BOTH

    def add(tag: str, src: int, dst: int, dist: int = 0) -> None:
        if (src, dst) not in seen:
            seen.add((src, dst))
            edges.append((tag, src, dst, dist, edge_scope(src, dst)))

    for dst, op in enumerate(ops):
        for use in op.inputs:
            t = tensors[int(use.tensor)]
            src = int(t.producer)
            if src >= 0 and (src != dst or t.recurrent):
                add("dep", src, dst, int(t.recurrent))
    for src, dst, dist in carry_edges(sites, by_bind):
        add("carry" if dist else "init", src, dst, dist)
    for i, op in enumerate(ops):
        if not op.inner_shift:
            continue
        loop = sites[i].enclosing[-1]
        for m in (m for m, st in enumerate(sites) if loop in st.enclosing):
            for use in ops[m].inputs:
                p = int(tensors[int(use.tensor)].producer)
                if p >= 0 and loop not in sites[p].enclosing:
                    add("ientry", p, i)
            for after in op_consumers(params, m):
                if loop not in sites[after].enclosing:
                    add("iexit", i, after)
    for dst, site in enumerate(sites):
        prev = by_bind.get(site.prev_end_bind) if site.prev_end_bind else None
        if prev is not None and prev != dst:
            add("phase", prev, dst)
    prev_ends = {site.prev_end_bind for site in sites if site.prev_end_bind}
    for src, site in enumerate(sites):
        end_i = by_bind.get(site.loop_end_bind) if site.loop_end_bind in prev_ends else None
        if end_i is not None and src != end_i and not op_consumers(params, src):
            add("pclose", src, end_i)
    for edge in visa.graph.edges:
        src, dst = by_name.get(edge.source, -1), by_name.get(edge.target, -1)
        if src >= 0 and dst >= 0 and src != dst and sites[src].tiled_id == sites[dst].tiled_id:
            add("edge", src, dst)
    for s in range(len(params.shapes)):
        for tag, src, dst, dist, scope in edges:
            yield law.Precedence(f"{tag}_{src}_{dst}_s{s}", src, dst, s, dist, scope)


def capacity_laws(
    params: Parameters, sites: Sequence[RunSite],
    compiler: Compiler | None = None, visa: VisaIr | None = None,
) -> Iterator[law.Capacity]:  # fmt: skip
    """Yields engine, bus, FIFO, DM, DM-PPN, code, TRF, and VRF `Capacity` laws across shapes."""
    resolved = compiler or Compiler()
    by_bind = {site.run.bind: i for i, site in enumerate(sites)}
    chs, m, sram = params.choices, params.machine, params.machine.chip.cluster.pe.sram
    pinned_ppns = visa.pinned_outer_ppns if visa is not None else 0
    ppn_lim = resolved.ppn_limit(m)
    has_ppn = visa is not None and (bool(visa.origin_peak_ppns) or pinned_ppns > 0)
    ppn_on = ppn_lim > 0 and (resolved.enforce_ppn or has_ppn)

    def unit_demands(unit: ComputeUnit) -> tuple[law.Demand, ...]:
        out: list[law.Demand] = []
        for i, row in enumerate(chs):
            if not row or row[0].fixed_engine is not None:
                continue
            stall = params.operations[i].inner_shift and any(
                c_ch.fixed_engine is None and c_ch.unit == unit
                for c in op_consumers(params, i)
                for c_ch in chs[c]
            )
            for ch in row:
                if ch.unit == unit or (ch.shift_max == 0 and stall):
                    out.append(law.Demand(i, (i,), 1, int(ch.id)))
        return tuple(out)

    def choice_demands(
        s: int,
        pick: Callable[[ShapeCost], int],
        live_fn: Callable[[Choice], bool] | None = None,
    ) -> tuple[law.Demand, ...]:
        out: list[law.Demand] = []
        for i, row in enumerate(chs):
            if not row:
                continue
            vals = tuple(pick(c.costs[s]) for c in row)
            if not any(vals):
                continue
            ends = (i, *op_consumers(params, i)) if live_fn and live_fn(row[0]) else (i,)
            if all(v == vals[0] for v in vals):
                out.append(law.Demand(i, ends, vals[0]))
            else:
                out.extend(
                    law.Demand(i, ends, v, int(c.id)) for c, v in zip(row, vals, strict=True) if v
                )
        return tuple(out)

    main_d, sub_d = unit_demands(ComputeUnit.MAIN), unit_demands(ComputeUnit.SUB)
    code_d = tuple(law.Demand(None, (), row[0].code) for row in chs if row and row[0].code > 0)
    fixed: dict[ResourceId, list[int]] = {
        ResourceId.TDMA: [], ResourceId.PDMA: [], ResourceId.PCIE: [],
    }  # fmt: skip
    for i, row in enumerate(chs):
        if row and (rid := row[0].fixed_engine) is not None:
            fixed[rid].append(i)

    def cost_demands(s: int, pick: Callable[[ShapeCost], int]) -> tuple[law.Demand, ...]:
        return tuple(
            law.Demand(i, (i,), a, int(ch.id))
            for i, row in enumerate(chs) for ch in row if (a := pick(ch.costs[s])) > 0
        )  # fmt: skip

    for s in range(len(params.shapes)):
        for rid, eops in fixed.items():
            if len(eops) >= 2:
                dems = tuple(law.Demand(o, (o,), 1) for o in eops)
                yield law.Capacity(f"cap_r{int(rid)}_s{s}", rid, s, 1, dems)
        dm_d: list[law.Demand] = []
        ppn_d: list[law.Demand] = (
            [law.Demand(None, (), pinned_ppns)] if ppn_on and pinned_ppns > 0 else []
        )
        for i, site in enumerate(sites):
            start_op = by_bind.get(site.loop_start_bind) if site.loop_start_bind else None
            end_op = by_bind.get(site.loop_end_bind) if site.loop_end_bind else None
            cons = op_consumers(params, i)
            for ch in chs[i]:
                cost, cid = ch.costs[s], int(ch.id)
                wrap = ch.shift_max > 0 and not params.operations[i].inner_shift
                if ch.memory is MemorySpace.DM:
                    if ch.hoisted and end_op is not None:
                        start, owner = start_op, i
                        ends: tuple[int, ...] = (
                            (i, start_op, end_op) if start_op is not None else (i, end_op)
                        )
                    else:
                        start, owner, ends = i, None, (i, *cons)
                    if cost.out_dm > 0:
                        dm_d.append(law.Demand(start, ends, cost.out_dm, cid, wrap, owner))
                    if ppn_on and cost.out_ppn > 0:
                        ppn_d.append(law.Demand(start, ends, cost.out_ppn, cid, wrap, owner))
                if cost.scratch_dm > 0:
                    dm_d.append(law.Demand(i, (i,), cost.scratch_dm, cid))
                if ppn_on and cost.scratch_ppn > 0:
                    ppn_d.append(law.Demand(i, (i,), cost.scratch_ppn, cid))
        trf_d = choice_demands(s, lambda c: c.trf, lambda c: c.trf_live_to_consumers)
        vrf_d = choice_demands(s, lambda c: c.vrf, lambda c: c.vrf_live_to_consumers)
        fifo_d = choice_demands(s, lambda c: c.dma_fifo)
        for rid, name, limit, demands in (
            (ResourceId.MAIN, f"cap_main_s{s}", 1, main_d),
            (ResourceId.SUB, f"cap_sub_s{s}", 1, sub_d),
            (ResourceId.HBM_BUS, f"cap_hbm_s{s}", 2, cost_demands(s, lambda c: c.hbm_bus)),
            (ResourceId.DM, f"cap_dm_s{s}", resolved.dm_limit(m), tuple(dm_d)),
            (ResourceId.DM_PPN, f"cap_dm_ppn_s{s}", ppn_lim, tuple(ppn_d)),
            (ResourceId.CODE, f"cap_code_s{s}", resolved.code_budget(m), code_d),
            (ResourceId.DMA_FIFO, f"cap_dma_fifo_s{s}", m.chip.dma.fifo_depth, fifo_d),
            (ResourceId.TRF, f"cap_trf_s{s}", sram.trf, trf_d),
            (ResourceId.VRF, f"cap_vrf_s{s}", sram.vrf, vrf_d),
            (ResourceId.DM_PORT, f"cap_dm_port_s{s}", 3, cost_demands(s, lambda c: c.dm_port)),
            (ResourceId.SWITCH, f"cap_switch_s{s}", 1, cost_demands(s, lambda c: c.switch)),
        ):
            if demands:
                yield law.Capacity(name, rid, s, limit, demands)
        yield from static_dm_laws(params, sites, resolved, s)


def op_consumers(params: Parameters, op_idx: int) -> tuple[int, ...]:
    """Returns distinct consumer operation indices across every output of `op_idx`."""
    c = (int(x) for t in params.tensors if int(t.producer) == op_idx for x in t.consumers)
    return tuple(dict.fromkeys(c))
