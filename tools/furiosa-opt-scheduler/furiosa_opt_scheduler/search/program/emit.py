"""Pure functional law generators composed from normalized per-operation `Choice` costs."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

from ...ir.visa import VisaIr
from ...ir.work import ComputeUnit, MemorySpace
from ...machine import Compiler
from . import boundary, law
from .assignment import Choice, ShapeCost
from .law import AllowedKind, ResourceId
from .loops import HoistKind, RunSite
from .model import Parameters
from .precedence import op_consumers, precedence_laws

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


def capacity_laws(
    params: Parameters, sites: Sequence[RunSite],
    compiler: Compiler | None = None, visa: VisaIr | None = None,
) -> Iterator[law.Capacity]:  # fmt: skip
    """Yields engine, bus, FIFO, DM, DM-PPN, TRF, and VRF `Capacity` laws across shapes."""
    resolved = compiler or Compiler()
    by_bind = {site.run.bind: i for i, site in enumerate(sites)}
    chs, m, sram = params.choices, params.machine, params.machine.chip.cluster.pe.sram
    pinned_ppns = visa.pinned_outer_ppns if visa is not None else 0
    ppn_lim, ppn_on = resolved.ppn_limit(m), resolved.enforce_ppn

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

    loop_members: dict[int, tuple[int, ...]] = {}
    for st in sites:
        for lid in st.enclosing_ids:
            if lid not in loop_members:
                loop_members[lid] = tuple(
                    m for m, s2 in enumerate(sites) if lid in s2.enclosing_ids
                )
    inner_members = {
        i: loop_members[site.enclosing_ids[-1]]
        for i, site in enumerate(sites)
        if params.operations[i].inner_shift and site.enclosing_ids
    }

    def reg_demands(
        s: int, pick: Callable[[ShapeCost], int], live_fn: Callable[[Choice], bool]
    ) -> tuple[law.Demand, ...]:
        out: list[law.Demand] = []
        for i, row in enumerate(chs):
            if not row:
                continue
            cons = op_consumers(params, i)
            in_sh = params.operations[i].inner_shift
            members = inner_members.get(i, ())
            for ch in row:
                val = pick(ch.costs[s])
                if val <= 0:
                    continue
                cid, live = int(ch.id), live_fn(ch)
                if not live:
                    out.append(law.Demand(i, (i,), val, cid, False, i))
                elif in_sh and ch.shift_max > 0 and members:
                    carry = val // 2
                    extra = val - carry
                    if carry > 0:
                        out.append(law.Demand(None, members, carry, cid, False, i, begins=members))
                    if extra > 0:
                        out.append(law.Demand(i, (i, *cons), extra, cid, False, i))
                else:
                    wrap = ch.shift_max > 0 and not in_sh
                    out.append(law.Demand(i, (i, *cons), val, cid, wrap, i))
        return tuple(out)

    def choice_demands(
        s: int, pick: Callable[[ShapeCost], int], live_fn: Callable[[Choice], bool] | None = None
    ) -> tuple[law.Demand, ...]:  # fmt: skip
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

    edge_rids = boundary.edge_fixed_resources(params)
    for s in range(len(params.shapes)):
        for rid, eops in fixed.items():
            if len(eops) >= 2 or (len(eops) == 1 and rid in edge_rids):
                dems = tuple(law.Demand(o, (o,), 1) for o in eops)
                yield law.Capacity(f"cap_r{int(rid)}_s{s}", rid, s, 1, dems)
        dm_d, sl_d = list[law.Demand](), list[law.Demand]()
        ppn_d: list[law.Demand] = (
            [law.Demand(None, (), pinned_ppns)] if ppn_on and pinned_ppns > 0 else []
        )
        for i, site in enumerate(sites):
            start_op = by_bind.get(site.loop_start_bind) if site.loop_start_bind else None
            end_op = by_bind.get(site.loop_end_bind) if site.loop_end_bind else None
            cons = op_consumers(params, i)
            e_i = frozenset(site.enclosing_ids)
            lids = tuple(
                dict.fromkeys(lid for c in cons for lid in sites[c].enclosing_ids if lid not in e_i)
            )
            full_cons = (
                tuple(dict.fromkeys((*cons, *(m for lid in lids for m in loop_members[lid]))))
                if lids
                else cons
            )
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
                        start, owner, ends = i, None, (i, *full_cons)
                    if cost.out_dm > 0:
                        dm_d.append(law.Demand(start, ends, cost.out_dm, cid, wrap, owner))
                    if cost.out_slice_dm > 0:
                        sl_d.append(law.Demand(start, ends, cost.out_slice_dm, cid, wrap, owner))
                    if ppn_on and cost.out_ppn > 0:
                        ppn_d.append(law.Demand(start, ends, cost.out_ppn, cid, wrap, owner))
                if cost.scratch_dm > 0:
                    dm_d.append(law.Demand(i, (i,), cost.scratch_dm, cid))
                if cost.scratch_slice_dm > 0:
                    sl_d.append(law.Demand(i, (i,), cost.scratch_slice_dm, cid))
                if ppn_on and cost.scratch_ppn > 0:
                    ppn_d.append(law.Demand(i, (i,), cost.scratch_ppn, cid))
        trf_d = reg_demands(s, lambda c: c.trf, lambda c: c.trf_live_to_consumers)
        vrf_d = reg_demands(s, lambda c: c.vrf, lambda c: c.vrf_live_to_consumers)
        fifo_d = choice_demands(s, lambda c: c.dma_fifo)
        for rid, name, limit, demands in (
            (ResourceId.MAIN, f"cap_main_s{s}", 1, main_d),
            (ResourceId.SUB, f"cap_sub_s{s}", 1, sub_d),
            (ResourceId.DPE, f"cap_dpe_s{s}", 1, cost_demands(s, lambda c: c.dpe)),
            (ResourceId.VE, f"cap_ve_s{s}", 1, cost_demands(s, lambda c: c.ve)),
            (ResourceId.HBM_BUS, f"cap_hbm_s{s}", 2, cost_demands(s, lambda c: c.hbm_bus)),
            (ResourceId.DM, f"cap_dm_s{s}", resolved.dm_limit(m), tuple(dm_d)),
            (ResourceId.SLICE_DM, f"cap_sl_s{s}", resolved.slice_dm_limit(m), tuple(sl_d)),
            (ResourceId.DM_PPN, f"cap_dm_ppn_s{s}", ppn_lim, tuple(ppn_d)),
            (ResourceId.DMA_FIFO, f"cap_dma_fifo_s{s}", m.chip.dma.fifo_depth, fifo_d),
            (ResourceId.TRF, f"cap_trf_s{s}", sram.trf, trf_d),
            (ResourceId.VRF, f"cap_vrf_s{s}", sram.vrf_usable, vrf_d),
            (ResourceId.DM_PORT, f"cap_dm_port_s{s}", 3, cost_demands(s, lambda c: c.dm_port)),
            (ResourceId.SWITCH, f"cap_switch_s{s}", 1, cost_demands(s, lambda c: c.switch)),
        ):
            if demands:
                yield law.Capacity(name, rid, s, limit, demands)
