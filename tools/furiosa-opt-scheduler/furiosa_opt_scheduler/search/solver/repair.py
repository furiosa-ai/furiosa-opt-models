"""Peak-guided SRAM-liveness spill repair and guaranteed-feasible primal fallback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...cost.clock import live_slot_pages, resolve_carry_slots
from ...ir import program as pr
from ...ir.unroll import reorder_nodes, unroll_program
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space import translayout
from ..space.cuts import CutCandidate
from . import cpsat_flow as cf


def tensor_pages_map(
    ops: Sequence[pr.Op], cands: Sequence[CutCandidate], m: Machine
) -> dict[int, int]:
    t_pg: dict[int, int] = {}
    for op, c in zip(ops, cands, strict=True):
        for p, v in enumerate(op.inputs):
            if p < len(c.in_cuts) and c.in_cuts[p].space == pr.Space.DM:
                t_pg[v] = max(t_pg.get(v, 0), translayout.tensor_sram_pages(c.in_cuts[p], m))
        for p, v in enumerate(op.outputs):
            if p < len(c.out_cuts) and c.out_cuts[p].space == pr.Space.DM:
                t_pg[v] = max(t_pg.get(v, 0), translayout.tensor_sram_pages(c.out_cuts[p], m))
    return t_pg


def peak_liveness_culprits(
    program: pr.Program,
    chosen: Mapping[str, str],
    op_order: Sequence[str] | None,
    by_op: Mapping[str, Mapping[str, CutCandidate]],
    machine: Machine,
) -> tuple[int, set[str], set[int]]:
    nodes = reorder_nodes(program.nodes, op_order) if op_order is not None else program.nodes
    tr = unroll_program(program, nodes)
    uops = [uo.op for uo in tr.ops]
    cands = [by_op[uo.op_name][chosen[uo.op_name]] for uo in tr.ops]
    t_pg = tensor_pages_map(uops, cands, machine)
    ext_out = set(tr.ext_outputs)
    last_use = {v: i for i, o in enumerate(uops) for v in o.inputs}
    for v in ext_out:
        last_use[v] = len(uops)
    slots = resolve_carry_slots(
        [o.outputs for o in uops],
        last_use,
        ext_out,
        {e.next_vid: e.prev_vid for e in tr.carry_edges},
    )
    produced = {v for o in uops for v in o.outputs}
    live = {v for o in uops for v in o.inputs if v not in produced and t_pg.get(v, 0) > 0}
    snaps: list[set[int]] = []
    peak = live_slot_pages(live, t_pg, slots)
    peak_ops: set[str] = set()
    peak_live: set[int] = set(live)
    for i, (uo, c) in enumerate(zip(tr.ops, cands, strict=True)):
        live.update(v for v in uo.op.outputs if t_pg.get(v, 0) > 0)
        snaps.append(set(live))
        tot = c.sram_pages + live_slot_pages(live, t_pg, slots)
        if tot > peak:
            peak, peak_ops, peak_live = tot, {uo.op_name}, set(live)
        elif tot == peak:
            peak_ops.add(uo.op_name)
            peak_live.update(live)
        live = {v for v in live if last_use.get(v, -1) > i or v in ext_out}
    for a, b in tr.cross_pairs:
        if 0 <= a < len(uops) and 0 <= b < len(uops):
            u = snaps[a] | snaps[b]
            tot = cands[a].sram_pages + cands[b].sram_pages + live_slot_pages(u, t_pg, slots)
            if tot > peak:
                peak, peak_ops, peak_live = tot, {tr.ops[a].op_name, tr.ops[b].op_name}, set(u)
            elif tot == peak:
                peak_ops.update((tr.ops[a].op_name, tr.ops[b].op_name))
                peak_live.update(u)
    culprits = set(peak_ops)
    for uo in tr.ops:
        if any(v in peak_live for v in uo.op.inputs) or any(v in peak_live for v in uo.op.outputs):
            culprits.add(uo.op_name)
    return peak, culprits, peak_live


def repair_alternatives(
    op: pr.Op,
    cur_c: CutCandidate,
    domain: Sequence[CutCandidate],
    machine: Machine,
    clim: Mapping[int, int] | None,
) -> list[CutCandidate]:
    elig = [
        a
        for a in domain
        if a.name != cur_c.name
        and a.topology == cur_c.topology
        and a.sram_pages <= machine.sram_pages
        and cf.carry_ok(op, a, clim, machine)
    ]
    if not elig:
        return []
    picks: dict[str, CutCandidate] = {}
    for key_fn in (
        lambda a: (a.sram_pages, a.cp_us(), a.name),
        lambda a: (
            sum(translayout.tensor_sram_pages(x, machine) for x in a.in_cuts),
            a.sram_pages,
            a.cp_us(),
            a.name,
        ),
        lambda a: (
            sum(translayout.tensor_sram_pages(x, machine) for x in a.out_cuts),
            a.sram_pages,
            a.cp_us(),
            a.name,
        ),
        lambda a: (
            sum(translayout.tensor_sram_pages(x, machine) for x in a.in_cuts + a.out_cuts)
            + a.sram_pages,
            a.cp_us(),
            a.name,
        ),
    ):
        for seq_only in (False, True):
            sub = [a for a in elig if not seq_only or a.loop_mode == "sequential"]
            if sub:
                best = min(sub, key=key_fn)
                picks[best.name] = best
    low_work = [a for a in elig if a.sram_pages < cur_c.sram_pages]
    if low_work:
        best_lw = min(low_work, key=lambda a: (a.cp_us(), a.sram_pages, a.name))
        picks[best_lw.name] = best_lw
    return list(picks.values())


def fold_carry_limits(program: pr.Program) -> dict[int, int]:
    limits: dict[int, int] = {}
    for node in program.nodes:
        if isinstance(node, pr.Fold) and node.count >= 2:
            for vid in node.carry_out:
                limits[vid] = node.max_back_edge_pages
    return limits


def repair_sram_liveness(
    program: pr.Program,
    ops: Sequence[pr.Op],
    chosen: Mapping[str, str],
    op_order: tuple[str, ...] | None,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    clim: Mapping[int, int] | None,
) -> tuple[dict[str, str], float] | None:
    cur = dict(chosen)
    by_op = {o.name: {c.name: c for c in domains[o.name]} for o in ops}
    op_by = {o.name: o for o in ops}
    eff_clim = clim if clim is not None else (fold_carry_limits(program) or None)
    for _ in range(max(len(ops), 1) * 2):
        cur_peak, culprits, _ = peak_liveness_culprits(program, cur, op_order, by_op, machine)
        if cur_peak <= machine.sram_pages:
            res = replay_program_primal(program, cur, domains, machine, op_order=op_order)
            if res.timeline is not None and not res.errors:
                return cur, res.timeline.makespan_us
            return None
        best_move: tuple[tuple[int, float, int, str], str, str] | None = None
        for name in sorted(culprits):
            op = op_by.get(name)
            if op is None:
                continue
            cur_c = by_op[name][cur[name]]
            for alt in repair_alternatives(op, cur_c, domains[name], machine, eff_clim):
                trial = {**cur, name: alt.name}
                new_peak, _, _ = peak_liveness_culprits(program, trial, op_order, by_op, machine)
                if new_peak >= cur_peak:
                    continue
                drop = cur_peak - new_peak
                penalty = max(0.0, alt.cp_us() - cur_c.cp_us()) / max(1, drop)
                key = (0 if new_peak <= machine.sram_pages else 1, penalty, new_peak, alt.name)
                if best_move is None or key < best_move[0]:
                    best_move = (key, name, alt.name)
        if best_move is None:
            return None
        _, win_op, win_cand = best_move
        cur[win_op] = win_cand
        res = replay_program_primal(program, cur, domains, machine, op_order=op_order)
        if res.timeline is not None and not res.errors:
            return cur, res.timeline.makespan_us
    return None


def fallback_feasible(
    prog: pr.Program,
    ops: Sequence[pr.Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    m: Machine,
    clim: Mapping[int, int] | None = None,
) -> tuple[dict[str, str], float]:
    for spill in (False, True):
        for topo in ("", "TP4", "2xTP2", "EP4"):
            ch = {}
            for op in ops:
                ht = bool(topo) and any(c.topology == topo for c in domains[op.name])
                pool = [
                    c
                    for c in domains[op.name]
                    if (not ht or c.topology == topo) and c.loop_mode == "sequential"
                ]
                pool = [
                    c for c in (pool or list(domains[op.name])) if cf.carry_ok(op, c, clim, m)
                ] or list(domains[op.name])
                if spill:
                    pick = min(
                        pool,
                        key=lambda c: (
                            sum(x.space == pr.Space.DM for x in c.out_cuts),
                            sum(x.space == pr.Space.DM for x in c.in_cuts),
                            c.sram_pages,
                            c.cp_us(),
                            c.name,
                        ),
                    )
                else:
                    pick = min(pool, key=lambda c: (c.sram_pages, c.cp_us(), c.name))
                ch[op.name] = pick.name
            res = replay_program_primal(prog, ch, domains, m)
            if res.timeline is not None and not res.errors:
                return ch, res.timeline.makespan_us
    raise pr.SsaError(f"no legal schedule found for {prog.name!r}")
