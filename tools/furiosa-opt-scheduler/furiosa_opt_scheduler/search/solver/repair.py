"""SRAM-liveness spill repair and guaranteed-feasible primal fallback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import program as pr
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space import translayout
from ..space.cuts import CutCandidate
from . import cpsat_flow as cf


def repair_sram_liveness(
    program: pr.Program,
    ops: Sequence[pr.Op],
    chosen: Mapping[str, str],
    op_order: tuple[str, ...],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    clim: Mapping[int, int] | None,
) -> tuple[dict[str, str], float] | None:
    cur = dict(chosen)
    by_op = {o.name: {c.name: c for c in domains[o.name]} for o in ops}
    for _ in range(len(ops)):
        ranked: list[tuple[int, pr.Op, CutCandidate]] = []
        for op in ops:
            c = by_op[op.name][cur[op.name]]
            pg = sum(translayout.tensor_sram_pages(x, machine) for x in c.out_cuts)
            if pg <= 0:
                continue
            alts = [
                a
                for a in domains[op.name]
                if a.topology == c.topology
                and a.loop_mode == "sequential"
                and sum(translayout.tensor_sram_pages(x, machine) for x in a.out_cuts) < pg
                and cf.carry_ok(op, a, clim, machine)
            ]
            if alts:
                best_a = min(alts, key=lambda a: (a.sram_pages, a.cp_us(), a.name))
                ranked.append((pg, op, best_a))
        if not ranked:
            return None
        _, op, alt = max(ranked, key=lambda r: (r[0], -r[2].cp_us()))
        cur[op.name] = alt.name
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
