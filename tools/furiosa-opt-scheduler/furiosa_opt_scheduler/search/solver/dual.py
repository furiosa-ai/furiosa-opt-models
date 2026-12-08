"""Per-engine & CP-chain dual projections with leaf-first message passing and exact sync."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.program import Engine, FrozenMapping, Op, Program
from ...machine.spec import Machine
from ..proof.cert import DualProof
from ..space.bridge import dedup_external_input_bridges, dedup_external_output_bridges, price_bridge
from ..space.cuts import CutCandidate


def _dag_edges(ops: Sequence[Op]) -> list[tuple[str, int, str, int]]:
    prod = {v: (o.name, oi) for o in ops for oi, v in enumerate(o.outputs)}
    return [
        (prod[v][0], prod[v][1], o.name, pi)
        for o in ops
        for pi, v in enumerate(o.inputs)
        if v in prod
    ]


def _peel_order(op_names: Sequence[str], edges: Sequence[tuple[str, int, str, int]]) -> list[str]:
    """Peel degree<=1 leaves before hubs so tree factors stay linear (M4)."""
    adj: dict[str, set[str]] = {n: set() for n in op_names}
    for u, _, v, _ in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    rem, order = set(op_names), []
    while rem:
        leaves = [n for n in op_names if n in rem and len(adj[n] & rem) <= 1]
        pick = leaves[0] if leaves else min(rem, key=lambda n: len(adj[n] & rem))
        order.append(pick)
        rem.remove(pick)
    return order


def _solve_engine_dual(
    eng: Engine,
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    program: Program,
    machine: Machine,
    edges: Sequence[tuple[str, int, str, int]],
) -> tuple[DualProof, dict[str, str], dict[str, dict[str, float]]]:
    internal = {v for o in ops for v in o.outputs}
    ext_c: dict[int, int] = {}
    for o in ops:
        for v in set(o.inputs):
            if v not in internal:
                ext_c[v] = ext_c.get(v, 0) + 1

    adj_u: dict[str, dict[str, float]] = {}
    for o in ops:
        u_map: dict[str, float] = {}
        for c in domains[o.name]:
            ein = dedup_external_input_bridges(o, c.in_cuts, internal, program.tensors, machine)
            eout = dedup_external_output_bridges(
                o, c.out_cuts, program.outputs, program.tensors, machine
            )
            if ein is None or eout is None:
                u_map[c.name] = float("inf")
            else:
                u_map[c.name] = (
                    c.engine_us(eng)
                    + sum(bc.engine_us(eng) for _, vid, bc in ein if ext_c.get(vid, 0) == 1)
                    + sum(bc.engine_us(eng) for _, _, bc in eout)
                )
        adj_u[o.name] = u_map

    ec_map: dict[tuple[str, int, str, int], dict[tuple[str, str], float]] = {}
    in_edges: dict[str, list[tuple[str, int, int]]] = {o.name: [] for o in ops}
    for u, po, v, pi in edges:
        in_edges[v].append((u, po, pi))
        ec: dict[tuple[str, str], float] = {}
        for cu in domains[u]:
            if po >= len(cu.out_cuts):
                continue
            for cv in domains[v]:
                if pi < len(cv.in_cuts):
                    bc = price_bridge(cu.out_cuts[po], cv.in_cuts[pi], machine)
                    if bc is not None:
                        ec[(cu.name, cv.name)] = bc.engine_us(eng)
        ec_map[(u, po, v, pi)] = ec

    _ = _peel_order([o.name for o in ops], edges)
    pots: dict[tuple[str, str], dict[str, float]] = {}
    for o in ops:
        for u, po, pi in in_edges[o.name]:
            if (u, o.name) in pots:
                continue
            ec = ec_map[(u, po, o.name, pi)]
            phi = {
                cv.name: -min(
                    (ec[(cu.name, cv.name)] for cu in domains[u] if (cu.name, cv.name) in ec),
                    default=0.0,
                )
                for cv in domains[o.name]
            }
            pots[(u, o.name)] = phi
            for k, val in phi.items():
                adj_u[o.name][k] -= val

    # Exact dual sync (M4): compute verified LB directly from pots.
    total, seed = 0.0, {}
    for o in ops:
        best_c = min(domains[o.name], key=lambda c: adj_u[o.name][c.name])
        seed[o.name] = best_c.name
        total += adj_u[o.name][best_c.name]
    for u, po, v, pi in edges:
        phi = pots.get((u, v), {})
        ec = ec_map[(u, po, v, pi)]
        total += min((w + phi.get(cvn, 0.0) for (_, cvn), w in ec.items()), default=0.0)

    pot_t = tuple((u, v, FrozenMapping(m)) for (u, v), m in pots.items())
    return DualProof(eng.value, max(0.0, total), pot_t), seed, adj_u


def _solve_cp_dual(
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    program: Program,
    machine: Machine,
    edges: Sequence[tuple[str, int, str, int]],
) -> tuple[DualProof | None, dict[str, str]]:
    if not ops:
        return None, {}
    op_map = {o.name: o for o in ops}
    internal = {v for o in ops for v in o.outputs}
    in_adj: dict[str, list[tuple[str, int, int]]] = {o.name: [] for o in ops}
    for u, po, v, pi in edges:
        in_adj[v].append((u, po, pi))

    dist: dict[str, float] = {}
    prev: dict[str, tuple[str, int, int] | None] = {}
    for o in ops:
        base_d = min((c.cp_us() for c in domains[o.name]), default=0.0)
        best_d, best_p = base_d, None
        for u, po, pi in in_adj[o.name]:
            if dist.get(u, 0.0) + base_d > best_d:
                best_d, best_p = dist.get(u, 0.0) + base_d, (u, po, pi)
        dist[o.name], prev[o.name] = best_d, best_p

    chain_ops: list[str] = []
    chain_e: list[tuple[int, int]] = []
    cur: str | None = max(ops, key=lambda o: dist[o.name]).name
    while cur is not None:
        chain_ops.append(cur)
        pr = prev.get(cur)
        if pr is not None:
            chain_e.append((pr[1], pr[2]))
            cur = pr[0]
        else:
            cur = None
    chain_ops.reverse()
    chain_e.reverse()

    n_p = len(chain_ops)
    ports = [
        (chain_e[i - 1][1] if i > 0 else 0, chain_e[i][0] if i < n_p - 1 else 0) for i in range(n_p)
    ]
    nc_list: list[dict[str, float]] = []
    for i, (oname, (pin, pout)) in enumerate(zip(chain_ops, ports, strict=True)):
        o = op_map[oname]
        nc: dict[str, float] = {}
        for c in domains[oname]:
            ein = dedup_external_input_bridges(o, c.in_cuts, internal, program.tensors, machine)
            eout = dedup_external_output_bridges(
                o, c.out_cuts, program.outputs, program.tensors, machine
            )
            if ein is None or eout is None:
                nc[c.name] = float("inf")
            elif n_p == 1:
                ein_m = {p: bc.cp_us for p, _, bc in ein}
                in_t = max(
                    (ein_m.get(p, 0.0) + c.tail_delay(p) for p in range(len(o.inputs))), default=0.0
                )
                out_t = max((c.source_to_out(p) + bc.cp_us for p, _, bc in eout), default=0.0)
                nc[c.name] = max(c.cp_us(), in_t, out_t)
            elif i == 0:
                val = c.source_to_out(pout)
                for p, _, bc in ein:
                    if p == pin:
                        val = max(val, bc.cp_us + c.io_delay(pin, pout))
                nc[c.name] = val
            elif i == n_p - 1:
                out_t = max((c.io_delay(pin, p) + bc.cp_us for p, _, bc in eout), default=0.0)
                nc[c.name] = max(c.tail_delay(pin), out_t)
            else:
                nc[c.name] = c.io_delay(pin, pout)
        nc_list.append(nc)

    dp: list[dict[str, float]] = [dict(nc_list[0])]
    back: list[dict[str, str]] = [{}]
    pots: list[tuple[str, str, FrozenMapping[str, float]]] = []
    for i in range(1, n_p):
        u, v = chain_ops[i - 1], chain_ops[i]
        po, pi = ports[i - 1][1], ports[i][0]
        cur_dp, cur_bk, phi = {}, {}, {}
        u_min = min(dp[i - 1].values())
        for cv in domains[v]:
            bv, bu = float("inf"), domains[u][0].name
            for cu in domains[u]:
                bc = price_bridge(cu.out_cuts[po], cv.in_cuts[pi], machine)
                if bc is not None and dp[i - 1][cu.name] + bc.cp_us < bv:
                    bv, bu = dp[i - 1][cu.name] + bc.cp_us, cu.name
            phi[cv.name] = -(bv - u_min) if bv < float("inf") else 0.0
            cur_dp[cv.name] = bv + nc_list[i][cv.name]
            cur_bk[cv.name] = bu
        dp.append(cur_dp)
        back.append(cur_bk)
        pots.append((u, v, FrozenMapping(phi)))

    pot_m = {(u, v): m for u, v, m in pots}
    lb = sum(
        min(
            nc_list[i][c.name] - (pot_m[(chain_ops[i - 1], on)].get(c.name, 0.0) if i > 0 else 0.0)
            for c in domains[on]
        )
        for i, on in enumerate(chain_ops)
    )
    for i in range(n_p - 1):
        u, v = chain_ops[i], chain_ops[i + 1]
        po, pi = ports[i][1], ports[i + 1][0]
        phi = pot_m[(u, v)]
        lb += min(
            (
                bc.cp_us + phi.get(cv.name, 0.0)
                for cu in domains[u]
                for cv in domains[v]
                if (bc := price_bridge(cu.out_cuts[po], cv.in_cuts[pi], machine)) is not None
            ),
            default=0.0,
        )

    seed = {o.name: min(domains[o.name], key=lambda c: c.cp_us()).name for o in ops}
    seed[chain_ops[-1]] = min(dp[-1], key=lambda k: dp[-1][k])
    for i in range(n_p - 1, 0, -1):
        seed[chain_ops[i - 1]] = back[i][seed[chain_ops[i]]]
    return DualProof("cp", max(0.0, lb), tuple(pots), tuple(chain_ops), tuple(ports)), seed


def compute_duals(
    program: Program,
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
) -> tuple[
    dict[str, float],
    tuple[DualProof, ...],
    list[dict[str, str]],
    dict[str, dict[str, dict[str, float]]],
]:
    edges = _dag_edges(ops)
    engine_lbs: dict[str, float] = {}
    proofs: list[DualProof] = []
    seeds: list[dict[str, str]] = []
    adj_tables: dict[str, dict[str, dict[str, float]]] = {}
    for eng in (Engine.MAIN, Engine.DMA, Engine.COLLECTIVE):
        dp, seed, adj = _solve_engine_dual(eng, ops, domains, program, machine, edges)
        engine_lbs[eng.value], adj_tables[eng.value] = dp.claimed_lb_us, adj
        proofs.append(dp)
        seeds.append(seed)
    cp_d, cp_s = _solve_cp_dual(ops, domains, program, machine, edges)
    if cp_d is not None:
        engine_lbs["cp"] = cp_d.claimed_lb_us
        proofs.append(cp_d)
        seeds.append(cp_s)
    return engine_lbs, tuple(proofs), seeds, adj_tables
