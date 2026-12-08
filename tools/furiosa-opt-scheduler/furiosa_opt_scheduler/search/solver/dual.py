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


def _group_in_cuts(cands: Sequence[CutCandidate], port: int) -> dict[object, list[str]]:
    out: dict[object, list[str]] = {}
    for c in cands:
        if port < len(c.in_cuts):
            out.setdefault(c.in_cuts[port], []).append(c.name)
    return out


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
        for v in set(o.inputs) - internal:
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

    in_edges: dict[str, list[tuple[str, int, int]]] = {o.name: [] for o in ops}
    cut_ec: dict[tuple[str, int, str, int], dict[tuple[object, object], float]] = {}
    u_cuts_m: dict[tuple[str, int], set[object]] = {}
    v_cuts_m: dict[tuple[str, int], dict[object, list[str]]] = {}
    for u, po, v, pi in edges:
        in_edges[v].append((u, po, pi))
        if (u, po) not in u_cuts_m:
            u_cuts_m[(u, po)] = {cu.out_cuts[po] for cu in domains[u] if po < len(cu.out_cuts)}
        if (v, pi) not in v_cuts_m:
            v_cuts_m[(v, pi)] = _group_in_cuts(domains[v], pi)
        cut_ec[(u, po, v, pi)] = {
            (uc, vc): bc.engine_us(eng)
            for uc in u_cuts_m[(u, po)]
            for vc in v_cuts_m[(v, pi)]
            if (bc := price_bridge(uc, vc, machine)) is not None  # type: ignore[arg-type]
        }

    pots: dict[tuple[str, str], dict[str, float]] = {}
    for o in ops:
        for u, po, pi in in_edges[o.name]:
            if (u, o.name) in pots:
                continue
            cec = cut_ec[(u, po, o.name, pi)]
            phi: dict[str, float] = {}
            for vc, ns in v_cuts_m[(o.name, pi)].items():
                mb = min(
                    (cec[(uc, vc)] for uc in u_cuts_m[(u, po)] if (uc, vc) in cec), default=0.0
                )
                phi.update(dict.fromkeys(ns, -mb))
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
        phi, cec = pots.get((u, v), {}), cut_ec[(u, po, v, pi)]
        vc_min = {vc: min(phi.get(n, 0.0) for n in ns) for vc, ns in v_cuts_m[(v, pi)].items()}
        total += min((w + vc_min[vc] for (_, vc), w in cec.items()), default=0.0)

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
        if pr is None:
            break
        chain_e.append((pr[1], pr[2]))
        cur = pr[0]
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
                in_t = max(
                    (bc.cp_us + c.io_delay(pin, pout) for p, _, bc in ein if p == pin), default=0.0
                )
                nc[c.name] = max(c.source_to_out(pout), in_t)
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
        best_u: dict[object, tuple[float, str]] = {}
        for cu in domains[u]:
            uc = cu.out_cuts[po]
            dv = dp[i - 1][cu.name]
            if uc not in best_u or dv < best_u[uc][0]:
                best_u[uc] = (dv, cu.name)
        vc_map = _group_in_cuts(domains[v], pi)
        cur_dp, cur_bk, phi = {}, {}, {}
        for vc, cv_names in vc_map.items():
            bv, bu, mbc = float("inf"), domains[u][0].name, float("inf")
            for uc, (dv, cun) in best_u.items():
                bc = price_bridge(uc, vc, machine)  # type: ignore[arg-type]
                if bc is not None:
                    mbc = min(mbc, bc.cp_us)
                    if dv + bc.cp_us < bv:
                        bv, bu = dv + bc.cp_us, cun
            pv = -mbc if mbc < float("inf") else 0.0
            for cvn in cv_names:
                phi[cvn], cur_dp[cvn], cur_bk[cvn] = pv, bv + nc_list[i][cvn], bu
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
        u, v, po, pi = chain_ops[i], chain_ops[i + 1], ports[i][1], ports[i + 1][0]
        phi = pot_m[(u, v)]
        u_cuts = {cu.out_cuts[po] for cu in domains[u]}
        v_min = {
            vc: min(phi.get(n, 0.0) for n in ns)
            for vc, ns in _group_in_cuts(domains[v], pi).items()
        }
        lb += min(
            (
                bc.cp_us + pv
                for uc in u_cuts
                for vc, pv in v_min.items()
                if (bc := price_bridge(uc, vc, machine)) is not None  # type: ignore[arg-type]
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
    proofs, seeds = [], []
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
