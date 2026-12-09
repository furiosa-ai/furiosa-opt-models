"""Order-invariant concurrent-block transition via ancestor clocks + Jackson LB (TCB)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.program import Op, TensorSpec
from ...machine.spec import Machine
from .dag_order import blk_ancestors, jackson_engine_lb
from .timeline_block_ops import eval_group_inputs, precache_block_ext
from .timeline_state import AbsState, BridgeSteps, CutGroup, CutKey, PortRes, ReadyMap, cap_states


def step_concurrent_block(
    blk: list[int],
    unrolled: Sequence[tuple[Op, str]],
    op_groups: Mapping[str, list[CutGroup]],
    states: list[AbsState],
    ctx: tuple[
        set[int],
        tuple[int, ...],
        Mapping[int, TensorSpec],
        Machine,
        Mapping[int, int],
        Mapping[int, int],
        dict[tuple[CutKey, CutKey], BridgeSteps | None],
    ],
    next_live: set[int],
    state_cap: int,
) -> list[AbsState]:
    """Sound order-invariant transition over concurrent block B via ancestor clocks + Jackson."""
    internal, ext_outs, u_tensors, machine, carry_lim, last_use, br_cache = ctx
    max_idx = max(blk)
    anc_lists = blk_ancestors(blk, unrolled)
    blk_ext_cnt: dict[int, int] = {}
    for idx in blk:
        for v in set(unrolled[idx][0].inputs) - internal:
            blk_ext_cnt[v] = blk_ext_cnt.get(v, 0) + 1

    split_pos: int | None = None
    topo_cases: list[str | None] = [None]
    for pos, idx in enumerate(blk):
        tps = sorted({g.topo for g in op_groups.get(unrolled[idx][1], ()) if g.topo})
        if len(tps) > 1:
            split_pos, topo_cases = pos, list(tps)
            break

    op_ext_in, op_ext_out = precache_block_ext(
        blk, unrolled, op_groups, internal, ext_outs, u_tensors, machine
    )
    next_states: list[AbsState] = []
    for t_in, r_in, l_in in states:
        l_live_in = {k: v for k, v in l_in.items() if last_use.get(k[0], -1) > max_idx}
        for tp_case in topo_cases:
            r_data: ReadyMap = {v: dict(m) for v, m in r_in.items()}
            op_jobs: list[list[tuple[float, float] | None]] = []
            op_ends: list[list[float]] = []
            l_out, case_ok = dict(l_live_in), True
            for pos, idx in enumerate(blk):
                op, oname = unrolled[idx]
                anc = anc_lists[pos]
                t_anc = (
                    tuple(
                        max(
                            t_in[e],
                            max((op_ends[a][e] for a in anc), default=t_in[e]),
                            jackson_engine_lb(
                                t_in[e], [j for a in anc if (j := op_jobs[a][e]) is not None]
                            ),
                        )
                        for e in range(5)
                    )
                    if anc
                    else t_in
                )
                op_carry = [
                    (oi, carry_lim[ov]) for oi, ov in enumerate(op.outputs) if ov in carry_lim
                ]
                gs = op_groups.get(oname, ())
                if tp_case is not None and pos == split_pos:
                    gs = [g for g in gs if g.topo == tp_case]
                op_min_w = [float("inf")] * 5
                op_min_r = [float("inf")] * 5
                op_min_end = [float("inf")] * 5
                op_any_zero, op_out_r, op_feas = [False] * 5, {}, False
                ec_i, ec_o = op_ext_in[pos], op_ext_out[pos]
                p_cache: dict[tuple[int, CutKey], PortRes | None] = {}
                for g in gs:
                    if op_carry and any(
                        oi < len(g.out_pg) and g.out_pg[oi] > lim for oi, lim in op_carry
                    ):
                        continue
                    ein_m, eout_m = ec_i.get(g.in_k), ec_o.get(g.out_k)
                    if ein_m is None or eout_m is None:
                        continue
                    inp = eval_group_inputs(
                        op,
                        g,
                        t_in,
                        t_anc,
                        r_data,
                        l_in,
                        l_out,
                        ein_m,
                        blk_ext_cnt,
                        max_idx,
                        last_use,
                        machine,
                        br_cache,
                        p_cache,
                    )
                    if inp is None:
                        continue
                    p_ready, br_w, br_r, br_end = inp
                    for st_comp, out_steps in g.members:
                        op_feas = True
                        cur_t, s_ends = list(t_anc), []
                        w_e, r_e, e_e = list(br_w), list(br_r), list(br_end)
                        for ei, us, deps, ports in st_comp:
                            rd = cur_t[ei]
                            for d in deps:
                                if s_ends[d] > rd:
                                    rd = s_ends[d]
                            for p in ports:
                                pr = p_ready.get(p)
                                if pr is not None and pr > rd:
                                    rd = pr
                            end = rd + us
                            cur_t[ei] = end
                            s_ends.append(end)
                            if us > 0.0:
                                w_e[ei] += us
                                r_e[ei] = min(r_e[ei], rd)
                                e_e[ei] = max(e_e[ei], end)
                        for oi, bsteps in eout_m:
                            dep = s_ends[out_steps[oi]] if st_comp else 0.0
                            for ei, us in bsteps:
                                rd = cur_t[ei] if cur_t[ei] > dep else dep
                                end = rd + us
                                cur_t[ei] = dep = end
                                if us > 0.0:
                                    w_e[ei] += us
                                    r_e[ei] = min(r_e[ei], rd)
                                    e_e[ei] = max(e_e[ei], end)
                        for e in range(5):
                            if w_e[e] <= 0.0:
                                op_any_zero[e] = True
                            else:
                                op_min_w[e] = min(op_min_w[e], w_e[e])
                                op_min_r[e] = min(op_min_r[e], r_e[e])
                                op_min_end[e] = min(op_min_end[e], e_e[e])
                        for oi, ov in enumerate(op.outputs):
                            if oi < len(g.out_c):
                                rt = s_ends[out_steps[oi]] if st_comp else 0.0
                                d_ov = op_out_r.setdefault(ov, {})
                                if g.out_k[oi] not in d_ov or rt < d_ov[g.out_k[oi]][0]:
                                    d_ov[g.out_k[oi]] = (rt, g.out_c[oi])
                if not op_feas:
                    case_ok = False
                    break
                r_data.update(op_out_r)
                op_jobs.append(
                    [
                        (op_min_r[e], op_min_w[e])
                        if (not op_any_zero[e] and 0.0 < op_min_w[e] < float("inf"))
                        else None
                        for e in range(5)
                    ]
                )
                op_ends.append(
                    [
                        op_min_end[e]
                        if (
                            not op_any_zero[e]
                            and 0.0 < op_min_w[e] < float("inf")
                            and op_min_end[e] < float("inf")
                        )
                        else t_in[e]
                        for e in range(5)
                    ]
                )
            if case_ok:
                t_out = tuple(
                    max(
                        t_in[e],
                        max((row[e] for row in op_ends), default=t_in[e]),
                        jackson_engine_lb(
                            t_in[e], [j for row in op_jobs if (j := row[e]) is not None]
                        ),
                    )
                    for e in range(5)
                )
                next_states.append((t_out, {v: r_data[v] for v in next_live if v in r_data}, l_out))
    return cap_states(next_states, next_live, state_cap) if next_states else []
