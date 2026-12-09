"""Independent TCB multi-state monotone timeline lower bound (ZERO solver imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.program import Op, Program, TensorSpec
from ...machine.spec import Machine
from ..space import bridge as br
from ..space.cuts import CutCandidate
from . import cert as ct
from .dag_order import series_blocks
from .replay import unroll_nodes
from .timeline_dag_lb import step_concurrent_block
from .timeline_state import (
    AbsState,
    BridgeSteps,
    CutGroup,
    CutKey,
    LoadedMap,
    ReadyMap,
    build_groups,
    cap_states,
    compile_bridge,
    join_loaded,
    run_bridge,
)

_TOL = 1e-4

StepCtx = tuple[
    set[int],
    tuple[int, ...],
    Mapping[int, TensorSpec],
    Machine,
    Mapping[int, int],
    Mapping[int, int],
    dict[tuple[CutKey, CutKey], BridgeSteps | None],
]


def _step_singleton(
    idx: int,
    op: Op,
    groups: Sequence[CutGroup],
    states: list[AbsState],
    ctx: StepCtx,
    next_live: set[int],
    state_cap: int,
) -> list[AbsState]:
    internal, ext_outs, u_tensors, machine, carry_lim, last_use, br_cache = ctx
    op_carry = [(oi, carry_lim[ov]) for oi, ov in enumerate(op.outputs) if ov in carry_lim]
    out_pos = {ov: oi for oi, ov in enumerate(op.outputs)}
    ein_c: dict[tuple[CutKey, ...], dict[tuple[int, CutKey], BridgeSteps] | None] = {}
    eout_c: dict[tuple[CutKey, ...], tuple[tuple[int, BridgeSteps], ...] | None] = {}
    buckets: dict[tuple[int, tuple[str, ...], str], tuple[list[float], ReadyMap, LoadedMap]] = {}

    for si_p, (t_in, r_in, l_in) in enumerate(states):
        l_live = {k: v for k, v in l_in.items() if last_use.get(k[0], -1) > idx}
        for g in groups:
            if op_carry and any(oi < len(g.out_pg) and g.out_pg[oi] > lim for oi, lim in op_carry):
                continue
            if g.in_k not in ein_c:
                ein = br.dedup_external_input_bridges(op, g.in_c, internal, u_tensors, machine)
                ein_c[g.in_k] = (
                    None
                    if ein is None
                    else {(v, g.in_k[p]): compile_bridge(b.steps) for p, v, b in ein}
                )
            if g.out_k not in eout_c:
                eout = br.dedup_external_output_bridges(op, g.out_c, ext_outs, u_tensors, machine)
                eout_c[g.out_k] = (
                    None
                    if eout is None
                    else tuple((out_pos[v], compile_bridge(b.steps)) for _, v, b in eout)
                )
            ein_m, eout_m = ein_c[g.in_k], eout_c[g.out_k]
            if ein_m is None or eout_m is None:
                continue
            base_t, p_ready, local_l = list(t_in), {}, {}
            new_l: LoadedMap | None = None
            feasible = True
            for p, vid in enumerate(op.inputs):
                if p >= len(g.in_c):
                    continue
                dst, dk = g.in_c[p], g.in_k[p]
                if vid in r_in:
                    best_p, any_ok, min_t = float("inf"), False, [float("inf")] * 5
                    for sk, (rt, s_cut) in r_in[vid].items():
                        ck = (sk, dk)
                        if ck not in br_cache:
                            bc = br.price_bridge(s_cut, dst, machine)
                            br_cache[ck] = None if bc is None else compile_bridge(bc.steps)
                        bsteps = br_cache[ck]
                        if bsteps is None:
                            continue
                        any_ok = True
                        t_tmp = list(base_t) if bsteps else base_t
                        cd = run_bridge(t_tmp, rt, bsteps) if bsteps else rt
                        best_p = min(best_p, cd)
                        for e in range(5):
                            min_t[e] = min(min_t[e], t_tmp[e])
                    if not any_ok:
                        feasible = False
                        break
                    base_t, p_ready[p] = min_t, best_p
                else:
                    ek = (vid, dk)
                    if ek in local_l or ek in l_in:
                        p_ready[p] = local_l[ek] if ek in local_l else l_in[ek]
                    elif ek in ein_m:
                        cd = run_bridge(base_t, 0.0, ein_m[ek])
                        local_l[ek] = p_ready[p] = cd
                        if last_use.get(vid, -1) > idx:
                            new_l = dict(l_live) if new_l is None else new_l
                            new_l[ek] = min(new_l.get(ek, cd), cd)
            if not feasible:
                continue
            bkey, cand_l = (si_p, g.out_sp, g.topo), (new_l if new_l is not None else l_live)
            for st_comp, out_steps in g.members:
                cur_t, s_ends = list(base_t), []
                for ei, us, deps, ports in st_comp:
                    rd = cur_t[ei]
                    for d in deps:
                        if s_ends[d] > rd:
                            rd = s_ends[d]
                    for p in ports:
                        pr = p_ready.get(p)
                        if pr is not None and pr > rd:
                            rd = pr
                    cur_t[ei] = rd + us
                    s_ends.append(cur_t[ei])
                for oi, bsteps in eout_m:
                    run_bridge(cur_t, s_ends[out_steps[oi]] if st_comp else 0.0, bsteps)
                bk = buckets.get(bkey)
                if bk is None:
                    r_new: ReadyMap = {v: dict(r_in[v]) for v in next_live if v in r_in}
                    for oi, ov in enumerate(op.outputs):
                        if ov in next_live and oi < len(g.out_c):
                            rt = s_ends[out_steps[oi]] if st_comp else 0.0
                            r_new[ov] = {g.out_k[oi]: (rt, g.out_c[oi])}
                    buckets[bkey] = (cur_t, r_new, cand_l)
                else:
                    bt, br_m, bl = bk
                    for e in range(5):
                        if cur_t[e] < bt[e]:
                            bt[e] = cur_t[e]
                    for oi, ov in enumerate(op.outputs):
                        if ov in next_live and oi < len(g.out_c):
                            rt = s_ends[out_steps[oi]] if st_comp else 0.0
                            d_ov = br_m.setdefault(ov, {})
                            if g.out_k[oi] not in d_ov or rt < d_ov[g.out_k[oi]][0]:
                                d_ov[g.out_k[oi]] = (rt, g.out_c[oi])
                    if cand_l is not bl:
                        buckets[bkey] = (bt, br_m, join_loaded(bl, cand_l))
    if not buckets:
        return []
    return cap_states([(tuple(b[0]), b[1], b[2]) for b in buckets.values()], next_live, state_cap)


def compute_timeline_lb(
    program: Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    state_cap: int = 16,
    order_mode: str = "dag",
) -> float:
    """Sound multi-state monotone timeline LB (`order_mode='dag'` is order-invariant)."""
    nvid = [max(program.tensors, default=0) + 1000]
    vmap = {v: v for v in program.inputs}
    orig_of: dict[int, int] = {}
    unrolled: list[tuple[Op, str]] = []
    cross: list[tuple[int, int]] = []
    carries: list[tuple[int, int, str]] = []
    spans: list[tuple[int, int]] = []
    unroll_nodes(program.nodes, vmap, nvid, orig_of, unrolled, cross, carries, spans)
    if not unrolled:
        return 0.0
    ext_outs = tuple(vmap.get(v, v) for v in program.outputs)
    u_tensors = {
        **program.tensors,
        **{nv: program.tensors[ov] for nv, ov in orig_of.items() if ov in program.tensors},
    }
    internal = {v for op, _ in unrolled for v in op.outputs}
    carry_lim: dict[int, int] = {}
    for co_v, max_p, _ in carries:
        carry_lim[co_v] = min(carry_lim.get(co_v, max_p), max_p)
    last_use = {v: i for i, (op, _) in enumerate(unrolled) for v in op.inputs}
    op_groups = build_groups(domains, machine)
    br_cache: dict[tuple[CutKey, CutKey], BridgeSteps | None] = {}
    ctx: StepCtx = (internal, ext_outs, u_tensors, machine, carry_lim, last_use, br_cache)
    blocks = (
        [blk for s, e in spans for blk in series_blocks(unrolled[s:e], s)]
        if order_mode == "dag"
        else [[i] for i in range(len(unrolled))]
    )
    states: list[AbsState] = [((0.0, 0.0, 0.0, 0.0, 0.0), {}, {})]
    live: set[int] = set()
    for blk in blocks:
        max_idx = max(blk)
        blk_outs = {ov for idx in blk for ov in unrolled[idx][0].outputs}
        next_live = {v for v in live if last_use.get(v, -1) > max_idx} | {
            ov for ov in blk_outs if last_use.get(ov, -1) > max_idx
        }
        if len(blk) == 1:
            idx = blk[0]
            op, oname = unrolled[idx]
            states = _step_singleton(
                idx, op, op_groups.get(oname, ()), states, ctx, next_live, state_cap
            )
        else:
            states = step_concurrent_block(
                blk, unrolled, op_groups, states, ctx, next_live, state_cap
            )
        if not states:
            return 0.0
        live = next_live
    return min(max(s[0]) for s in states)


def verify_timeline_dual(
    dual: ct.DualProof,
    program: Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    order_mode: str = "dag",
) -> tuple[bool, float, str]:
    """Independently verify a timeline lower-bound dual proof inside the TCB."""
    eff_mode = "fixed" if (dual.mode == "timeline_fixed" or order_mode == "fixed") else "dag"
    lb = compute_timeline_lb(program, domains, machine, order_mode=eff_mode)
    ok = lb + _TOL >= dual.claimed_lb_us
    return ok, lb, "" if ok else f"timeline dual claimed {dual.claimed_lb_us:.4f} > {lb:.4f}"
