"""Stage 2 of the 2-stage hierarchical solver: exact outer-layer boundary & weight placement."""

from __future__ import annotations

from ...cost.duration import MemoryContention, duration
from ...cost.events import Shape
from ...cost.transfer_synth import synth_op_items
from ...ir.schedule import ir as sc
from ...ir.schedule import rewrite as rw
from ...ir.schedule.rewrite.common import collect_defs, collect_ops, collect_uses
from ...ir.visa.ir import VisaIr
from ...machine import Compiler, Machine
from ...optimization.csp.boundary import BoundaryProblem, solve_boundary_cpsat
from ...result import Derivation, Err, Ok, Result
from ..certificate import envelope_bounds
from ..program.law import ResourceId
from ..program.price import item_engines, price_items
from ..space import legality as leg
from ..space.proof import Envelope
from .hier_inner import InnerFoldResult

__all__ = ["op_dm_bytes", "op_vrf_bytes", "price_outer_op", "solve_outer_layer"]


def op_vrf_bytes(ir: sc.ScheduleIr, op: sc.Op) -> int:
    """Returns per-slice VRF bytes produced by `op`."""
    tot = 0
    for v in op.outs:
        vt = ir.values.get(v)
        if isinstance(vt, sc.Vrf):
            tot += vt.slice_size()
        elif isinstance(vt, sc.Scaled) and isinstance(vt.scale, sc.Vrf):
            tot += vt.scale.slice_size()
    return tot


def op_dm_bytes(ir: sc.ScheduleIr, op: sc.Op) -> int:
    """Returns per-slice DM bytes produced by `op`."""
    tot = 0
    for v in op.outs:
        vt = ir.values.get(v)
        if isinstance(vt, sc.Dm):
            tot += vt.slice_size()
        elif isinstance(vt, sc.Scaled):
            if isinstance(vt.data, sc.Dm):
                tot += vt.data.slice_size()
            if isinstance(vt.scale, sc.Dm):
                tot += vt.scale.slice_size()
    return tot


def price_outer_op(
    op: sc.Op,
    ir: sc.ScheduleIr,
    visa: VisaIr,
    shape: Shape,
    target: tuple[Machine, Compiler],
) -> tuple[int, frozenset[ResourceId], int, int]:
    """Returns `(duration_ticks, excl_engines, slice_dm_scratch, slice_vrf_scratch)`."""
    mach, comp = target
    ow = visa.work_for(op.id, op.origin)
    ext = dict(shape.axes)
    in_l = {a.val: ir.values[a.val] for a in op.args if isinstance(a, sc.Val)}
    out_vt = ir.values[op.outs[0]] if op.outs else sc.Opaque(rust_type="unit")
    items = ow.items if ow is not None and ow.items else ()
    if not items or op.is_transfer:
        synth = synth_op_items(op, in_l, out_vt, op.method, (ext, mach))
        if synth:
            items = synth
    ratio = 1.0
    if ow is not None and ow.axes and items is ow.items:
        vals = (*in_l.values(), out_vt)
        cur_ax: dict[str, int] = {}
        for v in vals:
            if not isinstance(v, sc.Hbm | sc.Opaque):
                for sk, sv in v.axis_sizes().items():
                    cur_ax[sk] = max(cur_ax.get(sk, 0), sv)
        for sk, tgt in cur_ax.items():
            if (ref := ow.axes.get(sk, 0)) > 0 and tgt != ref:
                ratio *= tgt / ref
    dur = price_items(items, ratio, 1, op.method, (mach, comp))
    if not items and ow is not None and ow.items:
        dur = duration(ow.items[0], MemoryContention.UNCONTENDED, mach, comp)
    engs = item_engines(items, op.method)
    scr_dm = ow.scratch.slice_dm if ow is not None else 0
    scr_vrf = ow.scratch.vrf if ow is not None else 0
    return max(1, dur.upper.to_ticks()), engs, scr_dm, scr_vrf


def solve_outer_layer(
    deriv: Derivation[sc.ScheduleIr, rw.Rewrite],
    inner_res: tuple[InnerFoldResult, ...],
    visa: VisaIr,
    env: Envelope,
    target: tuple[Machine, Compiler],
) -> Result[Derivation[sc.ScheduleIr, rw.Rewrite], str]:
    """Schedules peeled prologues, epilogues, weights, and `1+n+1` around locked steady `Fold`s."""
    mach, comp = target
    bounds = envelope_bounds(env)
    shape = env.corners()[0]
    ir = deriv.value
    outer_f = next((st for st in ir.body if isinstance(st, sc.Fold)), None)
    if outer_f is None:
        return Err("missing outer Fold")
    stmts = outer_f.body
    ctrls = [st for st in stmts if isinstance(st, sc.Fold)]
    direct_ops = [st for st in stmts if isinstance(st, sc.Op)]
    if len(ctrls) != len(inner_res) or not direct_ops:
        return Err("inner fold count mismatch")

    n_ops, n_f = len(direct_ops), len(ctrls)
    op_idx = {op.id: i for i, op in enumerate(direct_ops)}
    node_dur: list[int] = []
    node_engs: list[frozenset[int]] = []
    big_dm_lim = leg.large_dm_scratch_limit(mach)
    vrf_half = leg.vrf_half_cap(mach)
    big_dm_nodes: set[int] = set()
    big_vrf_nodes: set[int] = set()
    for i, op in enumerate(direct_ops):
        d_t, engs, scr_dm, scr_vrf = price_outer_op(op, ir, visa, shape, (mach, comp))
        node_dur.append(d_t)
        node_engs.append(frozenset(int(r) for r in engs))
        if scr_dm > big_dm_lim:
            big_dm_nodes.add(i)
        if scr_vrf > vrf_half:
            big_vrf_nodes.add(i)
    excl_ids = (
        int(ResourceId.MAIN),
        int(ResourceId.SUB),
        int(ResourceId.TDMA),
        int(ResourceId.PDMA),
        int(ResourceId.PCIE),
        int(ResourceId.SWITCH),
    )
    all_excl = frozenset(excl_ids)
    for k, ir_k in enumerate(inner_res):
        node_dur.append(max(1, ir_k.period_ticks))
        node_engs.append(all_excl)
        f_vrf = max(
            (
                ow.scratch.vrf
                for iop in collect_ops(ctrls[k].body)
                if (ow := visa.work_for(iop.id, iop.origin)) is not None
            ),
            default=0,
        )
        if f_vrf >= vrf_half:
            big_vrf_nodes.add(n_ops + k)
    n_tot = n_ops + n_f

    prod_of: dict[sc.ValId, int] = {}
    root_of: dict[sc.ValId, sc.ValId] = {}
    last_w: dict[sc.ValId, int] = {}
    readers: dict[sc.ValId, list[int]] = {}
    edges: set[tuple[int, int]] = set()

    def add_e(u: int, v: int) -> None:
        if u != v:
            edges.add((u, v))

    ctrl_i = 0
    for st in stmts:
        if isinstance(st, sc.Empty):
            root_of[st.out] = st.out
        elif isinstance(st, sc.Op):
            u = op_idx[st.id]
            aliased = frozenset(ai for ai, _ in st.aliases)
            for a_i, a in enumerate(st.args):
                if not isinstance(a, sc.Val):
                    continue
                if (p := prod_of.get(a.val)) is not None:
                    add_e(p, u)
                buf = root_of.get(a.val, a.val)
                if (w := last_w.get(buf)) is not None:
                    add_e(w, u)
                if a_i not in aliased:
                    readers.setdefault(buf, []).append(u)
            for ai, oi in st.aliases:
                if ai < len(st.args) and isinstance(arg := st.args[ai], sc.Val):
                    buf = root_of.get(arg.val, arg.val)
                    for r in readers.get(buf, ()):
                        add_e(r, u)
                    if (w := last_w.get(buf)) is not None:
                        add_e(w, u)
                    readers[buf], last_w[buf] = [], u
                    if oi < len(st.outs):
                        root_of[st.outs[oi]] = buf
            for o in st.outs:
                prod_of[o] = u
                root_of.setdefault(o, o)
                last_w.setdefault(root_of[o], u)
        elif isinstance(st, sc.Fold):
            u = n_ops + ctrl_i
            ctrl_i += 1
            for v in collect_uses((st,)):
                if (p := prod_of.get(v)) is not None:
                    add_e(p, u)
                buf = root_of.get(v, v)
                if (w := last_w.get(buf)) is not None:
                    add_e(w, u)
                readers.setdefault(buf, []).append(u)
            for c in st.carries:
                buf = root_of.get(c.init, c.init)
                for r in readers.get(buf, ()):
                    add_e(r, u)
                if (w := last_w.get(buf)) is not None:
                    add_e(w, u)
                readers[buf], last_w[buf] = [], u
                root_of[c.out] = buf
                prod_of[c.out] = u
            for v in collect_defs((st,)):
                prod_of.setdefault(v, u)

    for k in range(n_f - 1):
        add_e(n_ops + k, n_ops + k + 1)

    adj: dict[int, list[int]] = {i: [] for i in range(n_tot)}
    for u, v in edges:
        adj[u].append(v)

    def reach(src: int) -> set[int]:
        seen: set[int] = set()
        stk = list(adj[src])
        while stk:
            cur_n = stk.pop()
            if cur_n not in seen:
                seen.add(cur_n)
                stk.extend(adj[cur_n])
        return seen

    rep_dm_lim = leg.max_replicated_weight_dm(mach)
    for b_id in sorted(big_dm_nodes):
        r_big = reach(b_id)
        for i, op in enumerate(direct_ops):
            if i == b_id or i in r_big or b_id in reach(i):
                continue
            if op_dm_bytes(ir, op) <= rep_dm_lim:
                continue
            cons_n = [v for u, v in edges if u == i]
            if cons_n and all(c in r_big for c in cons_n):
                add_e(b_id, i)

    ext_in = frozenset(ir.inputs)
    layers_n = bounds.get(outer_f.axis, 1)
    post_big_vals: set[sc.ValId] = set()
    for b_id in big_dm_nodes:
        for r_n in reach(b_id):
            if r_n < n_ops:
                post_big_vals.update(a.val for a in direct_ops[r_n].args if isinstance(a, sc.Val))
            else:
                post_big_vals.update(collect_uses((ctrls[r_n - n_ops],)))
    wt_nodes = [
        i
        for i, op in enumerate(direct_ops)
        if op.is_transfer
        and not op.aliases
        and all(a.val in ext_in for a in op.args if isinstance(a, sc.Val))
        and not any(isinstance(ir.values[v], sc.Hbm | sc.Vrf) for v in op.outs)
    ]
    shiftable: set[int] = set()
    if layers_n >= 2:
        for i in wt_nodes:
            if not (set(direct_ops[i].outs) & post_big_vals):
                shiftable.add(i)

    reach_cache = {n: reach(n) for n in range(n_tot)}

    def comp_cons(w_i: int) -> tuple[int, ...]:
        direct = [v for u, v in edges if u == w_i]
        out_c: set[int] = set()
        for c in direct:
            if c >= n_ops or not direct_ops[c].is_transfer:
                out_c.add(c)
            else:
                out_c.update(v for u, v in edges if u == c)
        return tuple(sorted(out_c))

    wt_cons = {i: tuple(v for u, v in edges if u == i) for i in wt_nodes}
    for i in wt_nodes:
        if i in shiftable or not wt_cons[i]:
            continue
        r_i = {n for c in wt_cons[i] for n in (reach_cache[c] | {c})}
        for j in wt_nodes:
            if i == j or j in shiftable or not wt_cons[j]:
                continue
            if all(c in r_i for c in wt_cons[j]) and not any(
                c in reach_cache[c2] for c in wt_cons[i] for c2 in wt_cons[j]
            ):
                add_e(i, j)

    non_straddle: list[tuple[int, tuple[int, ...], int]] = []
    for b_id in sorted(big_vrf_nodes):
        r_big = reach_cache[b_id]
        for i, op in enumerate(direct_ops):
            if i == b_id or op_vrf_bytes(ir, op) <= 0:
                continue
            cons_i = tuple(sorted({v for u, v in edges if u == i}))
            if not cons_i or b_id in cons_i:
                continue
            if b_id in reach_cache[i]:
                for c in cons_i:
                    if c != b_id and c not in r_big and b_id not in reach_cache[c]:
                        add_e(c, b_id)
            elif any(c in r_big for c in cons_i):
                add_e(b_id, i)
            elif not any(b_id in reach_cache[c] for c in cons_i):
                non_straddle.append((i, cons_i, b_id))

    shift_after: list[tuple[int, int]] = []
    for sh_i in sorted(shiftable):
        for b_id in sorted(big_dm_nodes):
            if b_id != sh_i:
                shift_after.append((sh_i, b_id))
        for w_j in wt_nodes:
            if w_j != sh_i and w_j not in shiftable:
                shift_after.append((sh_i, w_j))

    prob = BoundaryProblem(
        durations=tuple(node_dur),
        engines=tuple(node_engs),
        edges=tuple(sorted(edges)),
        shiftable=frozenset(shiftable),
        engine_ids=excl_ids,
        non_straddle=tuple(non_straddle),
        shift_after=tuple(shift_after),
    )
    bsol = solve_boundary_cpsat(prob, budget_s=4.0)
    if bsol is None:
        return Err("outer boundary CP-SAT failed")

    st_vals = bsol.starts
    f_sts = [st_vals[n_ops + k] for k in range(n_f)]
    sh_chosen = tuple((direct_ops[i].id, 1) for i in sorted(bsol.shifted))

    def step_rule(rule: rw.Rewrite) -> sc.Violation | None:
        nonlocal deriv
        match deriv.step(rule, lambda cur: rw.apply(cur, rule, mach, bounds)):
            case Ok(nxt):
                deriv = nxt
                return None
            case Err(viol):
                return viol

    ctrl_slots_list: list[tuple[sc.OpId, int]] = []
    op_slot_of: dict[sc.OpId, int] = {}
    for i, op in enumerate(direct_ops):
        sl = sum(1 for fs in f_sts if st_vals[i] >= fs)
        op_slot_of[op.id] = sl
        ctrl_slots_list.append((op.id, sl))
    shifted_idx = bsol.shifted
    if shifted_idx:
        pre_slots = tuple(
            (direct_ops[i].id, 0 if i in shifted_idx else op_slot_of[direct_ops[i].id])
            for i in range(n_ops)
        )
        pre_ord = tuple(
            direct_ops[i].id
            for i in sorted(
                range(n_ops),
                key=lambda i: (
                    0 if i in shifted_idx else 1,
                    0 if i in shifted_idx else op_slot_of[direct_ops[i].id],
                    st_vals[i],
                    i,
                ),
            )
        )
        if (err := step_rule(rw.Reorder(outer_f.axis, pre_ord, pre_slots))) is not None:
            return Err(f"outer pre-reorder failed: {err.rule}:{err.reason}")
        if (err := step_rule(rw.Shift(outer_f.axis, sh_chosen))) is not None:
            return Err(f"outer shift failed: {err.rule}:{err.reason}")
    ord_ops = sorted(
        range(n_ops),
        key=lambda i: (op_slot_of[direct_ops[i].id], st_vals[i], i),
    )
    target_order = tuple(direct_ops[i].id for i in ord_ops)
    rule_end = rw.Reorder(outer_f.axis, target_order, tuple(ctrl_slots_list))
    if (err := step_rule(rule_end)) is not None:
        return Err(f"outer reorder failed: {err.rule}:{err.reason}")
    return Ok(deriv)
