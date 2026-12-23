"""Stage-2 fixed-structure exact timing & shared 1D executable rank subproblem (`O(S*(K+D))`)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Generic, TypeVar

from ortools.sat.python import cp_model, cp_model_helper

from .benders_master import MasterChoice
from .modulo import (
    ModelVars,
    RankItem,
    SpanKey,
    before_lit,
    bool_and,
    configure_solver,
    enforce_if,
    item_before_lit,
    span_vars,
)
from .objective import add_objective
from .protocol import CapacityLike, GuardLike, PrecedenceLike, ProgramLike, SpanLike
from .schema import BlockPath, SolvedTiming, SolvedWitness
from .wrap import WrapSpec, add_exact_wrap

__all__ = [
    "Stage2Bounded",
    "Stage2Infeasible",
    "Stage2Invalid",
    "Stage2Optimal",
    "Stage2Outcome",
    "Stage2Unknown",
    "solve_fixed_timing",
]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
SolT = TypeVar("SolT")


@dataclass(frozen=True, slots=True)
class Stage2Optimal(Generic[SolT]):
    solution: SolT
    z_val: int
    ties_optimal: bool
    tie_key: tuple[int, int] = (0, 0)


@dataclass(frozen=True, slots=True)
class Stage2Bounded(Generic[SolT]):
    solution: SolT
    z_val: int
    dual_z: int
    tie_key: tuple[int, int] = (0, 0)


@dataclass(frozen=True, slots=True)
class Stage2Infeasible:
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Stage2Unknown:
    dual_z: int


@dataclass(frozen=True, slots=True)
class Stage2Invalid:
    reason: str


Stage2Outcome = (
    Stage2Optimal[SolT] | Stage2Bounded[SolT] | Stage2Infeasible | Stage2Unknown | Stage2Invalid
)


def solve_fixed_timing(
    program: ProgramLike[OpT, EdgeT, SolT],
    choice: MasterChoice,
    budget: float,
    deadline: float | None = None,
) -> Stage2Outcome[SolT]:
    """Solves exact timing, shifts, shared 1D ranks, and storage lifetimes for fixed `choice`."""
    now0 = time.monotonic()
    b_dl = now0 + max(0.01, budget)
    eff_dl = min(b_dl, deadline) if deadline is not None else b_dl
    if eff_dl - now0 <= 0.002:
        return Stage2Unknown(0)

    vars_p, params = program.variables, program.parameters
    n_shapes = len(params.shapes)
    op_ids = tuple(int(oid) for oid in vars_p.op_ids)
    raw_by_int = {int(oid): oid for oid in vars_p.op_ids}
    seq_v, ten_v = vars_p.sequence, vars_p.tensor
    fold_of = {int(oid): seq_v.fold_of.get(oid) for oid in vars_p.op_ids}
    inner_shift = frozenset(int(oid) for oid in seq_v.inner_shift)
    hoistable = frozenset(int(oid) for oid in seq_v.hoistable)

    # Validate structural choice against op_costs & collect fixed per-shape durations.
    op_keys: dict[int, tuple[int, int, int, bool]] = {}
    op_durs: dict[tuple[int, int], int] = {}
    for oid in op_ids:
        fid = fold_of[oid]
        t_val = choice.tiles[fid] if fid is not None else 0
        key = (t_val, choice.layouts[oid], choice.methods[oid], choice.hoists[oid])
        tbl = params.op_costs[raw_by_int[oid]]
        if key not in tbl:
            return Stage2Infeasible((f"missing_op_cost:op:{oid}",))
        op_keys[oid] = key
        for s in range(n_shapes):
            op_durs[(oid, s)] = tbl[key][s].duration_ticks

    # Collect ONLY active edges selected by `choice`.
    active_edges: list[
        tuple[int, int | None, tuple[int, ...], int, str, int, int, int, int]
    ] = []
    edge_durs: dict[tuple[int, int], int] = {}
    edge_demands: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    edge_war: dict[int, bool] = {}
    for ed in ten_v.edges:
        eid = int(ed.id)
        u_int = int(ed.producer) if ed.producer is not None else None
        w_int = int(ed.consumer)
        all_cons = tuple(int(c) for c in (ed.consumers or (ed.consumer,)))
        lu = 0 if u_int is None else choice.layouts[u_int]
        lw = choice.layouts[w_int]
        if (lu, lw) not in ed.plans:
            continue
        plans = ed.plans[(lu, lw)]
        if not plans:
            return Stage2Infeasible((f"forbidden_edge:e{eid}",))
        pidx = choice.edges.get(eid, 0)
        if pidx < 0 or pidx >= len(plans):
            return Stage2Infeasible((f"bad_edge_plan:e{eid}",))
        fid = None if u_int is None else fold_of.get(u_int)
        if fid is None and u_int is not None:
            fid = fold_of.get(w_int)
        e_tile = choice.tiles[fid] if fid is not None else 0
        e_map = params.edge_costs.get(ed.id, {})
        if (e_tile, lu, lw, pidx) not in e_map:
            return Stage2Infeasible((f"missing_edge_cost:e{eid}",))
        active_edges.append((eid, u_int, all_cons, ed.distance, ed.scope, lu, lw, pidx, e_tile))
        edge_war[eid] = ed.war
        for s in range(n_shapes):
            sc_e = e_map[(e_tile, lu, lw, pidx)][s]
            edge_durs[(eid, s)] = sc_e.duration_ticks
            edge_demands[(eid, s)] = sc_e.resource_demands

    # Resolve couplings and effective per-op shift bounds under fixed `choice`.
    eff_shift_max: dict[int, int] = {
        int(oid): max(0, seq_v.shift_max.get(oid, 0)) for oid in vars_p.op_ids
    }
    precs: list[PrecedenceLike] = []
    caps: list[CapacityLike] = []
    shift_eq_pairs: list[tuple[int, int]] = []
    for c in program.constraints:
        if c.constraint_kind == "precedence":
            if c.consumer_layouts is None or choice.layouts[c.consumer] in c.consumer_layouts:
                precs.append(c)
        elif c.constraint_kind == "capacity":
            caps.append(c)
        elif c.constraint_kind == "coupling":
            match c.kind:
                case "hoist_eq":
                    if choice.hoists[c.left] != choice.hoists[c.right]:
                        return Stage2Infeasible((f"hoist_eq:{c.left}:{c.right}",))
                case "shift_implies_hoist":
                    if not choice.hoists[c.right]:
                        eff_shift_max[c.left] = 0
                case "shift_eq":
                    shift_eq_pairs.append((c.left, c.right))
                case _:
                    pass

    for oid in op_ids:
        if oid in hoistable and oid in inner_shift and choice.hoists[oid]:
            eff_shift_max[oid] = 0
        if eff_shift_max[oid] <= 0:
            continue
        fid = fold_of[oid]
        if fid is None:
            continue
        if oid in inner_shift:
            sh_fid = fid
        else:
            enc = seq_v.fold_enclosing.get(fid, (fid,))
            sh_fid = enc[0] if enc else fid
        t_val = choice.tiles.get(sh_fid)
        if (
            t_val is not None
            and (sh_fid, t_val) in seq_v.fold_min_trips
            and seq_v.fold_min_trips[(sh_fid, t_val)] < 2
        ):
            eff_shift_max[oid] = 0

    obj_p = program.objective
    if obj_p.metric != "steady_state_period" and obj_p.layers <= 1:
        for oid in op_ids:
            if oid not in inner_shift:
                eff_shift_max[oid] = 0
    for left, right in shift_eq_pairs:
        cap_lr = min(eff_shift_max[left], eff_shift_max[right])
        eff_shift_max[left] = cap_lr
        eff_shift_max[right] = cap_lr

    if obj_p.metric != "steady_state_period" and obj_p.layers > 1:
        for _eid, u_int, all_cons, *_rest in active_edges:
            if u_int is None and any(
                c_int not in inner_shift and eff_shift_max[c_int] > 0 for c_int in all_cons
            ):
                return Stage2Unknown(0)

    def guard_active(owner: int | None, guard: GuardLike) -> bool:
        if owner is None or guard.unconditional:
            return True
        t_v, lu, mu, ho = op_keys[owner]
        return (
            (guard.tile is None or guard.tile == t_v)
            and (guard.layout is None or guard.layout == lu)
            and (guard.method is None or guard.method == mu)
            and (guard.hoist is None or guard.hoist == ho)
        )

    # Pre-check static & zero-duration capacities before constructing CP-SAT model.
    mem_rids = frozenset(c.resource for c in caps if c.enforce_zero_duration)
    for cap in caps:
        st_load = 0
        for d in cap.demands:
            if d.amount <= 0 or not guard_active(d.owner, d.guard):
                continue
            if d.span.is_static:
                st_load += d.amount
            elif cap.enforce_zero_duration and d.amount > cap.limit:
                return Stage2Infeasible((f"cap_r{cap.resource}_s{cap.shape}",))
        if st_load > cap.limit:
            return Stage2Infeasible((f"static_cap_r{cap.resource}_s{cap.shape}",))
    for eid, *_rest in active_edges:
        for s in range(n_shapes):
            for rid, amt in edge_demands[(eid, s)]:
                lim = params.resource_limits.get(rid)
                if amt > 0 and lim is not None and amt > lim:
                    return Stage2Infeasible((f"edge_cap_e{eid}_r{rid}_s{s}",))

    model = cp_model.CpModel()
    tile_vars = {fid: model.new_constant(t) for fid, t in choice.tiles.items()}
    tile_lits = {(fid, t): model.new_constant(1) for fid, t in choice.tiles.items()}
    layout_vars = {oid: model.new_constant(choice.layouts[oid]) for oid in op_ids}
    layout_lits = {(oid, choice.layouts[oid]): model.new_constant(1) for oid in op_ids}
    method_vars = {oid: model.new_constant(choice.methods[oid]) for oid in op_ids}
    method_lits = {(oid, choice.methods[oid]): model.new_constant(1) for oid in op_ids}
    hoist_vars = {oid: model.new_constant(int(choice.hoists[oid])) for oid in op_ids}

    shifts: dict[int, cp_model.IntVar] = {}
    for oid in op_ids:
        sm = eff_shift_max[oid]
        shifts[oid] = (
            model.new_constant(0)
            if sm == 0
            else model.new_bool_var(f"sh_{oid}")
            if sm == 1
            else model.new_int_var(0, sm, f"sh_{oid}")
        )
    for left, right in shift_eq_pairs:
        model.add(shifts[left] == shifts[right])

    # Single-shape ranks project from start ticks; multi-shape uses integer rank potentials.
    smax = max(eff_shift_max.values(), default=0)
    raw_segs: list[tuple[BlockPath, tuple[int, ...], int | None]] = (
        [(seg.path, tuple(int(o) for o in seg.op_ids), seg.fold_id) for seg in seq_v.segments]
        if seq_v.segments
        else [((), op_ids, None)]
    )
    seg_of: dict[int, int] = {
        o: seg_i for seg_i, (_p, seg_ops, _f) in enumerate(raw_segs) for o in seg_ops
    }
    if any(ae[1] is None for ae in active_edges) and not any(p == () for p, _, _ in raw_segs):
        raw_segs.insert(0, ((), (), None))
        seg_of = {o: seg_i for seg_i, (_p, seg_ops, _f) in enumerate(raw_segs) for o in seg_ops}
    top_seg = next((i for i, (p, _, _) in enumerate(raw_segs) if p == ()), 0)
    edge_seg_of: dict[int, int] = {}
    edge_producer: dict[int, int | None] = {}
    seg_edges_list: dict[int, list[int]] = {i: [] for i in range(len(raw_segs))}
    for eid, u_int, *_rest in active_edges:
        edge_producer[eid] = u_int
        e_seg = top_seg if u_int is None else seg_of.get(u_int, top_seg)
        edge_seg_of[eid] = e_seg
        seg_edges_list[e_seg].append(eid)

    has_zero_cycle_risk = smax > 0 and any(
        sum(1 for o in seg_ops if op_durs[(o, 0)] == 0)
        + sum(1 for eid in seg_edges_list[seg_i] if edge_durs[(eid, 0)] == 0)
        >= 2
        for seg_i, (_p, seg_ops, _f) in enumerate(raw_segs)
    )
    has_shifted_rank_order = (
        (smax > 0 and any(pr.barrier or pr.dm_war or pr.shift_barrier for pr in precs))
        or any(pr.dm_war and pr.distance > 0 for pr in precs)
        or (smax > 0 and any(edge_war.get(ae[0], False) for ae in active_edges))
    )
    multi_shape = n_shapes > 1 or has_zero_cycle_risk or has_shifted_rank_order

    rank_vars: dict[int, cp_model.IntVar] = {}
    edge_rank_vars: dict[int, cp_model.IntVar] = {}
    if multi_shape:
        for seg_i, (_path, seg_ops, _fid) in enumerate(raw_segs):
            s_edges = seg_edges_list[seg_i]
            n_total = len(seg_ops) + len(s_edges)
            for o in seg_ops:
                rank_vars[o] = (
                    model.new_constant(0)
                    if n_total <= 1
                    else model.new_int_var(0, n_total - 1, f"r_{o}")
                )
            for eid in s_edges:
                edge_rank_vars[eid] = (
                    model.new_constant(0)
                    if n_total <= 1
                    else model.new_int_var(0, n_total - 1, f"re_{eid}")
                )
    seg_edges = {seg_i: tuple(eids) for seg_i, eids in seg_edges_list.items()}

    # Non-hoisted fold members for exact [L, H) fold boundaries (hoists are fixed here!).
    fold_members_map: dict[int, list[int]] = {}
    for oid in op_ids:
        if choice.hoists[oid]:
            continue
        if (fid := fold_of[oid]) is not None:
            for ef in seq_v.fold_enclosing.get(fid, (fid,)):
                fold_members_map.setdefault(ef, []).append(oid)
    fold_members = {fid: tuple(mems) for fid, mems in fold_members_map.items()}

    horizons: list[int] = []
    for s in range(n_shapes):
        serial_s = sum(op_durs[(o, s)] for o in op_ids) + sum(
            edge_durs[(ae[0], s)] for ae in active_edges
        )
        tight_h = max(1, (serial_s + 1) * (smax + 2) + 10)
        horizons.append(min(max(1, params.horizons[s]), tight_h))

    starts: dict[tuple[int, int], cp_model.IntVar] = {}
    durs: dict[tuple[int, int], cp_model.IntVar] = {}
    ends: dict[tuple[int, int], cp_model.IntVar] = {}
    ivs: dict[tuple[int, int], cp_model.IntervalVar] = {}
    periods: list[cp_model.IntVar] = []
    for s, hor in enumerate(horizons):
        per_s = model.new_int_var(0, hor, f"p_{s}")
        periods.append(per_s)
        for oid in op_ids:
            d_val = op_durs[(oid, s)]
            st = model.new_int_var(0, max(0, hor - d_val), f"st_{oid}_{s}")
            du = model.new_constant(d_val)
            en = st if d_val == 0 else model.new_int_var(d_val, hor, f"en_{oid}_{s}")
            if d_val != 0:
                model.add(en == st + d_val)
            starts[(oid, s)], durs[(oid, s)], ends[(oid, s)] = st, du, en
            ivs[(oid, s)] = model.new_fixed_size_interval_var(st, d_val, f"iv_{oid}_{s}")
            model.add(en <= per_s)

    mv = ModelVars(
        op_ids, n_shapes, fold_of, eff_shift_max, inner_shift, tile_vars, tile_lits, layout_vars,
        layout_lits, method_vars, method_lits, hoist_vars, shifts, starts, durs, ends, ivs,
        periods, tuple(horizons), resource_limits=dict(params.resource_limits),
        hoistable=frozenset(), segments=tuple(raw_segs), seg_of=seg_of, rank_vars=rank_vars,
        edge_seg_of=edge_seg_of, edge_rank_vars=edge_rank_vars, edge_producer=edge_producer,
        seg_edges=seg_edges, fold_members=fold_members,
    )  # fmt: skip

    def item_hoist(it: RankItem) -> bool:
        if it[0]:
            u = edge_producer.get(it[1])
            return False if u is None else choice.hoists[u]
        return choice.hoists[it[1]]

    def item_seg(it: RankItem) -> int | None:
        return edge_seg_of.get(it[1]) if it[0] else seg_of.get(it[1])

    # Track unconditionally same-iteration (distance==0, shift_diff==0, same-seg, same-hoist) arcs
    # for exact transitive-closure pruning of redundant pairwise exclusive-engine queue literals.
    zero_sh = frozenset(op for op, cap in eff_shift_max.items() if cap <= 0)
    fixed_same_iter_arcs: list[tuple[RankItem, RankItem]] = []

    def add_fixed_order_arc(src: RankItem, dst: RankItem) -> None:
        if src == dst:
            return
        if (
            item_seg(src) is not None
            and item_seg(src) == item_seg(dst)
            and item_hoist(src) == item_hoist(dst)
        ):
            fixed_same_iter_arcs.append((src, dst))
            if multi_shape:
                r_src = edge_rank_vars[src[1]] if src[0] else rank_vars[src[1]]
                r_dst = edge_rank_vars[dst[1]] if dst[0] else rank_vars[dst[1]]
                model.add(r_src < r_dst)

    # Wire precedences (fixed consumer layouts & fixed hoists!).
    for p_idx, pr in enumerate(precs):
        same_seg_base = (
            pr.producer != pr.consumer
            and seg_of.get(pr.producer) is not None
            and seg_of.get(pr.producer) == seg_of.get(pr.consumer)
            and choice.hoists[pr.producer] == choice.hoists[pr.consumer]
        )
        same_seg_h = multi_shape and same_seg_base
        if pr.shift_barrier:
            if smax > 0 and same_seg_h:
                p_z, c_z = pr.producer in zero_sh, pr.consumer in zero_sh
                p_cap = eff_shift_max[pr.producer]
                c_cap = eff_shift_max[pr.consumer]
                if p_z and not c_z:
                    if c_cap == 1:
                        model.add_implication(
                            shifts[pr.consumer], before_lit(model, pr.producer, pr.consumer, mv)
                        )
                    else:
                        c_pos = model.new_bool_var(f"sbcp_{p_idx}")
                        enforce_if(model.add(shifts[pr.consumer] > 0), c_pos)
                        enforce_if(model.add(shifts[pr.consumer] == 0), c_pos.negated())
                        bl_c = before_lit(model, pr.producer, pr.consumer, mv)
                        model.add_implication(c_pos, bl_c)
                elif c_z and not p_z:
                    if p_cap == 1:
                        model.add_implication(
                            shifts[pr.producer], before_lit(model, pr.consumer, pr.producer, mv)
                        )
                    else:
                        p_pos = model.new_bool_var(f"sbpp_{p_idx}")
                        enforce_if(model.add(shifts[pr.producer] > 0), p_pos)
                        enforce_if(model.add(shifts[pr.producer] == 0), p_pos.negated())
                        bl_p = before_lit(model, pr.consumer, pr.producer, mv)
                        model.add_implication(p_pos, bl_p)
                elif not p_z and not c_z:
                    sh_p, sh_c = shifts[pr.producer], shifts[pr.consumer]
                    if p_cap == 1 and c_cap == 1:
                        bl_pq = before_lit(model, pr.producer, pr.consumer, mv)
                        model.add_bool_or([sh_p, sh_c.negated(), bl_pq])
                        model.add_bool_or([sh_c, sh_p.negated(), bl_pq.negated()])
                    else:
                        p_lt = model.new_bool_var(f"sblt_{p_idx}")
                        p_gt = model.new_bool_var(f"sbgt_{p_idx}")
                        p_eq = model.new_bool_var(f"sbeq_{p_idx}")
                        model.add_exactly_one([p_lt, p_gt, p_eq])
                        enforce_if(model.add(sh_p < sh_c), p_lt)
                        enforce_if(model.add(sh_p > sh_c), p_gt)
                        enforce_if(model.add(sh_p == sh_c), p_eq)
                        model.add_implication(p_lt, before_lit(model, pr.producer, pr.consumer, mv))
                        model.add_implication(p_gt, before_lit(model, pr.consumer, pr.producer, mv))
            continue
        if pr.barrier:
            p_z = True if pr.scope == "consumer" else (pr.producer in zero_sh)
            c_z = True if pr.scope == "producer" else (pr.consumer in zero_sh)
            for s in range(n_shapes):
                p_en, c_st = ends[(pr.producer, s)], starts[(pr.consumer, s)]
                if smax == 0 or (p_z and c_z):
                    model.add(p_en <= c_st)
                    if s == 0 and same_seg_base:
                        add_fixed_order_arc((False, pr.producer), (False, pr.consumer))
                elif p_z:
                    c_zero = model.new_bool_var(f"bcz_{p_idx}_{s}")
                    enforce_if(model.add(shifts[pr.consumer] == 0), c_zero)
                    enforce_if(model.add(shifts[pr.consumer] > 0), c_zero.negated())
                    enforce_if(model.add(p_en <= c_st), c_zero)
                    if s == 0 and same_seg_base:
                        add_fixed_order_arc((False, pr.producer), (False, pr.consumer))
                elif c_z:
                    p_zero = model.new_bool_var(f"bpz_{p_idx}_{s}")
                    enforce_if(model.add(shifts[pr.producer] == 0), p_zero)
                    enforce_if(model.add(shifts[pr.producer] > 0), p_zero.negated())
                    enforce_if(model.add(p_en <= c_st), p_zero)
                    if s == 0 and same_seg_h:
                        model.add_implication(
                            p_zero, before_lit(model, pr.producer, pr.consumer, mv)
                        )
                        model.add_implication(
                            p_zero.negated(), before_lit(model, pr.consumer, pr.producer, mv)
                        )
                else:
                    sh_p, sh_c = shifts[pr.producer], shifts[pr.consumer]
                    both_z = model.new_bool_var(f"bbz_{p_idx}_{s}")
                    p_lt = model.new_bool_var(f"blt_{p_idx}_{s}")
                    p_gt = model.new_bool_var(f"bgt_{p_idx}_{s}")
                    both_p = model.new_bool_var(f"bbp_{p_idx}_{s}")
                    model.add_exactly_one([both_z, p_lt, p_gt, both_p])
                    enforce_if(model.add(sh_p == 0), both_z)
                    enforce_if(model.add(sh_c == 0), both_z)
                    enforce_if(model.add(sh_p < sh_c), p_lt)
                    enforce_if(model.add(sh_p > sh_c), p_gt)
                    enforce_if(model.add(sh_p == sh_c), both_p)
                    enforce_if(model.add(sh_p > 0), both_p)
                    enforce_if(model.add(p_en <= c_st), both_z)
                    if s == 0 and same_seg_h:
                        model.add_implication(
                            both_z, before_lit(model, pr.producer, pr.consumer, mv)
                        )
                        model.add_implication(
                            p_lt, before_lit(model, pr.producer, pr.consumer, mv)
                        )
                        model.add_implication(
                            p_gt, before_lit(model, pr.consumer, pr.producer, mv)
                        )
            continue
        for s in range(n_shapes):
            p_en, p_st = ends[(pr.producer, s)], starts[(pr.producer, s)]
            c_st, c_en = starts[(pr.consumer, s)], ends[(pr.consumer, s)]
            per_s = periods[s]
            match pr.scope:
                case "none":
                    model.add(p_en - c_st <= pr.distance * per_s)
                    if s == 0 and pr.distance == 0 and same_seg_base:
                        add_fixed_order_arc((False, pr.producer), (False, pr.consumer))
                    continue
                case "producer":
                    p_z, c_z = pr.producer in zero_sh, True
                case "consumer":
                    p_z, c_z = True, pr.consumer in zero_sh
                case _:
                    p_z, c_z = pr.producer in zero_sh, pr.consumer in zero_sh
                    if smax > 0 and not c_z and s == 0:
                        model.add(shifts[pr.producer] >= shifts[pr.consumer] - pr.distance)
                    if smax > 1 and not p_z and s == 0 and pr.distance == 0 and not pr.barrier:
                        model.add(shifts[pr.producer] <= (1 if c_z else shifts[pr.consumer] + 1))
            if smax == 0 or (p_z and c_z):
                model.add(p_en - c_st <= pr.distance * per_s)
                if s == 0 and pr.distance == 0 and same_seg_base:
                    add_fixed_order_arc((False, pr.producer), (False, pr.consumer))
                if pr.rf_war and pr.distance > 0 and pr.producer != pr.consumer:
                    model.add(c_en <= p_st)
                if (pr.rf_war or pr.dm_war) and pr.distance > 0 and s == 0 and same_seg_base:
                    model.add(c_st <= p_st)
                    add_fixed_order_arc((False, pr.consumer), (False, pr.producer))
            elif smax == 1 and pr.distance == 0:
                sh_p, sh_c = shifts[pr.producer], shifts[pr.consumer]
                if p_z:
                    enforce_if(model.add(p_en <= c_st), sh_c.negated())
                    enforce_if(model.add(p_en + per_s <= c_st), sh_c)
                    if s == 0 and same_seg_h:
                        model.add_implication(
                            sh_c.negated(), before_lit(model, pr.producer, pr.consumer, mv)
                        )
                elif c_z:
                    enforce_if(model.add(p_en <= c_st), sh_p.negated())
                    if s == 0 and same_seg_h:
                        bl = before_lit(model, pr.producer, pr.consumer, mv)
                        model.add_implication(sh_p.negated(), bl)
                    if pr.rf_war:
                        enforce_if(model.add(c_en <= p_st), sh_p)
                    if (pr.rf_war or pr.dm_war) and s == 0 and same_seg_h:
                        enforce_if(model.add(c_st <= p_st), sh_p)
                        bl_w = before_lit(model, pr.consumer, pr.producer, mv)
                        model.add_implication(sh_p, bl_w)
                else:
                    same = model.new_bool_var(f"ps_{p_idx}_{s}")
                    enforce_if(model.add(sh_p == sh_c), same)
                    enforce_if(model.add(sh_p != sh_c), same.negated())
                    enforce_if(model.add(p_en <= c_st), same)
                    if s == 0 and same_seg_h:
                        model.add_implication(same, before_lit(model, pr.producer, pr.consumer, mv))
                    if pr.rf_war:
                        enforce_if(model.add(c_en <= p_st), same.negated())
                    if (pr.rf_war or pr.dm_war) and s == 0 and same_seg_h:
                        enforce_if(model.add(c_st <= p_st), same.negated())
                        model.add_implication(
                            same.negated(), before_lit(model, pr.consumer, pr.producer, mv)
                        )
            else:
                ds = model.new_int_var(-smax, smax, f"pds_{p_idx}_{s}")
                model.add(
                    ds == (
                        shifts[pr.producer] if c_z
                        else -shifts[pr.consumer] if p_z
                        else shifts[pr.producer] - shifts[pr.consumer]
                    )
                )  # fmt: skip
                for k in range(-smax, smax + 1):
                    fl = model.new_bool_var(f"pfl_{p_idx}_{s}_{k}")
                    enforce_if(model.add(ds == k), fl)
                    enforce_if(model.add(ds != k), fl.negated())
                    enforce_if(model.add(p_en - c_st <= (k + pr.distance) * per_s), fl)
                    if s == 0 and k + pr.distance == 0 and same_seg_h:
                        model.add_implication(fl, before_lit(model, pr.producer, pr.consumer, mv))
                    if pr.rf_war and k + pr.distance > 0:
                        enforce_if(model.add(c_en <= p_st), fl)
                    if (pr.rf_war or pr.dm_war) and k + pr.distance > 0 and s == 0 and same_seg_h:
                        enforce_if(model.add(c_st <= p_st), fl)
                        bl_kw = before_lit(model, pr.consumer, pr.producer, mv)
                        model.add_implication(fl, bl_kw)

    # Wire ONLY active edges (unconditional, fixed-size intervals, ZERO optional L^2*A bloat!).
    edge_start_vars: dict[tuple[int, int], cp_model.IntVar] = {}
    edge_caps: dict[tuple[int, int], list[tuple[cp_model.IntervalVar, int]]] = {}
    edge_excl: dict[tuple[int, int], list[tuple[int, cp_model.IntVar, cp_model.IntVar]]] = {}
    edge_excl_dur: dict[tuple[int, int], int] = {}

    for eid, u_int, all_cons, dist, scope, _lu, _lw, _pidx, _et in active_edges:
        if u_int is not None and edge_seg_of.get(eid) == seg_of.get(u_int):
            add_fixed_order_arc((False, u_int), (True, eid))
        edge_se: list[tuple[cp_model.IntVar, cp_model.IntVar]] = []
        for s in range(n_shapes):
            d_e = edge_durs[(eid, s)]
            hor, per_s = horizons[s], periods[s]
            st = model.new_int_var(0, max(0, hor - d_e), f"ets_{eid}_{s}")
            en = st if d_e == 0 else model.new_int_var(d_e, hor, f"ete_{eid}_{s}")
            if d_e != 0:
                model.add(en == st + d_e)
            edge_start_vars[(eid, s)] = st
            edge_se.append((st, en))
            iv = model.new_fixed_size_interval_var(st, d_e, f"etiv_{eid}_{s}")
            if u_int is not None:
                model.add(ends[(u_int, s)] <= st)
            model.add(en <= per_s)

            cons_mode_list: list[
                tuple[int, cp_model.IntVar, list[tuple[cp_model_helper.Literal | None, int]]]
            ] = []
            for c_int in all_cons:
                same_ec_base = (
                    edge_seg_of.get(eid) is not None
                    and edge_seg_of.get(eid) == seg_of.get(c_int)
                    and item_hoist((True, eid)) == choice.hoists[c_int]
                )
                same_ec = multi_shape and same_ec_base
                match scope:
                    case "none":
                        p_z, c_z = True, True
                    case "producer":
                        p_z, c_z = (u_int is None or u_int in zero_sh), True
                    case "consumer":
                        p_z, c_z = True, c_int in zero_sh
                    case _:
                        p_z, c_z = (u_int is None or u_int in zero_sh), c_int in zero_sh
                c_st, c_en = starts[(c_int, s)], ends[(c_int, s)]
                c_modes: list[tuple[cp_model_helper.Literal | None, int]] = []
                e_has_war = edge_war.get(eid, False)
                if smax == 0 or (p_z and c_z):
                    model.add(en - c_st <= dist * per_s)
                    c_modes.append((None, dist))
                    if s == 0 and dist == 0 and same_ec_base:
                        add_fixed_order_arc((True, eid), (False, c_int))
                    if e_has_war and dist > 0 and s == 0 and same_ec_base:
                        add_fixed_order_arc((False, c_int), (True, eid))
                elif smax == 1 and dist == 0:
                    if p_z:
                        sh_c = shifts[c_int]
                        enforce_if(model.add(en <= c_st), sh_c.negated())
                        enforce_if(model.add(en + per_s <= c_st), sh_c)
                        c_modes.append((sh_c.negated(), 0))
                        c_modes.append((sh_c, -1))
                        if s == 0 and same_ec:
                            model.add_implication(
                                sh_c.negated(),
                                item_before_lit(model, (True, eid), (False, c_int), mv),
                            )
                    elif c_z:
                        assert u_int is not None
                        sh_u = shifts[u_int]
                        enforce_if(model.add(en <= c_st), sh_u.negated())
                        c_modes.append((sh_u.negated(), 0))
                        c_modes.append((sh_u, 1))
                        if s == 0 and same_ec:
                            model.add_implication(
                                sh_u.negated(),
                                item_before_lit(model, (True, eid), (False, c_int), mv),
                            )
                        if e_has_war and s == 0 and same_ec:
                            model.add_implication(
                                sh_u,
                                item_before_lit(model, (False, c_int), (True, eid), mv),
                            )
                    else:
                        assert u_int is not None
                        sh_u, sh_c = shifts[u_int], shifts[c_int]
                        same = model.new_bool_var(f"etsm_{eid}_{c_int}_{s}")
                        gt = bool_and(model, sh_u, sh_c.negated(), f"etgt_{eid}_{c_int}_{s}")
                        lt = bool_and(model, sh_u.negated(), sh_c, f"etlt_{eid}_{c_int}_{s}")
                        model.add_exactly_one([same, gt, lt])
                        enforce_if(model.add(sh_u == sh_c), same)
                        enforce_if(model.add(en <= c_st), same)
                        enforce_if(model.add(en + per_s <= c_st), lt)
                        c_modes.append((same, 0))
                        c_modes.append((gt, 1))
                        c_modes.append((lt, -1))
                        if s == 0 and same_ec:
                            model.add_implication(
                                same, item_before_lit(model, (True, eid), (False, c_int), mv)
                            )
                        if e_has_war and s == 0 and same_ec:
                            model.add_implication(
                                gt, item_before_lit(model, (False, c_int), (True, eid), mv)
                            )
                else:
                    ds = model.new_int_var(-smax, smax, f"etds_{eid}_{c_int}_{s}")
                    if c_z:
                        assert u_int is not None
                        model.add(ds == shifts[u_int])
                    elif p_z:
                        model.add(ds == -shifts[c_int])
                    else:
                        assert u_int is not None
                        model.add(ds == shifts[u_int] - shifts[c_int])
                    for k in range(-smax, smax + 1):
                        fl = model.new_bool_var(f"etf_{eid}_{c_int}_{s}_{k}")
                        enforce_if(model.add(ds == k), fl)
                        enforce_if(model.add(ds != k), fl.negated())
                        enforce_if(model.add(en - c_st <= (k + dist) * per_s), fl)
                        c_modes.append((fl, k + dist))
                        if s == 0 and k + dist == 0 and same_ec:
                            model.add_implication(
                                fl, item_before_lit(model, (True, eid), (False, c_int), mv)
                            )
                        if e_has_war and k + dist > 0 and s == 0 and same_ec:
                            model.add_implication(
                                fl, item_before_lit(model, (False, c_int), (True, eid), mv)
                            )
                cons_mode_list.append((c_int, c_en, c_modes))

            live_ivs: list[cp_model.IntervalVar] | None = None
            live_ctx = (eid, s, hor, per_s, st, tuple(cons_mode_list))

            def get_live_ivs(
                ctx: tuple[
                    int,
                    int,
                    int,
                    cp_model.IntVar,
                    cp_model.IntVar,
                    tuple[
                        tuple[
                            int,
                            cp_model.IntVar,
                            list[tuple[cp_model_helper.Literal | None, int]],
                        ],
                        ...,
                    ],
                ] = live_ctx,
            ) -> list[cp_model.IntervalVar]:
                nonlocal live_ivs
                if live_ivs is not None:
                    return live_ivs
                cur_eid, cur_s, cur_hor, cur_per, cur_st, c_list = ctx
                out_ivs: list[cp_model.IntervalVar] = []
                if len(c_list) == 1:
                    _ci, cur_cen, modes = c_list[0]
                    for mi, (mlit, wk_i) in enumerate(modes):
                        if wk_i < 0:
                            continue
                        if wk_i == 0:
                            ld = model.new_int_var(0, cur_hor, f"etld_{cur_eid}_{cur_s}_{mi}")
                            if mlit is None:
                                model.add(ld == cur_cen - cur_st)
                                out_ivs.append(
                                    model.new_interval_var(
                                        cur_st, ld, cur_cen, f"etlv_{cur_eid}_{cur_s}_{mi}"
                                    )
                                )
                            else:
                                enforce_if(model.add(ld == cur_cen - cur_st), mlit)
                                out_ivs.append(
                                    model.new_optional_interval_var(
                                        cur_st, ld, cur_cen, mlit, f"etlv_{cur_eid}_{cur_s}_{mi}"
                                    )
                                )
                        else:
                            td = model.new_int_var(0, cur_hor, f"ettd_{cur_eid}_{cur_s}_{mi}")
                            if mlit is None:
                                model.add(td == cur_per - cur_st)
                                out_ivs.append(
                                    model.new_interval_var(
                                        cur_st, td, cur_per, f"ett_{cur_eid}_{cur_s}_{mi}"
                                    )
                                )
                                out_ivs.append(
                                    model.new_interval_var(
                                        0, cur_cen, cur_cen, f"eth_{cur_eid}_{cur_s}_{mi}"
                                    )
                                )
                                for fi in range(wk_i - 1):
                                    out_ivs.append(
                                        model.new_interval_var(
                                            0, cur_per, cur_per, f"etf_{cur_eid}_{cur_s}_{mi}_{fi}"
                                        )
                                    )
                            else:
                                enforce_if(model.add(td == cur_per - cur_st), mlit)
                                out_ivs.append(
                                    model.new_optional_interval_var(
                                        cur_st, td, cur_per, mlit, f"ett_{cur_eid}_{cur_s}_{mi}"
                                    )
                                )
                                out_ivs.append(
                                    model.new_optional_interval_var(
                                        0, cur_cen, cur_cen, mlit, f"eth_{cur_eid}_{cur_s}_{mi}"
                                    )
                                )
                                for fi in range(wk_i - 1):
                                    out_ivs.append(
                                        model.new_optional_interval_var(
                                            0,
                                            cur_per,
                                            cur_per,
                                            mlit,
                                            f"etf_{cur_eid}_{cur_s}_{mi}_{fi}",
                                        )
                                    )
                else:
                    max_wk_hi = max(
                        (wk_i for _, _, ms in c_list for _, wk_i in ms), default=0
                    )
                    min_wk_lo = min(
                        (wk_i for _, _, ms in c_list for _, wk_i in ms), default=0
                    )
                    c_abs_ends: list[cp_model.IntVar] = []
                    lo_b = min(0, min_wk_lo * cur_hor)
                    hi_b = max(cur_hor, (max_wk_hi + 1) * cur_hor)
                    for ci_id, cur_cen, modes in c_list:
                        if len(modes) == 1 and modes[0][0] is None and modes[0][1] == 0:
                            c_abs_ends.append(cur_cen)
                        else:
                            av = model.new_int_var(lo_b, hi_b, f"etab_{cur_eid}_{ci_id}_{cur_s}")
                            for mlit, wk_i in modes:
                                if mlit is None:
                                    model.add(av == cur_cen + wk_i * cur_per)
                                else:
                                    enforce_if(model.add(av == cur_cen + wk_i * cur_per), mlit)
                            c_abs_ends.append(av)
                    b_max = model.new_int_var(lo_b, hi_b, f"etbm_{cur_eid}_{cur_s}")
                    model.add_max_equality(b_max, c_abs_ends)
                    if max_wk_hi <= 0:
                        b_clip = model.new_int_var(0, cur_hor, f"etbc_{cur_eid}_{cur_s}")
                        model.add_max_equality(b_clip, [cur_st, b_max])
                        ld = model.new_int_var(0, cur_hor, f"etld_{cur_eid}_{cur_s}")
                        model.add(ld == b_clip - cur_st)
                        out_ivs.append(
                            model.new_interval_var(
                                cur_st, ld, b_clip, f"etlv_{cur_eid}_{cur_s}"
                            )
                        )
                    else:
                        b_lits: list[cp_model.IntVar] = []
                        b_zero = model.new_bool_var(f"etbz_{cur_eid}_{cur_s}")
                        enforce_if(model.add(b_max <= cur_st), b_zero)
                        b_lits.append(b_zero)
                        for m_w in range(0, max_wk_hi + 1):
                            ml = model.new_bool_var(f"etbm_{cur_eid}_{cur_s}_{m_w}")
                            b_lits.append(ml)
                            if m_w == 0:
                                enforce_if(model.add(b_max >= cur_st + 1), ml)
                                enforce_if(model.add(b_max <= cur_per), ml)
                                ld = model.new_int_var(0, cur_hor, f"etldm_{cur_eid}_{cur_s}_0")
                                enforce_if(model.add(ld == b_max - cur_st), ml)
                                b_end0 = model.new_int_var(0, cur_hor, f"etbe0_{cur_eid}_{cur_s}")
                                enforce_if(model.add(b_end0 == b_max), ml)
                                out_ivs.append(
                                    model.new_optional_interval_var(
                                        cur_st, ld, b_end0, ml, f"etlm_{cur_eid}_{cur_s}_0"
                                    )
                                )
                            else:
                                enforce_if(model.add(b_max >= m_w * cur_per + 1), ml)
                                enforce_if(model.add(b_max <= (m_w + 1) * cur_per), ml)
                                td = model.new_int_var(0, cur_hor, f"ettdm_{cur_eid}_{cur_s}_{m_w}")
                                hd = model.new_int_var(0, cur_hor, f"ethdm_{cur_eid}_{cur_s}_{m_w}")
                                enforce_if(model.add(td == cur_per - cur_st), ml)
                                enforce_if(model.add(hd == b_max - m_w * cur_per), ml)
                                out_ivs.append(
                                    model.new_optional_interval_var(
                                        cur_st, td, cur_per, ml, f"ettm_{cur_eid}_{cur_s}_{m_w}"
                                    )
                                )
                                out_ivs.append(
                                    model.new_optional_interval_var(
                                        0, hd, hd, ml, f"ethm_{cur_eid}_{cur_s}_{m_w}"
                                    )
                                )
                                for fi in range(m_w - 1):
                                    out_ivs.append(
                                        model.new_optional_interval_var(
                                            0,
                                            cur_per,
                                            cur_per,
                                            ml,
                                            f"etfm_{cur_eid}_{cur_s}_{m_w}_{fi}",
                                        )
                                    )
                        model.add_exactly_one(b_lits)
                live_ivs = out_ivs
                return out_ivs

            for rid, amt in edge_demands[(eid, s)]:
                if amt <= 0:
                    continue
                lim = params.resource_limits.get(rid)
                if rid in mem_rids:
                    for liv in get_live_ivs():
                        edge_caps.setdefault((rid, s), []).append((liv, amt))
                else:
                    edge_caps.setdefault((rid, s), []).append((iv, amt))
                    if amt == 1 and lim == 1:
                        edge_excl.setdefault((rid, s), []).append((eid, st, en))
                        edge_excl_dur[(rid, s)] = edge_excl_dur.get((rid, s), 0) + d_e
        mv.active_edge_timings[eid] = (u_int, all_cons, tuple(edge_se))

    # Compute exact transitive-closure bitsets per segment over unconditionally ordered arcs.
    seg_item_idx: dict[RankItem, int] = {}
    seg_adj: list[dict[int, list[int]]] = [{} for _ in range(len(raw_segs))]
    for seg_i, (_p, seg_ops, _f) in enumerate(raw_segs):
        items_s: list[RankItem] = [
            *((False, o) for o in seg_ops),
            *((True, eid) for eid in seg_edges[seg_i]),
        ]
        for idx_i, it in enumerate(items_s):
            seg_item_idx[it] = idx_i
            seg_adj[seg_i][idx_i] = []
    for src, dst in fixed_same_iter_arcs:
        si = item_seg(src)
        if si is not None and src in seg_item_idx and dst in seg_item_idx:
            seg_adj[si][seg_item_idx[src]].append(seg_item_idx[dst])

    seg_reach: list[list[int]] = []
    for seg_i in range(len(raw_segs)):
        n_it = len(seg_adj[seg_i])
        indeg_s = [0] * n_it
        for u_i in range(n_it):
            for nxt in seg_adj[seg_i][u_i]:
                indeg_s[nxt] += 1
        q_s = [u_i for u_i in range(n_it) if indeg_s[u_i] == 0]
        seen_s = 0
        while q_s:
            cur_s = q_s.pop()
            seen_s += 1
            for nxt in seg_adj[seg_i][cur_s]:
                indeg_s[nxt] -= 1
                if indeg_s[nxt] == 0:
                    q_s.append(nxt)
        if seen_s < n_it:
            return Stage2Infeasible(("rank_cycle",))
        reach = [0] * n_it
        visited = [0] * n_it
        for u_i in range(n_it):
            if visited[u_i] == 2:
                continue
            stack: list[tuple[int, bool]] = [(u_i, False)]
            while stack:
                cur, done = stack.pop()
                if done:
                    mask = 0
                    for nxt in seg_adj[seg_i][cur]:
                        mask |= (1 << nxt) | reach[nxt]
                    reach[cur] = mask
                    visited[cur] = 2
                elif visited[cur] == 0:
                    visited[cur] = 1
                    stack.append((cur, True))
                    for nxt in seg_adj[seg_i][cur]:
                        if visited[nxt] == 0:
                            stack.append((nxt, False))
        seg_reach.append(reach)

    def add_pruned_queue_order(
        entries: list[tuple[RankItem, cp_model.IntVar, cp_model.IntVar]],
        s_idx: int = 0,
    ) -> None:
        if not multi_shape:
            # For single-shape, `NoOverlap` already enforces total order on positive-dur items;
            # only zero-duration items need exclusion from strictly interior intervals.
            zero_items = [
                (ia, sa)
                for ia, sa, _ea in entries
                if (edge_durs[(ia[1], s_idx)] if ia[0] else op_durs[(ia[1], s_idx)]) == 0
            ]
            if not zero_items:
                return
            pos_items = [
                (ib, sb, eb)
                for ib, sb, eb in entries
                if (edge_durs[(ib[1], s_idx)] if ib[0] else op_durs[(ib[1], s_idx)]) > 0
            ]
            for za, z_st in zero_items:
                seg_a, ha = item_seg(za), item_hoist(za)
                for pb, p_st, p_en in pos_items:
                    if item_seg(pb) != seg_a or item_hoist(pb) != ha:
                        continue
                    before_b = model.new_bool_var(
                        f"zq_{'e' if za[0] else 'o'}{za[1]}_{'e' if pb[0] else 'o'}{pb[1]}_{s_idx}"
                    )
                    enforce_if(model.add(z_st <= p_st), before_b)
                    enforce_if(model.add(p_en <= z_st), before_b.negated())
            return
        for i, (ia, sa, ea) in enumerate(entries):
            seg_a = item_seg(ia)
            if seg_a is None:
                continue
            ha = item_hoist(ia)
            idx_a = seg_item_idx[ia]
            reach_a = seg_reach[seg_a][idx_a]
            for ib, sb, eb in entries[i + 1 :]:
                if ia == ib or item_seg(ib) != seg_a or item_hoist(ib) != ha:
                    continue
                idx_b = seg_item_idx[ib]
                if (reach_a >> idx_b) & 1 or (seg_reach[seg_a][idx_b] >> idx_a) & 1:
                    continue
                ab = item_before_lit(model, ia, ib, mv)
                enforce_if(model.add(ea <= sb), ab)
                enforce_if(model.add(eb <= sa), ab.negated())

    # Track exclusive-engine membership per `(item, shape)` to eliminate provably non-binding
    # `Cumulative` pools (`sum_e max_amt(e) <= limit`).
    item_excl_engines: dict[tuple[RankItem, int], list[int]] = {}

    # Wire exact capacities over active demands only (ZERO optional guard bloat!).
    no_ov_caps: list[tuple[int, CapacityLike]] = []
    cum_caps: list[tuple[int, CapacityLike]] = []
    for c_idx, cap in enumerate(caps):
        extra_peek = edge_caps.get((cap.resource, cap.shape), ())
        act_peek = [d for d in cap.demands if d.amount > 0 and guard_active(d.owner, d.guard)]
        if (
            cap.limit == 1
            and not cap.enforce_zero_duration
            and all(a == 1 for _, a in extra_peek)
            and all(not d.span.is_static and not d.span.wrap and d.amount == 1 for d in act_peek)
        ):
            no_ov_caps.append((c_idx, cap))
        else:
            cum_caps.append((c_idx, cap))

    for c_idx, cap in no_ov_caps:
        rid, s = cap.resource, cap.shape
        extra = edge_caps.pop((rid, s), ())
        act_dems = [d for d in cap.demands if d.amount > 0 and guard_active(d.owner, d.guard)]
        if not extra and not act_dems:
            continue
        ivs_no: list[cp_model.IntervalVar] = [iv for iv, _ in extra]
        seen_sp: set[tuple[int | None, SpanLike]] = set()
        excl_entries: list[tuple[RankItem, cp_model.IntVar, cp_model.IntVar]] = []
        tot_load = edge_excl_dur.get((rid, s), 0)
        for gi, d in enumerate(act_dems):
            sp_k = (d.owner, d.span)
            if sp_k in seen_sp:
                continue
            seen_sp.add(sp_k)
            skey = SpanKey(d.span.begin, d.span.ends, s, d.span.begins)
            sv = span_vars(model, skey, mv)
            ivs_no.append(
                sv.interval
                if sv.interval is not None
                else model.new_interval_var(sv.start, sv.duration, sv.end, f"no_{c_idx}_{gi}")
            )
            if d.owner is not None and d.span.begin == d.owner and d.span.ends == (d.owner,):
                it_o: RankItem = (False, d.owner)
                excl_entries.append((it_o, starts[(d.owner, s)], ends[(d.owner, s)]))
                item_excl_engines.setdefault((it_o, s), []).append(rid)
                tot_load += op_durs[(d.owner, s)]
        if len(ivs_no) >= 2:
            model.add_no_overlap(ivs_no)
        if tot_load > 0:
            model.add(periods[s] >= tot_load)
        for eid, e_st, e_en in edge_excl.pop((rid, s), ()):
            it_e: RankItem = (True, eid)
            excl_entries.append((it_e, e_st, e_en))
            item_excl_engines.setdefault((it_e, s), []).append(rid)
        if len(excl_entries) >= 2:
            add_pruned_queue_order(excl_entries, s)

    for c_idx, cap in cum_caps:
        rid, s, lim = cap.resource, cap.shape, cap.limit
        extra = edge_caps.pop((rid, s), ())
        act_dems = [d for d in cap.demands if d.amount > 0 and guard_active(d.owner, d.guard)]
        if not extra and all(d.span.is_static for d in act_dems):
            continue
        pos_amts = [d.amount for d in act_dems] + [a for _, a in extra if a > 0]
        if not pos_amts:
            continue
        g = math.gcd(lim, *pos_amts) or 1
        scaled_lim = lim // g
        static_sum = 0
        by_span: dict[tuple[int | None, SpanLike], int] = {}
        for d in act_dems:
            amt = d.amount // g
            if d.span.is_static:
                static_sum += amt
            else:
                by_span[(d.owner, d.span)] = by_span.get((d.owner, d.span), 0) + amt
        if static_sum > scaled_lim:
            return Stage2Infeasible((f"cap_r{rid}_s{s}",))

        # Check conservative worst-case total demand BEFORE creating any wrap/span variables!
        extra_sum = sum(a // g for _, a in extra if a > 0)
        worst_dyn = extra_sum
        for (owner, sp), amt in by_span.items():
            p_sm = eff_shift_max.get(owner, 0) if owner is not None else 0
            w_cons = sp.wrap_consumers(owner)
            is_wrap = sp.wrap and bool(w_cons) and (p_sm + sp.distance > 0)
            worst_dyn += amt * ((p_sm + sp.distance + 1) if is_wrap else 1)
        if static_sum + worst_dyn <= scaled_lim:
            continue

        # Sound disjoint exclusive-engine upper bound for non-wrap execution-interval pools.
        if not extra and all(
            not sp.wrap and owner is not None and sp.begin == owner and sp.ends == (owner,)
            for owner, sp in by_span
        ):
            eng_peak: dict[int, int] = {}
            unmatched_peak = 0
            for (owner, _sp), amt in by_span.items():
                assert owner is not None
                engs = item_excl_engines.get(((False, owner), s), ())
                if engs:
                    e0 = engs[0]
                    eng_peak[e0] = max(eng_peak.get(e0, 0), amt)
                else:
                    unmatched_peak += amt
            if static_sum + sum(eng_peak.values()) + unmatched_peak <= scaled_lim:
                continue

        ivs_c: list[cp_model.IntervalVar] = [iv for iv, a in extra if a > 0]
        dems_c: list[int | cp_model.IntVar] = [a // g for _, a in extra if a > 0]
        static_vars: list[cp_model.IntVar] = []
        for gi, ((owner, sp), amt) in enumerate(by_span.items()):
            p_sm = eff_shift_max.get(owner, 0) if owner is not None else 0
            w_cons = sp.wrap_consumers(owner)
            if sp.wrap and w_cons and (p_sm + sp.distance > 0):
                full_d, w_ivs, rem_d = add_exact_wrap(
                    model, WrapSpec(owner, sp, s, amt, None), mv, f"{c_idx}_{gi}"
                )
                if isinstance(full_d, int):
                    static_sum += full_d
                else:
                    static_vars.append(full_d)
                for wiv in w_ivs:
                    ivs_c.append(wiv)
                    dems_c.append(rem_d)
                continue
            skey = SpanKey(sp.begin, sp.ends, s, sp.begins)
            spv = span_vars(model, skey, mv)
            ivs_c.append(
                spv.interval
                if spv.interval is not None
                else model.new_interval_var(spv.start, spv.duration, spv.end, f"ci_{c_idx}_{gi}")
            )
            dems_c.append(amt)

        if static_sum > scaled_lim:
            return Stage2Infeasible((f"cap_r{rid}_s{s}",))
        if static_vars:
            model.add(static_sum + sum(static_vars) <= scaled_lim)
        if ivs_c:
            rem_cap: int | cp_model.IntVar = scaled_lim - static_sum
            if static_vars:
                rc = model.new_int_var(0, scaled_lim - static_sum, f"cap_{c_idx}")
                model.add(rc == scaled_lim - static_sum - sum(static_vars))
                rem_cap = rc
            model.add_cumulative(ivs_c, dems_c, rem_cap)
        if multi_shape and cap.enforce_zero_duration and not static_vars:
            rem_l = scaled_lim - static_sum
            non_wrap = [
                (sp.begin, sp.ends, amt)
                for (_ow, sp), amt in by_span.items()
                if not sp.wrap and sp.begin is not None and sp.ends and amt > 0
            ]
            for i_a in range(len(non_wrap)):
                a_beg, a_ends, a_amt = non_wrap[i_a]
                a_seg = seg_of.get(a_beg)
                if a_seg is None:
                    continue
                for i_b in range(i_a + 1, len(non_wrap)):
                    b_beg, b_ends, b_amt = non_wrap[i_b]
                    if (
                        a_beg == b_beg
                        or a_amt + b_amt <= rem_l
                        or seg_of.get(b_beg) != a_seg
                        or choice.hoists[a_beg] != choice.hoists[b_beg]
                    ):
                        continue
                    ab = before_lit(model, a_beg, b_beg, mv)
                    ba = ab.negated()
                    for ea in a_ends:
                        enforce_if(model.add(ends[(ea, s)] <= starts[(b_beg, s)]), ab)
                        if (
                            ea != b_beg
                            and seg_of.get(ea) == a_seg
                            and choice.hoists[ea] == choice.hoists[b_beg]
                        ):
                            model.add_implication(ab, before_lit(model, ea, b_beg, mv))
                    for eb in b_ends:
                        enforce_if(model.add(ends[(eb, s)] <= starts[(a_beg, s)]), ba)
                        if (
                            eb != a_beg
                            and seg_of.get(eb) == a_seg
                            and choice.hoists[eb] == choice.hoists[a_beg]
                        ):
                            model.add_implication(ba, before_lit(model, eb, a_beg, mv))

    # Unmatched edge-only resource capacities.
    for (rid, s), items in list(edge_caps.items()):
        lim = params.resource_limits.get(rid)
        if lim is None:
            continue
        if lim == 1 and all(a == 1 for _, a in items):
            if len(items) >= 2:
                model.add_no_overlap([iv for iv, _ in items])
            if (e_dur_tot := edge_excl_dur.get((rid, s), 0)) > 0:
                model.add(periods[s] >= e_dur_tot)
            ex = edge_excl.pop((rid, s), ())
            if len(ex) >= 2:
                add_pruned_queue_order([((True, eid), st, en) for eid, st, en in ex], s)
            continue
        pos = [(iv, a) for iv, a in items if a > 0]
        if pos and sum(a for _, a in pos) > lim:
            g = math.gcd(lim, *(a for _, a in pos)) or 1
            model.add_cumulative([iv for iv, _ in pos], [a // g for _, a in pos], lim // g)

    z = add_objective(model, program, mv)

    has_data_pred = frozenset(
        pr.consumer
        for pr in precs
        if not pr.barrier and not pr.shift_barrier and pr.producer != pr.consumer
    )
    root_tdma = frozenset(
        o
        for o in op_ids
        if o not in has_data_pred
        and any(2 in item_excl_engines.get(((False, o), s), ()) for s in range(n_shapes))
    )
    dep_tdma = frozenset(
        o
        for o in op_ids
        if o in has_data_pred
        and any(2 in item_excl_engines.get(((False, o), s), ()) for s in range(n_shapes))
    )

    # Non-authoritative earliest-start hint over topological order respecting active memory pools.
    adj_t: dict[int, list[int]] = {o: [] for o in op_ids}
    indeg_t: dict[int, int] = {o: 0 for o in op_ids}
    for pr in precs:
        if pr.shift_barrier:
            continue
        if pr.distance == 0 and pr.producer != pr.consumer:
            adj_t[pr.producer].append(pr.consumer)
            indeg_t[pr.consumer] += 1
        elif (pr.rf_war or pr.dm_war) and pr.distance > 0 and pr.producer != pr.consumer:
            adj_t[pr.consumer].append(pr.producer)
            indeg_t[pr.producer] += 1
    pos_map = {o: i for i, o in enumerate(op_ids)}
    first_cons_pos = {
        o: min((pos_map[v] for v in adj_t[o]), default=pos_map[o]) for o in op_ids
    }

    def topo_key(o: int) -> tuple[int, int, int]:
        pri_p = first_cons_pos[o] if o in root_tdma else pos_map[o]
        return (pri_p, int(o in root_tdma), pos_map[o])

    ready = sorted((o for o in op_ids if indeg_t[o] == 0), key=topo_key)
    topo: list[int] = []
    while ready:
        u = ready.pop(0)
        topo.append(u)
        for v in adj_t[u]:
            indeg_t[v] -= 1
            if indeg_t[v] == 0:
                ready.append(v)
                ready.sort(key=topo_key)
    if len(topo) == len(op_ids):
        edges_after: dict[int, list[int]] = {}
        input_edges: list[int] = []
        for eid, u_int, *_rest in active_edges:
            if u_int is None:
                input_edges.append(eid)
            else:
                edges_after.setdefault(u_int, []).append(eid)
        topo_idx = {o: i for i, o in enumerate(topo)}
        seen_h: set[int] = set()

        def hint(v: cp_model.IntVar, val: int) -> None:
            if v.index not in seen_h:
                seen_h.add(v.index)
                model.add_hint(v, val)

        if multi_shape:
            for seg_i, (_p, seg_ops, _f) in enumerate(raw_segs):
                cur_rk = 0
                seg_eids = set(seg_edges[seg_i])
                for eid in input_edges:
                    if eid in seg_eids:
                        hint(edge_rank_vars[eid], cur_rk)
                        cur_rk += 1
                for o in sorted(seg_ops, key=lambda x: topo_idx[x]):
                    hint(rank_vars[o], cur_rk)
                    cur_rk += 1
                    for eid in edges_after.get(o, ()):
                        if eid in seg_eids:
                            hint(edge_rank_vars[eid], cur_rk)
                            cur_rk += 1
        pred_map: dict[int, list[int]] = {o: [] for o in op_ids}
        for pr in precs:
            if not pr.shift_barrier and pr.distance == 0 and pr.producer != pr.consumer:
                pred_map[pr.consumer].append(pr.producer)
        edges_into: dict[int, list[int]] = {}
        for eid, _u_int, all_cons, dist, *_rest in active_edges:
            if dist == 0:
                for c_int in all_cons:
                    edges_into.setdefault(c_int, []).append(eid)
        mem_cap_info: dict[
            int, list[tuple[int, int, dict[int, tuple[int, int, tuple[int, ...]]]]]
        ] = {}
        for _ci, cap in cum_caps:
            if not cap.enforce_zero_duration:
                continue
            st_l = sum(
                d.amount for d in cap.demands
                if d.amount > 0 and d.span.is_static and guard_active(d.owner, d.guard)
            )
            rem_l = cap.limit - st_l
            per_o: dict[int, tuple[int, int, tuple[int, ...]]] = {}
            for d in cap.demands:
                if d.amount <= 0 or d.span.is_static or d.owner is None:
                    continue
                if not guard_active(d.owner, d.guard) or d.span.begin != d.owner:
                    continue
                out_a, scr_a, cons_t = per_o.get(d.owner, (0, 0, ()))
                if d.span.ends == (d.owner,):
                    scr_a += d.amount
                else:
                    out_a += d.amount
                    cons_t = tuple(sorted({*cons_t, *(c for c in d.span.ends if c != d.owner)}))
                per_o[d.owner] = (out_a, scr_a, cons_t)
            if per_o:
                mem_cap_info.setdefault(cap.shape, []).append((cap.resource, rem_l, per_o))

        for oid in op_ids:
            hint(shifts[oid], 0)
        if multi_shape:
            seg_pos_ctr: dict[int, int] = {i: 0 for i in range(len(raw_segs))}
            for eid in input_edges:
                sg_i = edge_seg_of[eid]
                hint(edge_rank_vars[eid], seg_pos_ctr[sg_i])
                seg_pos_ctr[sg_i] += 1
            for oid in topo:
                sg_i = seg_of[oid]
                hint(rank_vars[oid], seg_pos_ctr[sg_i])
                seg_pos_ctr[sg_i] += 1
                for eid in edges_after.get(oid, ()):
                    sg_e = edge_seg_of[eid]
                    hint(edge_rank_vars[eid], seg_pos_ctr[sg_e])
                    seg_pos_ctr[sg_e] += 1
        for s in range(n_shapes):
            eng_free: dict[int, int] = {}
            op_end_h: dict[int, int] = {}
            e_end_h: dict[int, int] = {}
            seg_st_h: dict[int, int] = {}
            max_end = 0
            mem_pools = mem_cap_info.get(s, ())
            live_bufs: dict[int, list[tuple[set[int], int, int]]] = {r: [] for r, _, _ in mem_pools}
            for eid in input_edges:
                engs = item_excl_engines.get(((True, eid), s), ())
                st_e = max((eng_free.get(r, 0) for r in engs), default=0)
                en_e = st_e + edge_durs[(eid, s)]
                hint(edge_start_vars[(eid, s)], st_e)
                e_end_h[eid] = en_e
                for r in engs:
                    eng_free[r] = en_e
                max_end = max(max_end, en_e)
            for oid in topo:
                engs = item_excl_engines.get(((False, oid), s), ())
                p_ready = max((op_end_h.get(p, 0) for p in pred_map[oid]), default=0)
                e_ready = max((e_end_h.get(eid, 0) for eid in edges_into.get(oid, ())), default=0)
                r_ready = max((eng_free.get(r, 0) for r in engs), default=0)
                sg_o = seg_of.get(oid, -1)
                st_o = max(p_ready, e_ready, r_ready, seg_st_h.get(sg_o, 0) if multi_shape else 0)
                for r, rem_l, per_o in mem_pools:
                    if oid not in per_o:
                        continue
                    out_a, scr_a, _cons = per_o[oid]
                    need = out_a + scr_a
                    if need <= 0:
                        continue
                    bufs = live_bufs[r]
                    while True:
                        used = sum(amt for cset, amt, rel_t in bufs if cset or rel_t > st_o)
                        if used + need <= rem_l:
                            break
                        nxt_ts = [rel_t for cset, _a, rel_t in bufs if not cset and rel_t > st_o]
                        if not nxt_ts:
                            break
                        st_o = min(nxt_ts)
                en_o = st_o + op_durs[(oid, s)]
                hint(starts[(oid, s)], st_o)
                op_end_h[oid] = en_o
                if multi_shape:
                    seg_st_h[sg_o] = max(seg_st_h.get(sg_o, 0), st_o)
                for r in engs:
                    eng_free[r] = en_o
                for r, _rem_l, per_o in mem_pools:
                    bufs = live_bufs[r]
                    updated: list[tuple[set[int], int, int]] = []
                    for cset, amt, rel_t in bufs:
                        if oid in cset:
                            cset.discard(oid)
                            rel_t = max(rel_t, en_o)
                        if cset or rel_t > st_o:
                            updated.append((cset, amt, rel_t))
                    if oid in per_o:
                        out_a, _scr_a, cons_t = per_o[oid]
                        if out_a > 0 and cons_t:
                            updated.append((set(cons_t), out_a, en_o))
                    live_bufs[r] = updated
                max_end = max(max_end, en_o)
                for eid in edges_after.get(oid, ()):
                    e_engs = item_excl_engines.get(((True, eid), s), ())
                    st_e = max((en_o, *(eng_free.get(r, 0) for r in e_engs)))
                    en_e = st_e + edge_durs[(eid, s)]
                    hint(edge_start_vars[(eid, s)], st_e)
                    e_end_h[eid] = en_e
                    for r in e_engs:
                        eng_free[r] = en_e
                    max_end = max(max_end, en_e)
            if max_end <= horizons[s]:
                hint(periods[s], max_end)

    rem = eff_dl - time.monotonic()
    if rem <= 0.002:
        return Stage2Unknown(0)
    solver = configure_solver(len(op_ids), rem)
    status = solver.solve(model)
    if status == cp_model.MODEL_INVALID:
        return Stage2Invalid(model.validate())
    if status == cp_model.INFEASIBLE:
        return Stage2Infeasible(tuple(f"cap_r{c.resource}_s{c.shape}" for c in caps))
    raw_lb = solver.best_objective_bound
    dual_z = max(0, math.ceil(raw_lb - 1e-9)) if math.isfinite(raw_lb) else 0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Stage2Unknown(dual_z)
    z_val = int(solver.value(z))
    if status == cp_model.OPTIMAL:
        dual_z = z_val
    if dual_z > z_val:
        return Stage2Invalid(f"stage2 bound inversion: dual_z={dual_z} > z_val={z_val}")

    cur = solver
    is_primary_opt = status == cp_model.OPTIMAL
    sh_tie_opt = smax == 0
    st_tie_opt = len(op_ids) == 0

    def seed_from(sol_s: cp_model.CpSolver) -> None:
        model.clear_hints()
        seen_s: set[int] = set()

        def sh(v: cp_model.IntVar) -> None:
            if v.index not in seen_s:
                seen_s.add(v.index)
                model.add_hint(v, int(sol_s.value(v)))

        for o in op_ids:
            sh(shifts[o])
            if o in rank_vars:
                sh(rank_vars[o])
            for s_i in range(n_shapes):
                sh(starts[(o, s_i)])
        for rv in edge_rank_vars.values():
            sh(rv)

    def start_weight(o: int) -> int:
        if o in dep_tdma:
            return 4
        return 1 if o in root_tdma else 2

    if is_primary_opt and (eff_dl - time.monotonic()) > 0.02:
        model.add(z <= z_val)

        if smax > 0 and (rem_t := eff_dl - time.monotonic()) > 0.02:
            seed_from(cur)
            sh_sum = sum(shifts[o] for o in op_ids if eff_shift_max[o] > 0)
            model.minimize(sh_sum)
            s2 = configure_solver(len(op_ids), min(rem_t * 0.4, 0.35))
            st2 = s2.solve(model)
            if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                cur = s2
                model.add(sh_sum <= int(cur.value(sh_sum)))
            sh_tie_opt = st2 == cp_model.OPTIMAL

        if op_ids and (rem_t := eff_dl - time.monotonic()) > 0.02:
            seed_from(cur)
            st_sum = sum(
                start_weight(o) * starts[(o, s_i)] for s_i in range(n_shapes) for o in op_ids
            )
            model.minimize(st_sum)
            s3 = configure_solver(len(op_ids), min(rem_t * 0.4, 0.35))
            st3 = s3.solve(model)
            if st3 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                cur = s3
            st_tie_opt = st3 == cp_model.OPTIMAL
    elif not is_primary_opt and op_ids and budget >= 1.0:
        model.add(z <= z_val)
        seed_from(cur)
        st_sum = sum(
            start_weight(o) * starts[(o, s_i)] for s_i in range(n_shapes) for o in op_ids
        )
        model.minimize(st_sum)
        s3 = configure_solver(len(op_ids), 1.5)
        st3 = s3.solve(model)
        if st3 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cur = s3
    elif (
        not is_primary_opt
        and budget >= 2.0
        and dep_tdma
        and root_tdma
        and (rem_t := eff_dl - time.monotonic()) > 0.40
    ):
        model.add(z <= z_val)
        seed_from(cur)
        st_pol = sum(
            start_weight(o) * starts[(o, s_i)] for s_i in range(n_shapes) for o in op_ids
        )
        model.minimize(st_pol)
        sp_sol = configure_solver(len(op_ids), min(rem_t * 0.12, 0.15))
        if sp_sol.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cur = sp_sol
    ties_proved = is_primary_opt and sh_tie_opt and st_tie_opt

    timings = tuple(
        SolvedTiming(
            s,
            int(cur.value(periods[s])),
            {op: int(cur.value(starts[(op, s)])) for op in op_ids},
            {op: int(cur.value(ends[(op, s)])) for op in op_ids},
            {
                eid: int(cur.value(edge_start_vars[(eid, s)]))
                for eid, *_ in active_edges
            },
        )
        for s in range(n_shapes)
    )
    sol_shifts = {op: int(cur.value(shifts[op])) for op in op_ids}
    ranks: dict[BlockPath, tuple[int, ...]] = {}
    edge_ranks: dict[int, int] = {}
    if n_shapes > 1:
        for seg_i, (path, seg_ops, _fid) in enumerate(raw_segs):
            seg_items: list[tuple[int, bool, int]] = [
                (int(cur.value(rank_vars[o])), False, o) for o in seg_ops
            ]
            for eid in seg_edges[seg_i]:
                seg_items.append((int(cur.value(edge_rank_vars[eid])), True, eid))
            if not seg_items:
                continue
            seg_items.sort()
            ranks[path] = tuple(item_id for _, is_e, item_id in seg_items if not is_e)
            for pos, (_, is_e, item_id) in enumerate(seg_items):
                if is_e:
                    edge_ranks[item_id] = pos
    else:
        # Exact 1D rank projection from shape-0 start ticks + topological tie-break on equal starts.
        tm0 = timings[0]
        for seg_i, (path, seg_ops, _fid) in enumerate(raw_segs):
            seg_eids = seg_edges[seg_i]
            items_0: list[RankItem] = [
                *((False, o) for o in seg_ops),
                *((True, eid) for eid in seg_eids),
            ]
            if not items_0:
                continue
            item_set = set(items_0)
            st_of: dict[RankItem, int] = {
                (False, o): tm0.starts[o] for o in seg_ops
            }
            dur_of: dict[RankItem, int] = {
                (False, o): op_durs[(o, 0)] for o in seg_ops
            }
            for eid in seg_eids:
                st_of[(True, eid)] = tm0.edge_starts[eid]
                dur_of[(True, eid)] = edge_durs[(eid, 0)]
            tie_adj: dict[RankItem, list[RankItem]] = {it: [] for it in items_0}
            tie_in: dict[RankItem, int] = {it: 0 for it in items_0}
            tie_ctx = (item_set, st_of, tie_adj, tie_in)

            def add_tie_arc(
                src: RankItem,
                dst: RankItem,
                ctx: tuple[
                    set[RankItem],
                    dict[RankItem, int],
                    dict[RankItem, list[RankItem]],
                    dict[RankItem, int],
                ] = tie_ctx,
            ) -> None:
                iset, st_m, adj_m, in_m = ctx
                if (
                    src != dst
                    and src in iset
                    and dst in iset
                    and st_m[src] == st_m[dst]
                    and item_hoist(src) == item_hoist(dst)
                ):
                    adj_m[src].append(dst)
                    in_m[dst] += 1

            for pr in precs:
                p_it: RankItem = (False, pr.producer)
                c_it: RankItem = (False, pr.consumer)
                if p_it not in item_set or c_it not in item_set:
                    continue
                if pr.shift_barrier:
                    sp_v, sq_v = sol_shifts[pr.producer], sol_shifts[pr.consumer]
                    if sp_v < sq_v:
                        add_tie_arc(p_it, c_it)
                    elif sp_v > sq_v:
                        add_tie_arc(c_it, p_it)
                    continue
                if pr.barrier:
                    sp_v, sq_v = sol_shifts[pr.producer], sol_shifts[pr.consumer]
                    if (sp_v == 0 and sq_v == 0) or sp_v < sq_v:
                        add_tie_arc(p_it, c_it)
                    elif sp_v > sq_v:
                        add_tie_arc(c_it, p_it)
                    continue
                ds_v = (
                    0
                    if pr.scope == "none"
                    else sol_shifts[pr.producer]
                    if pr.scope == "producer"
                    else -sol_shifts[pr.consumer]
                    if pr.scope == "consumer"
                    else sol_shifts[pr.producer] - sol_shifts[pr.consumer]
                )
                if ds_v + pr.distance == 0:
                    add_tie_arc(p_it, c_it)
                elif (pr.rf_war or pr.dm_war) and ds_v + pr.distance > 0:
                    add_tie_arc(c_it, p_it)
            for eid, u_int, all_cons, dist, scope, *_rest in active_edges:
                e_it: RankItem = (True, eid)
                if e_it not in item_set:
                    continue
                if u_int is not None:
                    add_tie_arc((False, u_int), e_it)
                u_sh = 0 if u_int is None else sol_shifts[u_int]
                for c_int in all_cons:
                    wk = (
                        0
                        if scope == "none"
                        else u_sh
                        if scope == "producer"
                        else -sol_shifts[c_int]
                        if scope == "consumer"
                        else u_sh - sol_shifts[c_int]
                    ) + dist
                    if wk == 0:
                        add_tie_arc(e_it, (False, c_int))
                    elif edge_war.get(eid, False) and wk > 0:
                        add_tie_arc((False, c_int), e_it)

            def emit_prio(it: RankItem) -> int:
                engs = item_excl_engines.get((it, 0), ())
                is_sh = not it[0] and sol_shifts.get(it[1], 0) > 0
                is_root = not it[0] and it[1] in root_tdma and not is_sh
                if 2 in engs and not is_root:
                    return 0
                if 1 in engs and 0 not in engs and is_sh:
                    return 0
                if 0 in engs:
                    return 1
                if 2 in engs or 3 in engs:
                    return 2
                if 1 in engs:
                    return 3
                return 4

            def order_key(
                it: RankItem,
                st_m: dict[RankItem, int] = st_of,
                dur_m: dict[RankItem, int] = dur_of,
            ) -> tuple[int, int, int, int, int]:
                return (st_m[it], 0 if dur_m[it] == 0 else 1, emit_prio(it), int(it[0]), it[1])

            ready_q = sorted((it for it in items_0 if tie_in[it] == 0), key=order_key)
            ordered: list[RankItem] = []
            while ready_q:
                u_it = ready_q.pop(0)
                ordered.append(u_it)
                for v_it in tie_adj[u_it]:
                    tie_in[v_it] -= 1
                    if tie_in[v_it] == 0:
                        ready_q.append(v_it)
                        ready_q.sort(key=order_key)
            if len(ordered) < len(items_0):
                if not multi_shape:
                    return Stage2Invalid("cyclic rank projection")
                fb_items: list[tuple[int, bool, int]] = [
                    (int(cur.value(rank_vars[o])), False, o) for o in seg_ops
                ]
                for eid in seg_eids:
                    fb_items.append((int(cur.value(edge_rank_vars[eid])), True, eid))
                fb_items.sort()
                ranks[path] = tuple(item_id for _, is_e, item_id in fb_items if not is_e)
                for pos, (_, is_e, item_id) in enumerate(fb_items):
                    if is_e:
                        edge_ranks[item_id] = pos
                continue
            ranks[path] = tuple(it[1] for it in ordered if not it[0])
            for pos, it in enumerate(ordered):
                if it[0]:
                    edge_ranks[it[1]] = pos
    edge_shifts = {
        eid: (0 if u_int is None else sol_shifts[u_int])
        for eid, u_int, *_ in active_edges
    }
    witness = SolvedWitness(
        tiles=dict(choice.tiles),
        hoists=dict(choice.hoists),
        shifts=sol_shifts,
        timings=timings,
        ranks=ranks,
        edge_ranks=edge_ranks,
        edge_shifts=edge_shifts,
        layouts=dict(choice.layouts),
        edges={eid: pidx for eid, _u, _c, _d, _sc, _lu, _lw, pidx, _t in active_edges},
        methods=dict(choice.methods),
    )
    sol = program.build_solution(witness)
    tie_key = (
        sum(sol_shifts.values()),
        sum(tm.starts[o] for tm in timings for o in op_ids),
    )
    if is_primary_opt:
        return Stage2Optimal(sol, z_val, ties_proved, tie_key)
    return Stage2Bounded(sol, z_val, dual_z, tie_key)
