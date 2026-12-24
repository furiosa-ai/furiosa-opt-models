"""Canonical 4-part `Program` builder over native `ScheduleIr`, `VisaIr`, and 3-axis `Space`."""

from __future__ import annotations

from dataclasses import replace

from ...cost.events import count_error, fold_trips
from ...ir.schedule.algebra import iter_folds
from ...ir.schedule.ir import (
    Branch,
    Count,
    Dm,
    Fold,
    Loop,
    Op,
    OpId,
    ScheduleIr,
    Stmt,
    Val,
    ValId,
    ValueType,
    Vrf,
)
from ...ir.schedule.method import ExecMethod
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ..space import legality as leg
from ..space import sequence as seq_sp
from ..space.frontier import DomainPage, FrontierStats, intersect_supports, page_domain
from ..space.method import legal_methods
from ..space.operand import LayoutChoice, is_hbm_vt, scale_owner_ok, validate_choice_outputs
from ..space.proof import Envelope
from ..space.tensor import TransferPlan, all_tensor_choices, transfer_alternatives
from ..space.tiles import value_tile_error
from . import model as pm
from .constraints import CapContext, build_capacities, resolve_consumers
from .law import Capacity, Demand, ResourceId, ShiftScope, Span, resource_limits
from .precedence import build_couplings, build_precedences
from .price import TilePriceCtx, physical_floor, price_edge, price_op
from .records import TransferKind

__all__ = ["build_program"]


def build_program(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    machine: Machine,
    config: pm.BuildConfig | None = None,
) -> pm.Program:
    """Assembles clean 4-part `Program(variables, parameters, constraints, objective)`."""
    cfg = config or pm.BuildConfig()
    shapes = envelope.corners()
    shape_dicts = tuple(dict(sh.axes) for sh in shapes)
    shape0, ops = shapes[-1], collect_ops(schedule.body)
    op_ids, folds = tuple(op.id for op in ops), seq_sp.collect_folds(schedule)
    raw_folds = tuple(iter_folds(schedule.body))
    fold_by_id = {f.fold_id: f for f in folds}
    raw_fold_by_id = {f.fold_id: rf for f, rf in zip(folds, raw_folds, strict=True)}
    unresolved_counts: list[str] = []
    for fid, rf in raw_fold_by_id.items():
        for bnd in (rf.start, rf.end):
            if not isinstance(bnd, Count):
                continue
            for sh in shapes:
                if sh.launch is None:
                    unresolved_counts.append(f"fold:{fid}:v{int(bnd.value)}")
                    break
                inp = next((x for x in sh.launch.inputs if x.tensor == int(bnd.value)), None)
                if inp is None or bnd.projection.index >= len(inp.words):
                    unresolved_counts.append(f"fold:{fid}:v{int(bnd.value)}")
                    break
                if (err := count_error(bnd, sh.launch)) is not None:
                    unresolved_counts.append(
                        f"RuntimeCountOutOfBounds:fold:{fid}:v{int(bnd.value)}:{err}"
                    )
                    break
    fold_domains = {
        f.fold_id: (
            seq_sp.fold_tiles(schedule, f.fold_id, envelope, machine, visa).items or (f.tile or 1,)
        )
        for f in folds
    }

    fold_of: dict[OpId, int | None] = {op.id: None for op in ops}
    direct_fold: dict[OpId, int | None] = {op.id: None for op in ops}
    for f in folds:
        for oid in f.direct_op_ids:
            fold_of[oid] = f.fold_id
            direct_fold[oid] = f.fold_id

    fold_enclosing: dict[int, tuple[int, ...]] = {}
    for f in folds:
        chain: list[int] = [f.fold_id]
        par = f.parent
        while par is not None:
            chain.append(par)
            par = fold_by_id[par].parent
        chain.reverse()
        fold_enclosing[f.fold_id] = tuple(chain)

    for f in folds:
        if f.tile and len(fold_domains[f.fold_id]) == 1:
            fs = set(f.direct_op_ids)
            enc = next(
                (e for e in folds if e.fold_id != f.fold_id and e.tile
                 and len(fold_domains[e.fold_id]) > 1 and fs <= set(e.op_ids)),
                None,
            )  # fmt: skip
            if enc is not None:
                for oid in f.direct_op_ids:
                    fold_of[oid] = enc.fold_id

    segments_list: list[pm.SegmentSpec] = []
    fold_idx_iter = iter(folds)

    def collect_segments(
        stmts: tuple[Stmt, ...], path: pm.BlockPath, scope: str, cur_fid: int | None
    ) -> None:
        direct_ops = tuple(int(st.id) for st in stmts if isinstance(st, Op))
        if direct_ops:
            segments_list.append(pm.SegmentSpec(path, scope, direct_ops, cur_fid))
        for i, st in enumerate(stmts):
            if isinstance(st, Fold):
                f_info = next(fold_idx_iter)
                collect_segments(st.body, (*path, (i, 0)), st.axis, f_info.fold_id)
            elif isinstance(st, Branch):
                collect_segments(st.then_body, (*path, (i, 0)), "", cur_fid)
                collect_segments(st.else_body, (*path, (i, 1)), "", cur_fid)

    collect_segments(schedule.body, (), "", None)
    segments = tuple(segments_list)

    def eval_fold_trips(
        fid: int, tile_override: int | None, ext: dict[str, int],
        loop_vals: dict[str, int], s_idx: int,
    ) -> int:
        rf = raw_fold_by_id[fid]
        if rf.tile is not None and tile_override is not None and tile_override != rf.tile:
            rf = rf.model_copy(update={"tile": tile_override})
        return fold_trips(rf, ext, loop_vals, schedule, shapes[s_idx].launch)

    fold_min_trips: dict[tuple[int, int], int] = {}
    for f in folds:
        fid = f.fold_id
        for t in fold_domains[fid]:
            mt_vals: list[int] = []
            for si, sh_d in enumerate(shape_dicts):
                ext = dict(sh_d)
                if f.axis in ext:
                    ext[f.axis] = min(ext[f.axis], envelope.min_extent(f.axis, t))
                else:
                    ext[f.axis] = envelope.min_extent(f.axis, f.tile or t or 1)
                mt_vals.append(eval_fold_trips(fid, t if f.tile is not None else None, ext, {}, si))
            fold_min_trips[(fid, t)] = min(mt_vals, default=0)

    # Fast-path provable static VRF overflow check (`constraints.py:133-142`) before expensive
    # layout/transfer enumeration when `enforce_ppn` is active.
    if cfg.compiler.enforce_ppn:
        op_by_early = {o.id: o for o in ops}
        vrf_lim_early = resource_limits(machine, cfg.compiler)[int(ResourceId.VRF)]
        for f in folds:
            if f.tile is None:
                continue
            ext_vrf_b = 0
            ext_vrf_n = 0
            for oid in f.direct_op_ids:
                op_e = op_by_early[oid]
                if any(isinstance(schedule.values[v], Vrf) for v in op_e.outs) and not any(
                    isinstance(a, Val) and a.val in f.def_ids for a in op_e.args
                ):
                    ext_vrf_n += 1
                    ext_vrf_b += sum(
                        schedule.values[v].slice_size()
                        for v in op_e.outs
                        if isinstance(schedule.values[v], Vrf)
                    )
            if ext_vrf_n > 1 and ext_vrf_b > vrf_lim_early:
                limits = resource_limits(machine, cfg.compiler)
                seq_v_e = pm.SequenceVars(
                    fold_domains,
                    frozenset(),
                    {oid: 0 for oid in op_ids},
                    fold_of,
                    segments=segments,
                    fold_enclosing=fold_enclosing,
                    fold_min_trips=fold_min_trips,
                )
                vars_e = pm.Variables(
                    op_ids,
                    seq_v_e,
                    pm.TensorVars({oid: () for oid in op_ids}, ()),
                    pm.MethodVars({oid: () for oid in op_ids}),
                )
                params_e = pm.Parameters(
                    shapes,
                    {oid: {} for oid in op_ids},
                    {},
                    tuple(1 for _ in shapes),
                    limits,
                )
                caps_e = tuple(
                    Capacity(
                        int(ResourceId.VRF),
                        s_i,
                        vrf_lim_early,
                        (Demand(None, Span(None, ()), ext_vrf_b),),
                        enforce_zero_duration=True,
                    )
                    for s_i in range(len(shapes))
                )
                tgts_e = cfg.targets or tuple(
                    physical_floor(schedule, visa, sh, machine) for sh in shapes
                )
                return pm.Program(
                    vars_e,
                    params_e,
                    caps_e,
                    pm.Objective(cfg.metric, tgts_e, cfg.layers, cfg.scale),
                    unresolved_counts=tuple(unresolved_counts),
                )

    hoistable = seq_sp.hoistable_ops(schedule)
    sh_caps = seq_sp.shift_caps(schedule, visa, envelope)
    hoist_shift = seq_sp.outer_hoist_shifts(schedule, sh_caps, hoistable)
    inner_shift = frozenset(
        oid for oid, cap in sh_caps.items()
        if cap > 0 and oid not in hoist_shift
        and (fid := fold_of[oid]) is not None and fold_by_id[fid].tile is not None
    )  # fmt: skip
    if cfg.compiler.max_code_ops > 0 and 2 * len(ops) > cfg.compiler.max_code_ops:
        sh_caps = {oid: (cap if oid in inner_shift else 0) for oid, cap in sh_caps.items()}
        hoist_shift = frozenset[OpId]()
    deferred = frozenset(
        op.id
        for op in ops
        if op.args and all(not isinstance(a, Val) or a.val in schedule.inputs for a in op.args)
    )

    raw_layouts = (
        {oid: tuple(cfg.layout_overrides.get(oid, ())) for oid in op_ids}
        if cfg.layout_overrides is not None
        else all_tensor_choices(schedule, visa, shape0, machine)
    )
    prod_of: dict[ValId, OpId] = {v: op.id for op in ops for v in op.outs}
    prod_op: dict[ValId, Op] = {v: op for op in ops for v in op.outs}
    op_by_id = {o.id: o for o in ops}

    def tile_supported(op: Op, lc: LayoutChoice, is_base: bool) -> bool:
        if is_base or lc.elided:
            return True
        fid = fold_of[op.id]
        if fid is None:
            return True
        info = fold_by_id[fid]
        base_t, t_sym = info.tile or 0, info.tile_sym
        if base_t <= 0 or not t_sym:
            return True
        all_outs = tuple(lc.out_for(v) for v in op.outs) or (lc.out_layout,)
        for t in fold_domains[fid]:
            re_t = t > 0 and t != base_t
            r_pairs = tuple(
                (rv := (v.rescale(t_sym, base_t, t) if re_t else v), rv.axis_sizes())
                for v in (*all_outs, *lc.in_layouts.values())
            )
            if not any(
                value_tile_error(rv, t_sym, machine.chip, {**ax_s, **sd, t_sym: t}) is not None
                for rv, ax_s in r_pairs for sd in shape_dicts
            ):
                return True
        return False

    transfer_cache: dict[tuple[ValueType, ValueType], tuple[TransferPlan, ...]] = {}

    def cached_transfers(src_vt: ValueType, dst_vt: ValueType) -> tuple[TransferPlan, ...]:
        key = (src_vt, dst_vt)
        if (hit := transfer_cache.get(key)) is not None:
            return hit
        if cfg.layout_overrides is None and isinstance(src_vt, Dm) and isinstance(dst_vt, Dm):
            eff_dm = {**src_vt.axis_sizes(), **dst_vt.axis_sizes(), **dict(shape0.axes)}
            if src_vt.per_chip_size(eff_dm) != dst_vt.per_chip_size(eff_dm):
                transfer_cache[key] = ()
                return ()
        raw_plans = transfer_alternatives(src_vt, dst_vt, shape0, machine).items
        plans = (
            raw_plans
            if is_hbm_vt(src_vt)
            else tuple(p for p in raw_plans if p.kind is not TransferKind.HBM_MULTICAST)
        )
        transfer_cache[key] = plans
        return plans

    env_bounds = {ax.axis: ax.span.stop - 1 for ax in envelope.axes if ax.span}
    methods_cache: dict[tuple[OpId, int], tuple[ExecMethod, ...]] = {}

    def cached_methods(op: Op, lc: LayoutChoice) -> tuple[ExecMethod, ...]:
        key = (op.id, id(lc))
        if (hit := methods_cache.get(key)) is not None:
            return hit
        items = legal_methods(op, lc, visa, machine, scope=(schedule, env_bounds)).items
        methods_cache[key] = items
        return items

    def boundary_supported(lc: LayoutChoice) -> bool:
        if lc.elided:
            return True
        for vid, dst_vt in lc.in_layouts.items():
            if vid in prod_of:
                continue
            src_vt = schedule.values.get(vid)
            if (
                src_vt is not None
                and src_vt != dst_vt
                and not cached_transfers(src_vt, dst_vt)
            ):
                return False
        return True

    layouts: dict[OpId, tuple[LayoutChoice, ...]] = {}
    dropped_counts: dict[OpId, int] = {}
    for op in ops:
        kept, n_drop = intersect_supports(
            raw_layouts[op.id],
            lambda lc, cur=op: (
                validate_choice_outputs(cur, lc, schedule)
                and bool(cached_methods(cur, lc))
                and tile_supported(cur, lc, lc.is_base)
                and boundary_supported(lc)
            ),
        )
        layouts[op.id] = kept
        dropped_counts[op.id] = n_drop

    def build_edge_specs(
        cur_layouts: dict[OpId, tuple[LayoutChoice, ...]],
    ) -> list[tuple[OpId | None, OpId, ValId, dict[tuple[int, int], tuple[TransferPlan, ...]]]]:
        specs: list[
            tuple[OpId | None, OpId, ValId, dict[tuple[int, int], tuple[TransferPlan, ...]]]
        ] = []
        seen: set[tuple[OpId | None, OpId, ValId]] = set()
        for w_op in ops:
            arg_vals = tuple(dict.fromkeys((
                *(a.val for a in w_op.args if isinstance(a, Val)),
                *(lc.source for lc in cur_layouts[w_op.id] if lc.source is not None),
            )))  # fmt: skip
            for val_id in arg_vals:
                u_id = prod_of.get(val_id)
                if u_id == w_op.id or (u_id, w_op.id, val_id) in seen:
                    continue
                seen.add((u_id, w_op.id, val_id))
                plans_by_pair: dict[tuple[int, int], tuple[TransferPlan, ...]] = {}
                if u_id is None:
                    src_vt = schedule.values.get(val_id)
                    if src_vt is None:
                        continue
                    for lw, w_lc in enumerate(cur_layouts[w_op.id]):
                        if (dst_vt := w_lc.in_layouts.get(val_id)) is None or src_vt == dst_vt:
                            continue
                        plans_by_pair[(0, lw)] = (
                            () if w_lc.elided else cached_transfers(src_vt, dst_vt)
                        )
                else:
                    u_op = op_by_id[u_id]
                    for lu, u_lc in enumerate(cur_layouts[u_id]):
                        src_vt = u_lc.out_for(val_id)
                        for lw, w_lc in enumerate(cur_layouts[w_op.id]):
                            if not scale_owner_ok(u_op, u_lc, w_op, w_lc, prod_op):
                                plans_by_pair[(lu, lw)] = ()
                                continue
                            if (dst_vt := w_lc.in_layouts.get(val_id)) is None or src_vt == dst_vt:
                                continue
                            plans_by_pair[(lu, lw)] = (
                                ()
                                if u_lc.elided or w_lc.elided
                                else cached_transfers(src_vt, dst_vt)
                            )
                if plans_by_pair:
                    specs.append((u_id, w_op.id, val_id, plans_by_pair))
        return specs

    edge_specs = build_edge_specs(layouts)
    alive: dict[OpId, set[int]] = {oid: set(range(len(layouts[oid]))) for oid in op_ids}
    changed = True
    while changed:
        changed = False
        for u_id, w_id, _val_id, plans_by_pair in edge_specs:
            aw = alive[w_id]
            if u_id is None:
                if not aw:
                    continue
                ok_w = {
                    lw for lw in aw
                    if (0, lw) not in plans_by_pair or bool(plans_by_pair[(0, lw)])
                }
                if len(ok_w) < len(aw):
                    alive[w_id] = ok_w
                    changed = True
                continue
            au = alive[u_id]
            if not au or not aw:
                continue
            ok_u = {
                lu for lu in au
                if any((lu, lw) not in plans_by_pair or bool(plans_by_pair[(lu, lw)]) for lw in aw)
            }
            ok_w = {
                lw for lw in aw
                if any(
                    (lu, lw) not in plans_by_pair or bool(plans_by_pair[(lu, lw)])
                    for lu in ok_u
                )
            }
            if len(ok_u) < len(au):
                alive[u_id] = ok_u
                changed = True
            if len(ok_w) < len(aw):
                alive[w_id] = ok_w
                changed = True

    for oid in op_ids:
        surv = alive[oid]
        if len(surv) < len(layouts[oid]):
            dropped_counts[oid] += len(layouts[oid]) - len(surv)
            layouts[oid] = tuple(lc for idx, lc in enumerate(layouts[oid]) if idx in surv)

    frontier_pages: dict[OpId, DomainPage] = {}
    if cfg.page_budget is not None:
        for oid in op_ids:
            if len(layouts[oid]) > cfg.page_budget:
                pg = page_domain(layouts[oid], budget=cfg.page_budget)
                pg = replace(pg, stats=replace(pg.stats, unsupported=dropped_counts[oid]))
                frontier_pages[oid] = pg
                layouts[oid] = pg.active
            else:
                n_a = len(layouts[oid])
                frontier_pages[oid] = DomainPage(
                    layouts[oid],
                    (),
                    FrontierStats(
                        raw=len(raw_layouts[oid]),
                        canonical=n_a + dropped_counts[oid],
                        unsupported=dropped_counts[oid],
                        active=n_a,
                    ),
                )

    methods: dict[OpId, tuple[ExecMethod, ...]] = {}
    legal_mu: dict[OpId, list[frozenset[str]]] = {}
    for op in ops:
        m_seen: dict[str, ExecMethod] = {}
        legal_mu[op.id] = [
            frozenset(
                m_seen.setdefault(m.model_dump_json(), m) and m.model_dump_json()
                for m in cached_methods(op, lc)
            )
            for lc in layouts[op.id]
        ]
        methods[op.id] = tuple(m_seen.values())
    consumers_map: dict[int, list[int]] = {int(oid): [] for oid in op_ids}
    edge_list: list[pm.EdgeDomain] = []

    def edge_scope(u: OpId, w: OpId) -> ShiftScope:
        u_in, w_in = u in inner_shift, w in inner_shift
        if u_in and not w_in:
            return ShiftScope.PRODUCER if fold_of[u] == fold_of[w] else ShiftScope.CONSUMER
        if u_in and w_in and fold_of[u] != fold_of[w]:
            return ShiftScope.NONE
        if w_in and not u_in and (fold_of[u] != fold_of[w] or sh_caps.get(u, 0) > 0):
            return ShiftScope.PRODUCER
        return ShiftScope.BOTH

    for w_op in ops:
        arg_vals = tuple(dict.fromkeys((
            *(a.val for a in w_op.args if isinstance(a, Val)),
            *(lc.source for lc in layouts[w_op.id] if lc.source is not None),
        )))  # fmt: skip
        for val_id in arg_vals:
            u_id = prod_of.get(val_id)
            if u_id is None or u_id == w_op.id:
                continue
            if int(w_op.id) not in consumers_map[int(u_id)]:
                consumers_map[int(u_id)].append(int(w_op.id))

    for u_id, w_id, val_id, plans_by_pair in build_edge_specs(layouts):
        eid = pm.EdgeId(len(edge_list))
        sc = ShiftScope.NONE if u_id is None else edge_scope(u_id, w_id)
        e_war = u_id is not None and any(
            (wt := layouts[w_id][lw].in_layouts.get(val_id)) is not None and not is_hbm_vt(wt)
            for _lu, lw in plans_by_pair
        )
        edge_list.append(pm.EdgeDomain(eid, u_id, w_id, val_id, plans_by_pair, 0, sc, war=e_war))

    seq_vars = pm.SequenceVars(
        fold_domains,
        hoistable,
        sh_caps,
        fold_of,
        inner_shift,
        deferred,
        segments=segments,
        fold_enclosing=fold_enclosing,
        fold_min_trips=fold_min_trips,
    )
    variables = pm.Variables(
        op_ids, seq_vars, pm.TensorVars(layouts, tuple(edge_list)), pm.MethodVars(methods)
    )

    trips_cache: dict[tuple[tuple[int, ...], int | None, int, int], int] = {}

    def domain_trips(
        chain: tuple[int, ...],
        var_fid: int | None,
        tile: int,
        s_idx: int,
    ) -> int:
        if not chain:
            return 1
        ckey = (chain, var_fid, tile, s_idx)
        if (hit := trips_cache.get(ckey)) is not None:
            return hit
        t_map = {var_fid: tile} if var_fid is not None and tile > 0 else {}
        ext = dict(shape_dicts[s_idx])

        def walk_chain(idx: int, loop_vals: dict[str, int]) -> int:
            fid = chain[idx]
            rf = raw_fold_by_id[fid]
            t_ov = t_map.get(fid)
            tr = eval_fold_trips(fid, t_ov if rf.tile is not None else None, ext, loop_vals, s_idx)
            if tr <= 0:
                return 0
            if idx + 1 >= len(chain):
                return tr
            nxt_rf = raw_fold_by_id[chain[idx + 1]]
            dep = any(
                isinstance(b, Loop) and b.var == rf.var for b in (nxt_rf.start, nxt_rf.end)
            )
            if not dep:
                return tr * walk_chain(idx + 1, loop_vals)
            return sum(walk_chain(idx + 1, {**loop_vals, rf.var: step}) for step in range(tr))

        res_t = walk_chain(0, {})
        trips_cache[ckey] = res_t
        return res_t

    def trips_for_op(oid: OpId, tile: int, hoisted: bool, s_idx: int) -> int:
        dfid = direct_fold[oid]
        if dfid is None:
            return 1
        chain = fold_enclosing[dfid]
        if hoisted:
            chain = chain[:-1]
        if not chain:
            return 1
        return domain_trips(chain, fold_of[oid], tile, s_idx)

    def trips_for_edge(
        u_id: OpId | None, w_id: OpId, fid: int | None, tile: int, s_idx: int
    ) -> int:
        if u_id is None:
            return 1
        df_u, df_w = direct_fold[u_id], direct_fold[w_id]
        chain_u = fold_enclosing[df_u] if df_u is not None else ()
        chain_w = fold_enclosing[df_w] if df_w is not None else ()
        chain = chain_u if len(chain_u) >= len(chain_w) else chain_w
        if not chain:
            return 1
        return domain_trips(chain, fid, tile, s_idx)

    op_costs: dict[OpId, dict[pm.OpKey, tuple[pm.ShapeCost, ...]]] = {}
    for op in ops:
        fid = fold_of[op.id]
        t_dom = fold_domains[fid] if fid is not None else (0,)
        info = fold_by_id[fid] if fid is not None else None
        base_t = (info.tile or 0) if info is not None else 0
        t_sym = info.tile_sym if info is not None else ""
        h_dom = (False, True) if op.id in hoistable else (False,)
        tbl: dict[pm.OpKey, tuple[pm.ShapeCost, ...]] = {}
        for t in t_dom:
            re_t = t > 0 and base_t > 0 and t != base_t and bool(t_sym)
            for lu, lc in enumerate(layouts[op.id]):
                if not validate_choice_outputs(op, lc, schedule):
                    continue
                if not lc.is_base and not lc.elided and t > 0 and base_t > 0 and t_sym:
                    all_outs = tuple(lc.out_for(v) for v in op.outs) or (lc.out_layout,)
                    r_pairs = tuple(
                        (rv := (v.rescale(t_sym, base_t, t) if re_t else v), rv.axis_sizes())
                        for v in (*all_outs, *lc.in_layouts.values())
                    )
                    if any(
                        value_tile_error(rv, t_sym, machine.chip, {**ax_s, **sd, t_sym: t})
                        is not None
                        for rv, ax_s in r_pairs for sd in shape_dicts
                    ):  # fmt: skip
                        continue
                allowed_m = legal_mu[op.id][lu]
                src_loc = lc.source is not None and info is not None and lc.source in info.def_ids
                for mu, meth in enumerate(methods[op.id]):
                    if meth.model_dump_json() not in allowed_m:
                        continue
                    for ho in h_dom:
                        if ho and src_loc:
                            continue
                        row = tuple(
                            price_op(
                                op, lc, meth, visa,
                                TilePriceCtx(
                                    t, base_t, t_sym, trips_for_op(op.id, t, ho, si),
                                    sh, machine, cfg.compiler,
                                ),
                            )
                            for si, sh in enumerate(shapes)
                        )  # fmt: skip
                        tbl[(t, lu, mu, ho)] = row
        op_costs[op.id] = tbl

    edge_price_cache: dict[
        tuple[TransferPlan, ValueType, int, int, str, int, int], pm.ShapeCost
    ] = {}

    def cached_price_edge(
        plan: TransferPlan,
        dst_vt: ValueType,
        t_info: tuple[int, int, str, int],
        si: int,
    ) -> pm.ShapeCost:
        t_v, base_t_v, t_sym_v, tr_v = t_info
        ck = (plan, dst_vt, t_v, base_t_v, t_sym_v, tr_v, si)
        if (hit := edge_price_cache.get(ck)) is not None:
            return hit
        val = price_edge(
            plan,
            dst_vt,
            TilePriceCtx(t_v, base_t_v, t_sym_v, tr_v, shapes[si], machine, cfg.compiler),
        )
        edge_price_cache[ck] = val
        return val

    edge_costs: dict[pm.EdgeId, dict[pm.EdgeKey, tuple[pm.ShapeCost, ...]]] = {}
    for edge in edge_list:
        p_fid = None if edge.producer is None else fold_of[edge.producer]
        fid = (
            None
            if edge.producer is None
            else (p_fid if p_fid is not None else fold_of[edge.consumer])
        )
        t_dom = fold_domains[fid] if fid is not None else (0,)
        info = fold_by_id[fid] if fid is not None else None
        base_t, t_sym = (info.tile or 0) if info is not None else 0, info.tile_sym if info else ""
        etbl: dict[pm.EdgeKey, tuple[pm.ShapeCost, ...]] = {}
        for (lu, lw), plans in edge.plans.items():
            dst_vt = layouts[edge.consumer][lw].in_layouts[edge.val]
            for pidx, plan in enumerate(plans):
                for t in t_dom:
                    row = tuple(
                        cached_price_edge(
                            plan,
                            dst_vt,
                            (
                                t,
                                base_t,
                                t_sym,
                                trips_for_edge(edge.producer, edge.consumer, fid, t, si),
                            ),
                            si,
                        )
                        for si in range(len(shapes))
                    )
                    etbl[(t, lu, lw, pidx)] = row
        edge_costs[edge.id] = etbl

    smax, horizons = max(sh_caps.values(), default=0), list[int]()
    for s in range(len(shapes)):
        oc, ec = op_costs, edge_costs
        o_t = sum(max((r[s].duration_ticks for r in oc[o].values()), default=0) for o in op_ids)
        e_t = sum(max((r[s].duration_ticks for r in t.values()), default=0) for t in ec.values())
        horizons.append(max(1, (o_t + e_t) * (smax + 2) + 10))

    limits = resource_limits(machine, cfg.compiler)
    parameters = pm.Parameters(shapes, op_costs, edge_costs, tuple(horizons), limits)
    vrf_half = leg.vrf_half_cap(machine)
    big_vrf_ops = frozenset(
        int(op.id)
        for op in ops
        if (ow := visa.ops.get(op.id)) is not None and ow.scratch.vrf > vrf_half
    )
    dm_lim = leg.large_dm_scratch_limit(machine)
    big_dm_ops = frozenset(
        int(op.id)
        for op in ops
        if (ow := visa.ops.get(op.id)) is not None and ow.scratch.slice_dm > dm_lim
    )
    precs = build_precedences(
        schedule, ops, variables, machine.chip.cluster.pe.sram.trf, (big_vrf_ops, big_dm_ops)
    )
    elidable = frozenset(
        int(o.id) for o in ops if o.is_transfer and any(lc.elided for lc in layouts[o.id])
    )
    t_sets = tuple(
        frozenset(int(o) for o in f.op_ids)
        for f in folds
        if f.tile is not None
        and (
            f.has_count
            or any(
                eval_fold_trips(f.fold_id, t, dict(sd), {}, si) > 1
                for t in fold_domains[f.fold_id]
                for si, sd in enumerate(shape_dicts)
            )
        )
    )
    cons_tup = resolve_consumers(consumers_map, elidable, t_sets)
    op_by_id = {o.id: o for o in ops}
    ext_vrf = frozenset(
        int(oid) for f in folds if f.tile is not None for oid in f.direct_op_ids
        if any(isinstance(schedule.values[v], Vrf) for v in op_by_id[oid].outs)
        and not any(isinstance(a, Val) and a.val in f.def_ids for a in op_by_id[oid].args)
    )  # fmt: skip
    cap_ctx = CapContext(cons_tup, visa.static, machine, cfg.compiler, ext_vrf)
    caps = build_capacities(variables, parameters, cap_ctx)
    coups = build_couplings(schedule, ops, hoistable, hoist_shift)
    targets = cfg.targets or tuple(physical_floor(schedule, visa, sh, machine) for sh in shapes)
    obj = pm.Objective(cfg.metric, targets, cfg.layers, cfg.scale)
    return pm.Program(
        variables,
        parameters,
        (*precs, *caps, *coups),
        obj,
        frontier_pages=frontier_pages,
        unresolved_counts=tuple(unresolved_counts),
    )
