"""CP-SAT modulo precedences (coupled to shared 1D rank) and per-tile guarded edge transfers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from ortools.sat.python import cp_model, cp_model_helper

from .modulo import (
    ModelVars,
    before_lit,
    bool_and,
    bool_conjunction,
    enforce_if,
    item_before_lit,
    item_same_hoist_lit,
    same_hoist_lit,
)
from .protocol import EdgeDomainLike, PrecedenceLike, ProgramLike

__all__ = ["add_edge_transfers", "add_precedences"]


def add_precedences(
    model: cp_model.CpModel, precs: Sequence[PrecedenceLike], mv: ModelVars
) -> None:
    """Adds modulo precedence inequalities across all shapes and couples same-segment 1D ranks."""
    smax = max(mv.shift_max.values(), default=0)
    zero_sh = frozenset(op for op, cap in mv.shift_max.items() if cap <= 0)
    for p_idx, pr in enumerate(precs):
        act: cp_model.IntVar | None = None
        if pr.consumer_layouts is not None:
            lits = [
                mv.layout_lits[(pr.consumer, lu)]
                for lu in sorted(pr.consumer_layouts)
                if (pr.consumer, lu) in mv.layout_lits
            ]
            if not lits:
                continue
            if len(lits) == 1:
                act = lits[0]
            else:
                act = model.new_bool_var(f"pa_{p_idx}")
                model.add_max_equality(act, lits)

        def gate(c: cp_model.Constraint, lit: cp_model_helper.Literal | None = act) -> None:
            if lit is not None:
                enforce_if(c, lit)

        same_seg = (
            pr.producer != pr.consumer
            and pr.producer in mv.seg_of
            and mv.seg_of[pr.producer] == mv.seg_of.get(pr.consumer)
        )
        sh_eq_h = same_hoist_lit(model, pr.producer, pr.consumer, mv) if same_seg else None

        def enforce_rank(
            src: int,
            dst: int,
            cond: cp_model_helper.Literal | None,
            tag: str,
            bound: tuple[bool, cp_model_helper.Literal | None] = (same_seg, sh_eq_h),
        ) -> None:
            on_seg, heq = bound
            if not on_seg:
                return
            rk_lit = before_lit(model, src, dst, mv)
            parts: list[cp_model_helper.Literal] = []
            if cond is not None:
                parts.append(cond)
            if heq is not None:
                parts.append(heq)
            if not parts:
                model.add(rk_lit == 1)
            elif len(parts) == 1:
                model.add_implication(parts[0], rk_lit)
            else:
                conj = bool_conjunction(model, parts, tag)
                model.add_implication(conj, rk_lit)

        if pr.shift_barrier:
            if smax > 0:
                p_z, c_z = pr.producer in zero_sh, pr.consumer in zero_sh
                if p_z and not c_z:
                    c_pos = model.new_bool_var(f"sbcp_{p_idx}")
                    enforce_if(model.add(mv.shifts[pr.consumer] > 0), c_pos)
                    enforce_if(model.add(mv.shifts[pr.consumer] == 0), c_pos.negated())
                    l_cp = (
                        bool_and(model, act, c_pos, f"sbcp_g_{p_idx}")
                        if act is not None
                        else c_pos
                    )
                    enforce_rank(pr.producer, pr.consumer, l_cp, f"sb_rp_{p_idx}")
                elif c_z and not p_z:
                    p_pos = model.new_bool_var(f"sbpp_{p_idx}")
                    enforce_if(model.add(mv.shifts[pr.producer] > 0), p_pos)
                    enforce_if(model.add(mv.shifts[pr.producer] == 0), p_pos.negated())
                    l_pp = (
                        bool_and(model, act, p_pos, f"sbpp_g_{p_idx}")
                        if act is not None
                        else p_pos
                    )
                    enforce_rank(pr.consumer, pr.producer, l_pp, f"sb_rc_{p_idx}")
                elif not p_z and not c_z:
                    sh_p, sh_c = mv.shifts[pr.producer], mv.shifts[pr.consumer]
                    p_lt = model.new_bool_var(f"sblt_{p_idx}")
                    p_gt = model.new_bool_var(f"sbgt_{p_idx}")
                    p_eq = model.new_bool_var(f"sbeq_{p_idx}")
                    model.add_exactly_one([p_lt, p_gt, p_eq])
                    enforce_if(model.add(sh_p < sh_c), p_lt)
                    enforce_if(model.add(sh_p > sh_c), p_gt)
                    enforce_if(model.add(sh_p == sh_c), p_eq)
                    l_lt = (
                        bool_and(model, act, p_lt, f"sblt_g_{p_idx}")
                        if act is not None
                        else p_lt
                    )
                    l_gt = (
                        bool_and(model, act, p_gt, f"sbgt_g_{p_idx}")
                        if act is not None
                        else p_gt
                    )
                    enforce_rank(pr.producer, pr.consumer, l_lt, f"sb_rlt_{p_idx}")
                    enforce_rank(pr.consumer, pr.producer, l_gt, f"sb_rgt_{p_idx}")
            continue
        if pr.barrier:
            p_z, c_z = pr.producer in zero_sh, pr.consumer in zero_sh
            for s in range(mv.num_shapes):
                p_en, c_st = mv.ends[(pr.producer, s)], mv.starts[(pr.consumer, s)]
                if smax == 0 or (p_z and c_z):
                    gate(model.add(p_en <= c_st))
                    if s == 0:
                        enforce_rank(pr.producer, pr.consumer, act, f"brz_{p_idx}")
                elif p_z:
                    c_zero = model.new_bool_var(f"bcz_{p_idx}_{s}")
                    enforce_if(model.add(mv.shifts[pr.consumer] == 0), c_zero)
                    enforce_if(model.add(mv.shifts[pr.consumer] > 0), c_zero.negated())
                    l_cz = (
                        bool_and(model, act, c_zero, f"bczg_{p_idx}_{s}")
                        if act is not None
                        else c_zero
                    )
                    enforce_if(model.add(p_en <= c_st), l_cz)
                    if s == 0:
                        enforce_rank(pr.producer, pr.consumer, act, f"brp_{p_idx}")
                elif c_z:
                    p_zero = model.new_bool_var(f"bpz_{p_idx}_{s}")
                    enforce_if(model.add(mv.shifts[pr.producer] == 0), p_zero)
                    enforce_if(model.add(mv.shifts[pr.producer] > 0), p_zero.negated())
                    l_pz = (
                        bool_and(model, act, p_zero, f"bpzg_{p_idx}_{s}")
                        if act is not None
                        else p_zero
                    )
                    l_pn = (
                        bool_and(model, act, p_zero.negated(), f"bpng_{p_idx}_{s}")
                        if act is not None
                        else p_zero.negated()
                    )
                    enforce_if(model.add(p_en <= c_st), l_pz)
                    if s == 0:
                        enforce_rank(pr.producer, pr.consumer, l_pz, f"brc0_{p_idx}")
                        enforce_rank(pr.consumer, pr.producer, l_pn, f"brc1_{p_idx}")
                else:
                    sh_p, sh_c = mv.shifts[pr.producer], mv.shifts[pr.consumer]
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
                    l_bz = (
                        bool_and(model, act, both_z, f"bbzg_{p_idx}_{s}")
                        if act is not None
                        else both_z
                    )
                    l_lt = (
                        bool_and(model, act, p_lt, f"bltg_{p_idx}_{s}")
                        if act is not None
                        else p_lt
                    )
                    l_gt = (
                        bool_and(model, act, p_gt, f"bgtg_{p_idx}_{s}")
                        if act is not None
                        else p_gt
                    )
                    enforce_if(model.add(p_en <= c_st), l_bz)
                    if s == 0:
                        enforce_rank(pr.producer, pr.consumer, l_bz, f"brb0_{p_idx}")
                        enforce_rank(pr.producer, pr.consumer, l_lt, f"brbl_{p_idx}")
                        enforce_rank(pr.consumer, pr.producer, l_gt, f"brbg_{p_idx}")
            continue
        for s in range(mv.num_shapes):
            p_en, p_st = mv.ends[(pr.producer, s)], mv.starts[(pr.producer, s)]
            c_st, c_en = mv.starts[(pr.consumer, s)], mv.ends[(pr.consumer, s)]
            per_s = mv.periods[s]
            match pr.scope:
                case "none":
                    gate(model.add(p_en - c_st <= pr.distance * per_s))
                    if s == 0 and pr.distance == 0:
                        enforce_rank(pr.producer, pr.consumer, act, f"prn_{p_idx}")
                    continue
                case "producer":
                    p_z, c_z = pr.producer in zero_sh, True
                case "consumer":
                    p_z, c_z = True, pr.consumer in zero_sh
                case _:
                    p_z, c_z = pr.producer in zero_sh, pr.consumer in zero_sh
                    if smax > 0 and not c_z and s == 0:
                        gate(
                            model.add(
                                mv.shifts[pr.producer] >= mv.shifts[pr.consumer] - pr.distance
                            )
                        )
                    if smax > 1 and not p_z and s == 0 and pr.distance == 0 and not pr.barrier:
                        gate(
                            model.add(
                                mv.shifts[pr.producer] <= (1 if c_z else mv.shifts[pr.consumer] + 1)
                            )
                        )
            if smax == 0 or (p_z and c_z):
                gate(model.add(p_en - c_st <= pr.distance * per_s))
                if s == 0 and pr.distance == 0:
                    enforce_rank(pr.producer, pr.consumer, act, f"prz_{p_idx}")
                if pr.rf_war and pr.distance > 0 and pr.producer != pr.consumer:
                    gate(model.add(c_en <= p_st))
                if (
                    (pr.rf_war or pr.dm_war)
                    and pr.distance > 0
                    and s == 0
                    and pr.producer != pr.consumer
                ):
                    enforce_rank(pr.consumer, pr.producer, act, f"przw_{p_idx}")
            elif smax == 1 and pr.distance == 0:
                sh_p, sh_c = mv.shifts[pr.producer], mv.shifts[pr.consumer]
                if p_z:
                    gate(model.add(p_en <= c_st))
                    if s == 0:
                        enforce_rank(pr.producer, pr.consumer, act, f"prp_{p_idx}")
                elif c_z:
                    l_eq = (
                        bool_and(model, act, sh_p.negated(), f"peq_{p_idx}_{s}")
                        if act is not None
                        else sh_p.negated()
                    )
                    enforce_if(model.add(p_en <= c_st), l_eq)
                    if s == 0:
                        enforce_rank(pr.producer, pr.consumer, l_eq, f"prc_{p_idx}")
                    if pr.rf_war or pr.dm_war:
                        l_w = (
                            bool_and(model, act, sh_p, f"pwr_{p_idx}_{s}")
                            if act is not None
                            else sh_p
                        )
                        if pr.rf_war:
                            enforce_if(model.add(c_en <= p_st), l_w)
                        if s == 0:
                            enforce_rank(pr.consumer, pr.producer, l_w, f"prw_{p_idx}")
                else:
                    same = model.new_bool_var(f"ps_{p_idx}_{s}")
                    enforce_if(model.add(sh_p == sh_c), same)
                    enforce_if(model.add(sh_p != sh_c), same.negated())
                    l_eq = (
                        bool_and(model, act, same, f"peq_{p_idx}_{s}")
                        if act is not None
                        else same
                    )
                    enforce_if(model.add(p_en <= c_st), l_eq)
                    if s == 0:
                        enforce_rank(pr.producer, pr.consumer, l_eq, f"prb_{p_idx}")
                    if pr.rf_war or pr.dm_war:
                        l_w = (
                            bool_and(model, act, same.negated(), f"pwr_{p_idx}_{s}")
                            if act is not None
                            else same.negated()
                        )
                        if pr.rf_war:
                            enforce_if(model.add(c_en <= p_st), l_w)
                        if s == 0:
                            enforce_rank(pr.consumer, pr.producer, l_w, f"prbw_{p_idx}")
            else:
                ds = model.new_int_var(-smax, smax, f"pds_{p_idx}_{s}")
                model.add(
                    ds == (
                        mv.shifts[pr.producer] if c_z
                        else -mv.shifts[pr.consumer] if p_z
                        else mv.shifts[pr.producer] - mv.shifts[pr.consumer]
                    )
                )  # fmt: skip
                for k in range(-smax, smax + 1):
                    fl = model.new_bool_var(f"pfl_{p_idx}_{s}_{k}")
                    enforce_if(model.add(ds == k), fl)
                    enforce_if(model.add(ds != k), fl.negated())
                    l_k = (
                        bool_and(model, act, fl, f"pak_{p_idx}_{s}_{k}")
                        if act is not None
                        else fl
                    )
                    enforce_if(model.add(p_en - c_st <= (k + pr.distance) * per_s), l_k)
                    if s == 0 and k + pr.distance == 0:
                        enforce_rank(pr.producer, pr.consumer, l_k, f"prk_{p_idx}_{k}")
                    if (pr.rf_war or pr.dm_war) and k + pr.distance > 0:
                        if pr.rf_war:
                            enforce_if(model.add(c_en <= p_st), l_k)
                        if s == 0:
                            enforce_rank(pr.consumer, pr.producer, l_k, f"prkw_{p_idx}_{k}")


OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
SolT = TypeVar("SolT")


def add_edge_transfers(
    model: cp_model.CpModel,
    program: ProgramLike[OpT, EdgeT, SolT],
    mv: ModelVars,
    mem_rids: frozenset[int] = frozenset(),
) -> None:
    """Wires conditional edge transfers with per-tile demands and fail-closed missing rows."""
    edges = program.variables.tensor.edges
    if not edges:
        return
    smax = max(mv.shift_max.values(), default=0)
    zero_sh = frozenset(op for op, cap in mv.shift_max.items() if cap <= 0)
    layouts = program.variables.tensor.layouts
    folds = program.variables.sequence.folds
    edge_costs = program.parameters.edge_costs

    def wire_plan(
        edge: EdgeDomainLike[OpT, EdgeT], pair: tuple[int, int], plan_idx: int,
        act: cp_model.IntVar, tag: str,
    ) -> None:  # fmt: skip
        eid = int(edge.id)
        u: int | None = int(edge.producer) if edge.producer is not None else None
        w = int(edge.consumer)
        lu, lw = pair
        fid = None if u is None else mv.fold_of.get(u)
        if fid is None and u is not None:
            fid = mv.fold_of.get(w)
        tiles = folds.get(fid, (0,)) if fid is not None else (0,)
        e_map = edge_costs.get(edge.id, {})
        avail_tiles = [t for t in tiles if (t, lu, lw, plan_idx) in e_map]
        if not avail_tiles:
            model.add(act == 0)
            return
        for t in tiles:
            if (t, lu, lw, plan_idx) not in e_map:
                if fid is not None and (fid, t) in mv.tile_lits:
                    model.add(act + mv.tile_lits[(fid, t)] <= 1)
                else:
                    model.add(act == 0)
        e_seg = mv.edge_seg_of.get(eid)
        if u is not None and e_seg is not None and mv.seg_of.get(u) == e_seg:
            model.add_implication(act, item_before_lit(model, (False, u), (True, eid), mv))
        same_ew_seg = e_seg is not None and mv.seg_of.get(w) == e_seg
        same_ew_h = (
            item_same_hoist_lit(model, (True, eid), (False, w), mv) if same_ew_seg else None
        )
        for s in range(mv.num_shapes):
            t_durs = [(t, e_map[(t, lu, lw, plan_idx)][s].duration_ticks) for t in avail_tiles]
            if len({d for _, d in t_durs}) == 1:
                dur_expr: int | cp_model.IntVar = t_durs[0][1]
                hi_d = t_durs[0][1]
            else:
                lo_d, hi_d = min(d for _, d in t_durs), max(d for _, d in t_durs)
                dv = model.new_int_var(lo_d, hi_d, f"etd_{tag}_{s}")
                assert fid is not None
                for t, d in t_durs:
                    enforce_if(model.add(dv == d), mv.tile_lits[(fid, t)])
                dur_expr = dv
            hor, per_s = mv.horizons[s], mv.periods[s]
            st = model.new_int_var(0, hor, f"ets_{tag}_{s}")
            en = model.new_int_var(0, hor, f"ete_{tag}_{s}")
            mv.edge_starts[(eid, lu, lw, plan_idx, s)] = st
            iv = model.new_optional_interval_var(st, dur_expr, en, act, f"etiv_{tag}_{s}")
            if u is not None:
                enforce_if(model.add(mv.ends[(u, s)] <= st), act)
            enforce_if(model.add(en <= per_s), act)
            match edge.scope:
                case "none":
                    p_zero, c_zero = True, True
                case "producer":
                    p_zero, c_zero = (u is None or u in zero_sh), True
                case "consumer":
                    p_zero, c_zero = True, w in zero_sh
                case _:
                    p_zero, c_zero = (u is None or u in zero_sh), w in zero_sh
            c_st, c_en = mv.starts[(w, s)], mv.ends[(w, s)]
            live_modes: list[tuple[cp_model.IntVar, bool]] = []
            if smax == 0 or (p_zero and c_zero):
                enforce_if(model.add(en - c_st <= edge.distance * per_s), act)
                live_modes.append((act, edge.distance > 0))
            elif smax == 1 and edge.distance == 0:
                if p_zero:
                    enforce_if(model.add(en <= c_st), act)
                    live_modes.append((act, False))
                elif c_zero:
                    assert u is not None
                    both = bool_and(model, act, mv.shifts[u].negated(), f"et0_{tag}_{s}")
                    enforce_if(model.add(en <= c_st), both)
                    live_modes.append((both, False))
                    live_modes.append((bool_and(model, act, mv.shifts[u], f"etw_{tag}_{s}"), True))
                else:
                    assert u is not None
                    same = model.new_bool_var(f"etsm_{tag}_{s}")
                    enforce_if(model.add(mv.shifts[u] == mv.shifts[w]), same)
                    enforce_if(model.add(mv.shifts[u] != mv.shifts[w]), same.negated())
                    both = bool_and(model, act, same, f"et0_{tag}_{s}")
                    enforce_if(model.add(en <= c_st), both)
                    live_modes.append((both, False))
                    live_modes.append(
                        (bool_and(model, act, same.negated(), f"etw_{tag}_{s}"), True)
                    )
            else:
                ds = model.new_int_var(-smax, smax, f"etds_{tag}_{s}")
                if c_zero:
                    assert u is not None
                    model.add(ds == mv.shifts[u])
                elif p_zero:
                    model.add(ds == -mv.shifts[w])
                else:
                    assert u is not None
                    model.add(ds == mv.shifts[u] - mv.shifts[w])
                for k in range(-smax, smax + 1):
                    flag = model.new_bool_var(f"etf_{tag}_{s}_{k}")
                    enforce_if(model.add(ds == k), flag)
                    enforce_if(model.add(ds != k), flag.negated())
                    both = bool_and(model, act, flag, f"etb_{tag}_{s}_{k}")
                    enforce_if(model.add(en - c_st <= (k + edge.distance) * per_s), both)
                    live_modes.append((both, k + edge.distance > 0))

            if s == 0 and same_ew_seg:
                ew_rk = item_before_lit(model, (True, eid), (False, w), mv)
                for m_idx, (mlit, is_wrap) in enumerate(live_modes):
                    if is_wrap:
                        continue
                    cond = (
                        mlit
                        if same_ew_h is None
                        else bool_and(model, mlit, same_ew_h, f"etrk_{tag}_{m_idx}")
                    )
                    model.add_implication(cond, ew_rk)

            by_rid: dict[int, dict[int, int]] = {}
            for t in avail_tiles:
                for rid, amt in e_map[(t, lu, lw, plan_idx)][s].resource_demands:
                    if amt > 0:
                        by_rid.setdefault(rid, {})[t] = amt

            live_cache: dict[int | None, list[cp_model.IntervalVar]] = {}
            live_ctx = (s, hor, per_s, st, c_en, tuple(live_modes), live_cache)

            def get_live_ivs(
                tile_sel: int | None,
                ctx: tuple[
                    int,
                    int,
                    cp_model.IntVar,
                    cp_model.IntVar,
                    cp_model.IntVar,
                    tuple[tuple[cp_model.IntVar, bool], ...],
                    dict[int | None, list[cp_model.IntervalVar]],
                ] = live_ctx,
            ) -> list[cp_model.IntervalVar]:
                cur_s, cur_hor, cur_per, cur_st, cur_cen, modes, cache = ctx
                if (hit := cache.get(tile_sel)) is not None:
                    return hit
                out_ivs: list[cp_model.IntervalVar] = []
                t_lit = (
                    mv.tile_lits[(fid, tile_sel)]
                    if tile_sel is not None and fid is not None and (fid, tile_sel) in mv.tile_lits
                    else None
                )
                for mi, (mlit, is_wrap) in enumerate(modes):
                    glit = (
                        mlit
                        if t_lit is None
                        else bool_and(model, mlit, t_lit, f"etl_{tag}_{cur_s}_{tile_sel}_{mi}")
                    )
                    if not is_wrap:
                        ld = model.new_int_var(0, cur_hor, f"etld_{tag}_{cur_s}_{tile_sel}_{mi}")
                        enforce_if(model.add(ld == cur_cen - cur_st), glit)
                        out_ivs.append(
                            model.new_optional_interval_var(
                                cur_st, ld, cur_cen, glit, f"etlv_{tag}_{cur_s}_{tile_sel}_{mi}"
                            )
                        )
                    else:
                        td = model.new_int_var(0, cur_hor, f"ettd_{tag}_{cur_s}_{tile_sel}_{mi}")
                        enforce_if(model.add(td == cur_per - cur_st), glit)
                        out_ivs.append(
                            model.new_optional_interval_var(
                                cur_st, td, cur_per, glit, f"ett_{tag}_{cur_s}_{tile_sel}_{mi}"
                            )
                        )
                        out_ivs.append(
                            model.new_optional_interval_var(
                                0, cur_cen, cur_cen, glit, f"eth_{tag}_{cur_s}_{tile_sel}_{mi}"
                            )
                        )
                cache[tile_sel] = out_ivs
                return out_ivs

            t_act_cache: dict[int, cp_model.IntVar] = {}
            t_iv_cache: dict[int, cp_model.IntervalVar] = {}

            for rid, per_tile in by_rid.items():
                lim = mv.resource_limits.get(rid)
                vals = {per_tile.get(t, 0) for t in avail_tiles}
                if len(avail_tiles) == 1 or len(vals) == 1:
                    amt = next(iter(vals))
                    if amt <= 0:
                        continue
                    if lim is not None and amt > lim:
                        model.add(act == 0)
                    elif rid in mem_rids:
                        for liv in get_live_ivs(None):
                            mv.edge_caps.setdefault((rid, s), []).append((liv, amt))
                    else:
                        mv.edge_caps.setdefault((rid, s), []).append((iv, amt))
                        if amt == 1 and lim == 1:
                            mv.edge_excl.setdefault((rid, s), []).append((eid, act, st, en))
                            if hi_d > 0:
                                mv.edge_loads.setdefault((rid, s), []).append((act, dur_expr, hi_d))
                    continue

                for t in avail_tiles:
                    amt = per_tile.get(t, 0)
                    if amt <= 0:
                        continue
                    assert fid is not None
                    t_lit = mv.tile_lits[(fid, t)]
                    t_act = t_act_cache.get(t)
                    if t_act is None:
                        t_act = bool_and(model, act, t_lit, f"eta_{tag}_{t}_{s}")
                        t_act_cache[t] = t_act
                    if lim is not None and amt > lim:
                        model.add(t_act == 0)
                    elif rid in mem_rids:
                        for liv in get_live_ivs(t):
                            mv.edge_caps.setdefault((rid, s), []).append((liv, amt))
                    else:
                        t_iv = t_iv_cache.get(t)
                        if t_iv is None:
                            row_d = e_map[(t, lu, lw, plan_idx)][s].duration_ticks
                            t_iv = model.new_optional_interval_var(
                                st, row_d, en, t_act, f"etiv_{tag}_{t}_{s}"
                            )
                            t_iv_cache[t] = t_iv
                        mv.edge_caps.setdefault((rid, s), []).append((t_iv, amt))
                        row_d = e_map[(t, lu, lw, plan_idx)][s].duration_ticks
                        if amt == 1 and lim == 1:
                            mv.edge_excl.setdefault((rid, s), []).append((eid, t_act, st, en))
                            if row_d > 0:
                                mv.edge_loads.setdefault((rid, s), []).append((t_act, row_d, row_d))

    for edge in edges:
        u_opt = edge.producer
        w = int(edge.consumer)
        n_u = 1 if u_opt is None else len(layouts[u_opt])
        n_w = len(layouts[edge.consumer])
        for (lu, lw), plans in edge.plans.items():
            u_lit = model.new_constant(1) if u_opt is None else mv.layout_lits.get((int(u_opt), lu))
            w_lit = mv.layout_lits.get((w, lw))
            if u_lit is None or w_lit is None:
                continue
            if n_u == 1 and n_w == 1:
                pair_act = model.new_constant(1)
            elif n_u == 1:
                pair_act = w_lit
            elif n_w == 1:
                pair_act = u_lit
            else:
                pair_act = bool_and(model, u_lit, w_lit, f"ea_{edge.id}_{lu}_{lw}")
            if not plans:
                model.add(pair_act == 0)
                continue
            if len(plans) == 1:
                mv.edge_plan_lits.setdefault(int(edge.id), []).append(((lu, lw), 0, pair_act))
                wire_plan(edge, (lu, lw), 0, pair_act, f"e{edge.id}_{lu}_{lw}_0")
            else:
                lits = [
                    model.new_bool_var(f"ep_{edge.id}_{lu}_{lw}_{k}") for k in range(len(plans))
                ]
                model.add(sum(lits) == pair_act)
                for k, lit in enumerate(lits):
                    mv.edge_plan_lits.setdefault(int(edge.id), []).append(((lu, lw), k, lit))
                    wire_plan(edge, (lu, lw), k, lit, f"e{edge.id}_{lu}_{lw}_{k}")
