"""Stage-1 sparse structural Benders master (ZERO clocks, ZERO `L^2 * A` optional intervals)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TypeVar

from ortools.sat.python import cp_model

from .modulo import bool_and, bool_conjunction, configure_solver, enforce_if
from .protocol import CapacityLike, EdgeDomainLike, GuardLike, PrecedenceLike, ProgramLike
from .schema import ModelInvalid, ProvenInfeasible

__all__ = [
    "MasterChoice",
    "MasterInfeasible",
    "MasterInvalid",
    "MasterModel",
    "MasterOutcome",
    "MasterSolved",
    "MasterUnknown",
    "build_master",
    "solve_master",
]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
SolT = TypeVar("SolT")


@dataclass(frozen=True, slots=True)
class MasterChoice:
    """Fixed discrete structural assignment selected by Stage-1 Master."""

    tiles: dict[int, int]
    layouts: dict[int, int]
    methods: dict[int, int]
    hoists: dict[int, bool]
    edges: dict[int, int]


@dataclass(frozen=True, slots=True)
class MasterSolved:
    choice: MasterChoice
    z_val: int
    dual_z: int
    optimal: bool


@dataclass(frozen=True, slots=True)
class MasterInfeasible:
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MasterUnknown:
    dual_z: int


@dataclass(frozen=True, slots=True)
class MasterInvalid:
    reason: str


MasterOutcome = MasterSolved | MasterInfeasible | MasterUnknown | MasterInvalid


@dataclass(slots=True)
class EdgeChoiceEntry:
    """One port-equivalence edge plan literal covering all `(lu, lw)` pairs in `pairs`."""

    pairs: frozenset[tuple[int, int]]
    plan_idx: int
    num_plans: int
    lit: cp_model.IntVar


@dataclass(slots=True)
class MasterModel:
    """Persistent Stage-1 CP-SAT Master supporting exact nogood and optimality cuts."""

    model: cp_model.CpModel
    z_master: cp_model.IntVar
    op_ids: tuple[int, ...]
    fold_of: dict[int, int | None]
    fold_domains: dict[int, tuple[int, ...]]
    tile_lits: dict[tuple[int, int], cp_model.IntVar]
    layout_lits: dict[tuple[int, int], cp_model.IntVar]
    method_lits: dict[tuple[int, int], cp_model.IntVar]
    hoist_vars: dict[int, cp_model.IntVar]
    op_row_lits: dict[int, list[tuple[tuple[int, int, int, bool], cp_model.IntVar]]]
    edge_entries: dict[int, list[EdgeChoiceEntry]]
    edge_endpoints: dict[int, tuple[int | None, int]]
    scale: int
    analytic_lb_z: int = 0
    tie_scale: int = 1
    nogood_cuts: int = 0
    opt_cuts: int = 0
    deferred_cuts: int = 0
    static_reasons: tuple[str, ...] = field(default=())

    def decision_lits(self, choice: MasterChoice) -> list[cp_model.IntVar]:
        """Returns exact non-constant boolean literals uniquely identifying `choice`."""
        lits: list[cp_model.IntVar] = []
        seen: set[int] = set()

        def add_lit(lit: cp_model.IntVar) -> None:
            if lit.index not in seen:
                seen.add(lit.index)
                lits.append(lit)

        for fid, dom in self.fold_domains.items():
            if len(dom) > 1:
                add_lit(self.tile_lits[(fid, choice.tiles[fid])])
        for oid in self.op_ids:
            rows = self.op_row_lits[oid]
            if len(rows) <= 1:
                continue
            fid = self.fold_of[oid]
            t_val = choice.tiles[fid] if fid is not None else 0
            want = (t_val, choice.layouts[oid], choice.methods[oid], choice.hoists[oid])
            for key, rlit in rows:
                if key == want:
                    add_lit(rlit)
                    break
        for eid, pidx in choice.edges.items():
            u, w = self.edge_endpoints[eid]
            lu = 0 if u is None else choice.layouts[u]
            lw = choice.layouts[w]
            for entry in self.edge_entries.get(eid, ()):
                if entry.plan_idx == pidx and (lu, lw) in entry.pairs and entry.num_plans > 1:
                    add_lit(entry.lit)
                    break
        return lits

    def add_nogood(self, choice: MasterChoice) -> bool:
        """Excludes `choice` via proved nogood `not choice`; returns `False` if domain exhausted."""
        lits = self.decision_lits(choice)
        if not lits:
            return False
        self.model.add_bool_or([lit.negated() for lit in lits])
        self.nogood_cuts += 1
        return True

    def defer_choice(self, choice: MasterChoice) -> bool:
        """Moves a timed-out `choice` into `open_heap` without counting a proved cut."""
        lits = self.decision_lits(choice)
        if not lits:
            return False
        self.model.add_bool_or([lit.negated() for lit in lits])
        self.deferred_cuts += 1
        return True

    def add_optimality_cut(self, choice: MasterChoice, lb_z: int) -> bool:
        """Adds exact optimality cut `choice => z_master >= lb_z`."""
        lits = self.decision_lits(choice)
        self.opt_cuts += 1
        if not lits:
            self.model.add(self.z_master >= lb_z)
            return False
        tag = f"bopt_{self.opt_cuts}"
        conj = lits[0] if len(lits) == 1 else bool_conjunction(self.model, lits, tag)
        enforce_if(self.model.add(self.z_master >= lb_z), conj)
        return True

    def extract_choice(self, solver: cp_model.CpSolver) -> MasterChoice:
        """Extracts exact structural assignment `MasterChoice` from a solved Master."""
        tiles: dict[int, int] = {}
        for fid, dom in self.fold_domains.items():
            if len(dom) == 1:
                tiles[fid] = dom[0]
            else:
                tiles[fid] = next(
                    t for t in dom if int(solver.value(self.tile_lits[(fid, t)])) == 1
                )
        layouts: dict[int, int] = {}
        methods: dict[int, int] = {}
        hoists: dict[int, bool] = {}
        for oid in self.op_ids:
            for (t_v, lu, mu, ho), rlit in self.op_row_lits[oid]:
                if int(solver.value(rlit)) == 1:
                    layouts[oid] = lu
                    methods[oid] = mu
                    hoists[oid] = ho
                    _ = t_v
                    break
        edges: dict[int, int] = {}
        for eid, entries in self.edge_entries.items():
            u, w = self.edge_endpoints[eid]
            lu = 0 if u is None else layouts[u]
            lw = layouts[w]
            for entry in entries:
                if (lu, lw) in entry.pairs and int(solver.value(entry.lit)) == 1:
                    edges[eid] = entry.plan_idx
                    break
        return MasterChoice(
            tiles=tiles, layouts=layouts, methods=methods, hoists=hoists, edges=edges
        )


def build_master(
    program: ProgramLike[OpT, EdgeT, SolT],
) -> MasterModel | ProvenInfeasible | ModelInvalid:
    """Builds Stage-1 sparse structural Master with port equivalence and sound LB relaxations."""
    vars_p, params, obj = program.variables, program.parameters, program.objective
    n_shapes = len(params.shapes)
    op_ids = tuple(int(oid) for oid in vars_p.op_ids)
    seq_v, ten_v, meth_v = vars_p.sequence, vars_p.tensor, vars_p.method
    raw_by_int = {int(oid): oid for oid in vars_p.op_ids}
    fold_of = {int(oid): seq_v.fold_of.get(oid) for oid in vars_p.op_ids}
    shift_max = {int(oid): max(0, seq_v.shift_max.get(oid, 0)) for oid in vars_p.op_ids}
    inner_shift = frozenset(int(oid) for oid in seq_v.inner_shift)
    hoistable = frozenset(int(oid) for oid in seq_v.hoistable)
    horizons = tuple(max(1, h) for h in params.horizons)

    model = cp_model.CpModel()
    fold_domains: dict[int, tuple[int, ...]] = {}
    tile_lits: dict[tuple[int, int], cp_model.IntVar] = {}
    for fid, dom in seq_v.folds.items():
        if not dom:
            return ModelInvalid(f"fold {fid} has empty tile domain")
        fold_domains[fid] = tuple(dom)
        if len(dom) == 1:
            tile_lits[(fid, dom[0])] = model.new_constant(1)
        else:
            lits = [model.new_bool_var(f"mt_{fid}_{t}") for t in dom]
            model.add_exactly_one(lits)
            for t, lit in zip(dom, lits, strict=True):
                tile_lits[(fid, t)] = lit

    layout_lits: dict[tuple[int, int], cp_model.IntVar] = {}
    method_lits: dict[tuple[int, int], cp_model.IntVar] = {}
    hoist_vars: dict[int, cp_model.IntVar] = {}
    op_row_lits: dict[int, list[tuple[tuple[int, int, int, bool], cp_model.IntVar]]] = {}

    for oid_raw in vars_p.op_ids:
        oid = int(oid_raw)
        n_l = len(ten_v.layouts.get(oid_raw, ()))
        n_m = len(meth_v.methods.get(oid_raw, ()))
        if n_l == 0 or n_m == 0:
            return ProvenInfeasible((f"empty_domain:op:{oid}",))
        if oid_raw not in params.op_costs:
            return ModelInvalid(f"op:{oid} missing op_costs")
        cost_tbl = params.op_costs[oid_raw]
        if not cost_tbl:
            return ProvenInfeasible((f"no_supported_rows:op:{oid}",))
        if n_l == 1:
            layout_lits[(oid, 0)] = model.new_constant(1)
        else:
            ll = [model.new_bool_var(f"ml_{oid}_{k}") for k in range(n_l)]
            model.add_exactly_one(ll)
            for k, lit in enumerate(ll):
                layout_lits[(oid, k)] = lit
        if n_m == 1:
            method_lits[(oid, 0)] = model.new_constant(1)
        else:
            ml = [model.new_bool_var(f"mm_{oid}_{k}") for k in range(n_m)]
            model.add_exactly_one(ml)
            for k, lit in enumerate(ml):
                method_lits[(oid, k)] = lit
        hoist_vars[oid] = (
            model.new_bool_var(f"mh_{oid}") if oid in hoistable else model.new_constant(0)
        )

        keys = tuple(cost_tbl)
        if len(keys) == 1:
            rows = [(keys[0], model.new_constant(1))]
        else:
            rl = [model.new_bool_var(f"mr_{oid}_{i}") for i in range(len(keys))]
            model.add_exactly_one(rl)
            rows = list(zip(keys, rl, strict=True))
        op_row_lits[oid] = rows

        # Linearly channel supported rows to tile, layout, method, and hoist literals.
        fid = fold_of[oid]
        if fid is not None and len(fold_domains[fid]) > 1:
            for t in fold_domains[fid]:
                matching = [rlit for (tv, _lu, _mu, _ho), rlit in rows if tv == t]
                model.add(sum(matching) == tile_lits[(fid, t)])
        if n_l > 1:
            for lu in range(n_l):
                matching = [rlit for (_tv, rlu, _mu, _ho), rlit in rows if rlu == lu]
                model.add(sum(matching) == layout_lits[(oid, lu)])
        if n_m > 1:
            for mu in range(n_m):
                matching = [rlit for (_tv, _lu, rmu, _ho), rlit in rows if rmu == mu]
                model.add(sum(matching) == method_lits[(oid, mu)])
        if oid in hoistable:
            matching_h = [rlit for (_tv, _lu, _mu, ho), rlit in rows if ho]
            model.add(sum(matching_h) == hoist_vars[oid])

    # Couplings applicable in Stage 1 (`hoist_eq`).
    precs: list[PrecedenceLike] = []
    caps: list[CapacityLike] = []
    for c in program.constraints:
        if c.constraint_kind == "precedence":
            precs.append(c)
        elif c.constraint_kind == "capacity":
            caps.append(c)
        elif c.constraint_kind == "coupling" and c.kind == "hoist_eq":
            model.add(hoist_vars[c.left] == hoist_vars[c.right])

    # Sparse port-equivalence edge plans (joins layouts with identical edge cost profiles).
    edge_entries: dict[int, list[EdgeChoiceEntry]] = {}
    edge_endpoints: dict[int, tuple[int | None, int]] = {}
    edge_work_terms: dict[tuple[int, int], list[tuple[cp_model.IntVar, int]]] = {}
    edge_min_durs: list[tuple[EdgeDomainLike[OpT, EdgeT], cp_model.IntVar, tuple[int, ...]]] = []

    def wire_edge_ports(ed: EdgeDomainLike[OpT, EdgeT]) -> None:
        eid = int(ed.id)
        u_opt = ed.producer
        u_int = int(u_opt) if u_opt is not None else None
        w_int = int(ed.consumer)
        edge_endpoints[eid] = (u_int, w_int)
        n_u = 1 if u_opt is None else len(ten_v.layouts[u_opt])
        n_w = len(ten_v.layouts[ed.consumer])
        fid = None if u_int is None else fold_of.get(u_int)
        if fid is None and u_int is not None:
            fid = fold_of.get(w_int)
        t_dom = fold_domains.get(fid, (0,)) if fid is not None else (0,)
        e_map = params.edge_costs.get(ed.id, {})

        def pair_sig(lu: int, lw: int) -> object:
            if (lu, lw) not in ed.plans:
                return None
            plans = ed.plans[(lu, lw)]
            if not plans:
                return ()
            return tuple(
                tuple(
                    None
                    if (t, lu, lw, k) not in e_map
                    else tuple(
                        (sc_item.duration_ticks, sc_item.resource_demands)
                        for sc_item in e_map[(t, lu, lw, k)]
                    )
                    for t in t_dom
                )
                for k in range(len(plans))
            )

        u_groups: dict[object, list[int]] = {}
        for lu in range(n_u):
            sig = tuple(pair_sig(lu, lw) for lw in range(n_w))
            u_groups.setdefault(sig, []).append(lu)
        u_ports = list(u_groups.values())

        w_groups: dict[object, list[int]] = {}
        for lw in range(n_w):
            sig = tuple(pair_sig(up[0], lw) for up in u_ports)
            w_groups.setdefault(sig, []).append(lw)
        w_ports = list(w_groups.values())

        u_port_lits: list[cp_model.IntVar] = []
        for ui, up in enumerate(u_ports):
            if u_int is None:
                u_port_lits.append(model.new_constant(1))
            elif len(up) == 1:
                u_port_lits.append(layout_lits[(u_int, up[0])])
            elif len(up) == n_u:
                u_port_lits.append(model.new_constant(1))
            else:
                pl = model.new_bool_var(f"mup_{eid}_{ui}")
                model.add(pl == sum(layout_lits[(u_int, lu)] for lu in up))
                u_port_lits.append(pl)

        w_port_lits: list[cp_model.IntVar] = []
        for wi, wp in enumerate(w_ports):
            if len(wp) == 1:
                w_port_lits.append(layout_lits[(w_int, wp[0])])
            elif len(wp) == n_w:
                w_port_lits.append(model.new_constant(1))
            else:
                pl = model.new_bool_var(f"mwp_{eid}_{wi}")
                model.add(pl == sum(layout_lits[(w_int, lw)] for lw in wp))
                w_port_lits.append(pl)

        entries: list[EdgeChoiceEntry] = []
        for ui, up in enumerate(u_ports):
            for wi, wp in enumerate(w_ports):
                rep_lu, rep_lw = up[0], wp[0]
                if (rep_lu, rep_lw) not in ed.plans:
                    continue
                plans = ed.plans[(rep_lu, rep_lw)]
                u_l, w_l = u_port_lits[ui], w_port_lits[wi]
                if not plans:
                    model.add(u_l + w_l <= 1)
                    continue
                if len(up) == n_u and len(wp) == n_w:
                    pair_act = model.new_constant(1)
                elif len(up) == n_u:
                    pair_act = w_l
                elif len(wp) == n_w:
                    pair_act = u_l
                else:
                    pair_act = bool_and(model, u_l, w_l, f"mea_{eid}_{ui}_{wi}")
                pairs_fs = frozenset((lu, lw) for lu in up for lw in wp)
                if len(plans) == 1:
                    plits = [pair_act]
                else:
                    plits = [
                        model.new_bool_var(f"mep_{eid}_{ui}_{wi}_{k}") for k in range(len(plans))
                    ]
                    model.add(sum(plits) == pair_act)
                for k, plit in enumerate(plits):
                    avail_t = [t for t in t_dom if (t, rep_lu, rep_lw, k) in e_map]
                    if not avail_t:
                        model.add(plit == 0)
                        continue
                    for t in t_dom:
                        if (t, rep_lu, rep_lw, k) not in e_map:
                            if fid is not None and (fid, t) in tile_lits:
                                model.add(plit + tile_lits[(fid, t)] <= 1)
                            else:
                                model.add(plit == 0)
                    entries.append(EdgeChoiceEntry(pairs_fs, k, len(plans), plit))
                    # Record conservative per-shape min duration & resource work for LB.
                    min_d_s: list[int] = []
                    for s in range(n_shapes):
                        d_s = min(e_map[(t, rep_lu, rep_lw, k)][s].duration_ticks for t in avail_t)
                        min_d_s.append(d_s)
                        rids_all = {
                            rid
                            for t in avail_t
                            for rid, amt in e_map[(t, rep_lu, rep_lw, k)][s].resource_demands
                            if amt > 0
                        }
                        for rid in rids_all:
                            lim = params.resource_limits.get(rid)
                            for t in avail_t:
                                sc_row = e_map[(t, rep_lu, rep_lw, k)][s]
                                amt_t = next(
                                    (a for r, a in sc_row.resource_demands if r == rid), 0
                                )
                                if lim is not None and amt_t > lim:
                                    if fid is not None and (fid, t) in tile_lits:
                                        model.add(plit + tile_lits[(fid, t)] <= 1)
                                    else:
                                        model.add(plit == 0)
                            min_w = min(
                                next(
                                    (
                                        a
                                        for r, a in e_map[(t, rep_lu, rep_lw, k)][
                                            s
                                        ].resource_demands
                                        if r == rid
                                    ),
                                    0,
                                )
                                * e_map[(t, rep_lu, rep_lw, k)][s].duration_ticks
                                for t in avail_t
                            )
                            if min_w > 0:
                                edge_work_terms.setdefault((rid, s), []).append((plit, min_w))
                    edge_min_durs.append((ed, plit, tuple(min_d_s)))
        if entries:
            edge_entries[eid] = entries

    for ed in ten_v.edges:
        wire_edge_ports(ed)

    # Exact local static/memory fit & resource-work lower-bound inequalities.
    def guard_matches(guard: GuardLike, key: tuple[int, int, int, bool]) -> bool:
        t_v, lu, mu, ho = key
        return (
            (guard.tile is None or guard.tile == t_v)
            and (guard.layout is None or guard.layout == lu)
            and (guard.method is None or guard.method == mu)
            and (guard.hoist is None or guard.hoist == ho)
        )

    p_lb: list[cp_model.IntVar] = [
        model.new_int_var(0, horizons[s], f"mplb_{s}") for s in range(n_shapes)
    ]
    p_min_s: list[int] = [0] * n_shapes
    op_dur: dict[tuple[int, int], cp_model.IntVar] = {}
    for oid in op_ids:
        tbl = params.op_costs[raw_by_int[oid]]
        rows = op_row_lits[oid]
        for s in range(n_shapes):
            vals = [tbl[k][s].duration_ticks for k, _ in rows]
            lo_d, hi_d = min(vals), max(vals)
            if lo_d == hi_d:
                dv = model.new_constant(lo_d)
                op_dur[(oid, s)] = dv
                if lo_d > 0:
                    model.add(p_lb[s] >= lo_d)
            else:
                dv = model.new_int_var(lo_d, hi_d, f"mod_{oid}_{s}")
                model.add(
                    dv == sum(v * rlit for (_, rlit), v in zip(rows, vals, strict=True) if v)
                )
                op_dur[(oid, s)] = dv
                model.add(p_lb[s] >= dv)

    edge_dur_by_eid: dict[tuple[int, int], list[tuple[cp_model.IntVar, int]]] = {}
    edge_obj_by_eid: dict[int, EdgeDomainLike[OpT, EdgeT]] = {}
    for ed, plit, min_d_s in edge_min_durs:
        eid = int(ed.id)
        edge_obj_by_eid[eid] = ed
        for s, md in enumerate(min_d_s):
            if md > 0:
                model.add(p_lb[s] >= md * plit)
                edge_dur_by_eid.setdefault((eid, s), []).append((plit, md))

    reach_adj: dict[int, list[int]] = {}
    for pr in precs:
        if (
            not pr.barrier
            and not pr.shift_barrier
            and pr.distance == 0
            and pr.consumer_layouts is None
            and pr.producer != pr.consumer
        ):
            reach_adj.setdefault(pr.producer, []).append(pr.consumer)
    reach_map: dict[int, frozenset[int]] = {}
    for o in op_ids:
        vis, stk = {o}, [o]
        while stk:
            cur = stk.pop()
            for nxt in reach_adj.get(cur, ()):
                if nxt not in vis:
                    vis.add(nxt)
                    stk.append(nxt)
        reach_map[o] = frozenset(vis)

    for cap in caps:
        rid, s, lim, ez = cap.resource, cap.shape, cap.limit, cap.enforce_zero_duration
        uncond_static = 0
        static_terms: list[tuple[int, cp_model.IntVar]] = []
        non_static_by_op: dict[int, list[tuple[int, GuardLike, bool]]] = {}
        is_exec_pool = (not ez) and lim >= 1
        for d in cap.demands:
            if d.amount <= 0:
                continue
            if d.span.is_static:
                is_exec_pool = False
                if d.owner is None or d.guard.unconditional:
                    uncond_static += d.amount
                else:
                    for key, rlit in op_row_lits[d.owner]:
                        if guard_matches(d.guard, key):
                            static_terms.append((d.amount, rlit))
                continue
            if (
                d.span.wrap
                or d.owner is None
                or d.span.begin != d.owner
                or d.span.ends != (d.owner,)
            ):
                is_exec_pool = False
            if d.owner is not None:
                starts_at = d.span.begin == d.owner
                non_static_by_op.setdefault(d.owner, []).append((d.amount, d.guard, starts_at))
        if uncond_static > lim:
            return ProvenInfeasible((f"static_cap_r{rid}_s{s}",))
        if static_terms:
            model.add(sum(a * v for a, v in static_terms) <= lim - uncond_static)
        for oid, d_list in non_static_by_op.items():
            tbl = params.op_costs[raw_by_int[oid]]
            for key, rlit in op_row_lits[oid]:
                dur_k = tbl[key][s].duration_ticks
                if ez and any(amt > lim and guard_matches(g, key) for amt, g, _ in d_list):
                    model.add(rlit == 0)
                    continue
                if dur_k > 0:
                    if lim == 1 and not ez:
                        own_amt = (
                            1
                            if any(st_o and guard_matches(g, key) for _, g, st_o in d_list)
                            else 0
                        )
                    else:
                        own_amt = sum(
                            amt for amt, g, st_o in d_list if st_o and guard_matches(g, key)
                        )
                    if uncond_static + own_amt > lim:
                        model.add(rlit == 0)
                    elif static_terms and own_amt > 0:
                        terms_own = [*(a * v for a, v in static_terms), own_amt * rlit]
                        model.add(sum(terms_own) <= lim - uncond_static)

        if ez:
            max_static = sum(a for a, _ in static_terms)
            for oid in op_ids:
                tbl_o = params.op_costs[raw_by_int[oid]]
                if not all(tbl_o[k][s].duration_ticks > 0 for k, _ in op_row_lits[oid]):
                    continue
                const_live = 0
                by_ow: dict[int, list[tuple[int, GuardLike]]] = {}
                for d in cap.demands:
                    if (
                        d.amount <= 0
                        or d.span.is_static
                        or d.span.distance != 0
                        or d.span.begin is None
                    ):
                        continue
                    if d.span.begin == oid or (
                        oid in d.span.ends and oid in reach_map.get(d.span.begin, ())
                    ):
                        if d.owner is None or d.guard.unconditional:
                            const_live += d.amount
                        else:
                            by_ow.setdefault(d.owner, []).append((d.amount, d.guard))
                if not by_ow and const_live <= 0:
                    continue
                live_terms: list[cp_model.LinearExprT] = []
                max_live = 0
                for ow, ow_ds in by_ow.items():
                    ow_max = 0
                    for key, rlit in op_row_lits[ow]:
                        amt_k = sum(amt for amt, g in ow_ds if guard_matches(g, key))
                        if amt_k > 0:
                            live_terms.append(amt_k * rlit)
                            if amt_k > ow_max:
                                ow_max = amt_k
                    max_live += ow_max
                if uncond_static + const_live > lim:
                    return ProvenInfeasible((f"live_cap_r{rid}_s{s}_op{oid}",))
                if uncond_static + max_static + const_live + max_live > lim:
                    rhs = lim - uncond_static - const_live
                    all_terms: list[cp_model.LinearExprT] = [
                        *(a * v for a, v in static_terms),
                        *live_terms,
                    ]
                    if all_terms:
                        model.add(sum(all_terms) <= rhs)

        # Valid resource-work bound `C_r * P_s >= sum(demand * duration)` for execution pools.
        if is_exec_pool:
            work_terms: list[cp_model.LinearExprT] = []
            pool_min_work = 0
            for oid, d_list in non_static_by_op.items():
                tbl = params.op_costs[raw_by_int[oid]]
                op_min_w: int | None = None
                for key, rlit in op_row_lits[oid]:
                    dur_k = tbl[key][s].duration_ticks
                    if lim == 1:
                        amt_k = 1 if any(guard_matches(g, key) for _, g, _ in d_list) else 0
                    else:
                        amt_k = sum(amt for amt, g, _ in d_list if guard_matches(g, key))
                    w_k = amt_k * dur_k
                    op_min_w = w_k if op_min_w is None else min(op_min_w, w_k)
                    if w_k > 0:
                        work_terms.append(w_k * rlit)
                if op_min_w is not None and op_min_w > 0:
                    pool_min_work += op_min_w
            for plit, ew in edge_work_terms.get((rid, s), ()):
                work_terms.append(ew * plit)
            if work_terms:
                model.add(lim * p_lb[s] >= sum(work_terms))
            if pool_min_work > 0:
                p_min_s[s] = max(p_min_s[s], (pool_min_work + lim - 1) // lim)

    # Mandatory within-period dependency path lengths (proved zero-shift-diff arcs, including
    # per-tile single-trip folds where `fold_min_trips < 2` proves `shift == 0`).
    no_shift_lits: dict[int, list[cp_model.IntVar]] = {}
    for oid in op_ids:
        if shift_max[oid] <= 0:
            continue
        fid = fold_of[oid]
        if fid is None:
            continue
        sh_fid = fid if oid in inner_shift else seq_v.fold_enclosing.get(fid, (fid,))[0]
        bad_ts = [
            tile_lits[(sh_fid, t)]
            for t in fold_domains.get(sh_fid, ())
            if (sh_fid, t) in seq_v.fold_min_trips and seq_v.fold_min_trips[(sh_fid, t)] < 2
        ]
        if bad_ts:
            no_shift_lits[oid] = bad_ts

    def zero_shift_gate(oid: int) -> tuple[bool, list[cp_model.IntVar]]:
        if shift_max[oid] == 0:
            return (True, [])
        if oid in no_shift_lits:
            return (False, no_shift_lits[oid])
        return (False, [])

    # Exact per-fold sequential engine-work lower bounds across proved ShiftScope.NONE fold chains.
    rf_cons_by_p: dict[int, list[int]] = {}
    for pr in precs:
        if (
            pr.rf_war
            and not pr.barrier
            and not pr.shift_barrier
            and pr.distance == 0
            and pr.scope == "both"
            and pr.consumer_layouts is None
            and pr.producer != pr.consumer
            and fold_of[pr.producer] == fold_of[pr.consumer]
        ):
            rf_cons_by_p.setdefault(pr.producer, []).append(pr.consumer)

    def rf_serial_terms(p_rf: int, c_list: list[int], s_idx: int) -> list[cp_model.LinearExprT]:
        terms: list[cp_model.LinearExprT] = []
        tbl_p = params.op_costs[raw_by_int[p_rf]]
        for key, rlit in op_row_lits[p_rf]:
            if not key[3] and (dp := tbl_p[key][s_idx].duration_ticks) > 0:
                terms.append(dp * rlit)
        for c_rf in dict.fromkeys(c_list):
            tbl_c = params.op_costs[raw_by_int[c_rf]]
            for key, rlit in op_row_lits[c_rf]:
                if key[3]:
                    continue
                sc_c = tbl_c[key][s_idx]
                if sc_c.duration_ticks > 0 and any(
                    r == 0 and amt == 1 for r, amt in sc_c.resource_demands
                ):
                    terms.append(sc_c.duration_ticks * rlit)
        return terms

    inner_fids = sorted(
        {fid for fid in fold_of.values() if fid is not None and fid in fold_domains}
    )
    used_fold_seq = False
    if len(inner_fids) >= 2:
        f_ops_map: dict[int, list[int]] = {fid: [] for fid in inner_fids}
        for oid in op_ids:
            if (fid := fold_of[oid]) is not None and fid in f_ops_map:
                f_ops_map[fid].append(oid)
        none_adj: dict[int, set[int]] = {}
        for pr in precs:
            if (
                not pr.barrier
                and not pr.shift_barrier
                and pr.distance == 0
                and pr.consumer_layouts is None
                and pr.producer != pr.consumer
                and (
                    pr.scope == "none"
                    or (pr.scope == "producer" and zero_shift_gate(pr.producer)[0])
                    or (pr.scope == "consumer" and zero_shift_gate(pr.consumer)[0])
                    or (zero_shift_gate(pr.producer)[0] and zero_shift_gate(pr.consumer)[0])
                )
            ):
                none_adj.setdefault(pr.producer, set()).add(pr.consumer)
        fold_seq_ops: dict[tuple[int, int], tuple[int, ...]] = {}
        for f1 in inner_fids:
            m1 = set(f_ops_map[f1])
            if not m1:
                continue
            vis_n: set[int] = set()
            stk_n: list[int] = []
            first_m = next(iter(m1))
            for nxt in none_adj.get(first_m, ()):
                if (
                    nxt not in m1
                    and nxt not in vis_n
                    and all(nxt in none_adj.get(m, ()) for m in m1)
                ):
                    vis_n.add(nxt)
                    stk_n.append(nxt)
            while stk_n:
                cur_n = stk_n.pop()
                for nxt in none_adj.get(cur_n, ()):
                    if nxt not in vis_n:
                        vis_n.add(nxt)
                        stk_n.append(nxt)
            for f2 in inner_fids:
                if f2 == f1 or not f_ops_map[f2]:
                    continue
                after_ops = tuple(m2 for m2 in f_ops_map[f2] if m2 in vis_n)
                if after_ops:
                    fold_seq_ops[(f1, f2)] = after_ops
        fold_seq_edges = [
            (f1, f2)
            for (f1, f2) in fold_seq_ops
            if (f2, f1) not in fold_seq_ops
        ]
        # Every op in `seq_core[f]` starts after every op of every predecessor fold finishes.
        seq_core: dict[int, tuple[int, ...]] = {}
        for fid in inner_fids:
            preds_f = [f1 for (f1, f2) in fold_seq_edges if f2 == fid]
            if not preds_f:
                seq_core[fid] = tuple(f_ops_map[fid])
            else:
                common = set(f_ops_map[fid])
                for f1 in preds_f:
                    common &= set(fold_seq_ops[(f1, fid)])
                seq_core[fid] = tuple(o for o in f_ops_map[fid] if o in common)
        fold_seq_edges = [(f1, f2) for (f1, f2) in fold_seq_edges if seq_core[f2]]
        if fold_seq_edges:
            used_fold_seq = True
            for s in range(n_shapes):
                hor = horizons[s]
                f_lb: dict[int, cp_model.IntVar] = {}
                f_end: dict[int, cp_model.IntVar] = {}
                for fid in inner_fids:
                    fl = model.new_int_var(0, hor, f"mflb_{fid}_{s}")
                    fe = model.new_int_var(0, hor, f"mfend_{fid}_{s}")
                    model.add(fe >= fl)
                    model.add(p_lb[s] >= fe)
                    f_lb[fid], f_end[fid] = fl, fe
                    core_ops = seq_core[fid]
                    core_set = set(core_ops)
                    for rid in (0, 1, 2):
                        if params.resource_limits.get(rid) != 1:
                            continue
                        f_terms: list[cp_model.LinearExprT] = []
                        for oid in core_ops:
                            tbl = params.op_costs[raw_by_int[oid]]
                            for key, rlit in op_row_lits[oid]:
                                if key[3]:
                                    continue
                                sc_c = tbl[key][s]
                                if sc_c.duration_ticks > 0 and any(
                                    r == rid and amt == 1 for r, amt in sc_c.resource_demands
                                ):
                                    f_terms.append(sc_c.duration_ticks * rlit)
                        if f_terms:
                            model.add(fl >= sum(f_terms))
                    if params.resource_limits.get(0) == 1:
                        for p_rf in core_ops:
                            c_raw = rf_cons_by_p.get(p_rf)
                            if not c_raw:
                                continue
                            c_core = [c for c in c_raw if c in core_set]
                            if c_core and (rf_t := rf_serial_terms(p_rf, c_core, s)):
                                model.add(fl >= sum(rf_t))
                for f1, f2 in fold_seq_edges:
                    model.add(f_end[f2] >= f_end[f1] + f_lb[f2])
    if not used_fold_seq and rf_cons_by_p and params.resource_limits.get(0) == 1:
        for s in range(n_shapes):
            for p_rf, c_list in rf_cons_by_p.items():
                if rf_t := rf_serial_terms(p_rf, c_list, s):
                    model.add(p_lb[s] >= sum(rf_t))

    path_precs: list[tuple[PrecedenceLike, list[cp_model.IntVar]]] = []
    for pr in precs:
        if pr.distance != 0 or pr.shift_barrier:
            continue
        if pr.scope == "none":
            path_precs.append((pr, []))
            continue
        p_alw, p_g = (True, []) if pr.scope == "consumer" else zero_shift_gate(pr.producer)
        c_alw, c_g = (True, []) if pr.scope == "producer" else zero_shift_gate(pr.consumer)
        if p_alw and c_alw:
            path_precs.append((pr, []))
        elif (p_alw or p_g) and (c_alw or c_g):
            # Shared fold tile gate when both share the same single-trip tile literal.
            if p_alw:
                path_precs.append((pr, c_g))
            elif c_alw or [v.index for v in p_g] == [v.index for v in c_g]:
                path_precs.append((pr, p_g))

    if path_precs:
        for s in range(n_shapes):
            hor = horizons[s]
            lb_end: dict[int, cp_model.IntVar] = {}
            for oid in op_ids:
                ev = model.new_int_var(0, hor, f"mlbe_{oid}_{s}")
                model.add(ev >= op_dur[(oid, s)])
                model.add(p_lb[s] >= ev)
                lb_end[oid] = ev
            for p_idx, (pr, t_gates) in enumerate(path_precs):
                c_lits: list[cp_model.IntVar] = []
                if pr.consumer_layouts is not None:
                    c_lits = [
                        layout_lits[(pr.consumer, lu)]
                        for lu in sorted(pr.consumer_layouts)
                        if (pr.consumer, lu) in layout_lits
                    ]
                    if not c_lits:
                        continue
                if not t_gates and not c_lits:
                    model.add(lb_end[pr.consumer] >= lb_end[pr.producer] + op_dur[(pr.consumer, s)])
                else:
                    gate_parts: list[cp_model.IntVar] = []
                    if t_gates:
                        tg = (
                            t_gates[0]
                            if len(t_gates) == 1
                            else model.new_bool_var(f"mtg_{p_idx}_{s}")
                        )
                        if len(t_gates) > 1:
                            model.add_max_equality(tg, t_gates)
                        gate_parts.append(tg)
                    if c_lits:
                        cl = (
                            c_lits[0]
                            if len(c_lits) == 1
                            else model.new_bool_var(f"mpa_{p_idx}_{s}")
                        )
                        if len(c_lits) > 1:
                            model.add_max_equality(cl, c_lits)
                        gate_parts.append(cl)
                    act = (
                        gate_parts[0]
                        if len(gate_parts) == 1
                        else bool_and(model, gate_parts[0], gate_parts[1], f"mpb_{p_idx}_{s}")
                    )
                    enforce_if(
                        model.add(
                            lb_end[pr.consumer] >= lb_end[pr.producer] + op_dur[(pr.consumer, s)]
                        ),
                        act,
                    )
            for eid, ed in edge_obj_by_eid.items():
                if ed.producer is None or ed.distance != 0:
                    continue
                terms_e = edge_dur_by_eid.get((eid, s))
                if not terms_e:
                    continue
                u_i = int(ed.producer)
                u_alw, u_g = (
                    (True, []) if ed.scope in ("none", "consumer") else zero_shift_gate(u_i)
                )
                if not (u_alw or u_g):
                    continue
                act_lits = [plit for plit, _ in terms_e]
                if len(act_lits) == 1:
                    e_act = act_lits[0]
                else:
                    e_act = model.new_bool_var(f"meact_{eid}_{s}")
                    model.add_max_equality(e_act, act_lits)
                hi_e = max(md for _, md in terms_e)
                edv = model.new_int_var(0, hi_e, f"med_{eid}_{s}")
                model.add(edv == sum(md * plit for plit, md in terms_e))
                all_cons = tuple(int(c) for c in (ed.consumers or (ed.consumer,)))
                for w_i in all_cons:
                    w_alw, w_g = (
                        (True, []) if ed.scope in ("none", "producer") else zero_shift_gate(w_i)
                    )
                    if not (w_alw or w_g):
                        continue
                    if u_alw and w_alw:
                        enforce_if(
                            model.add(lb_end[w_i] >= lb_end[u_i] + edv + op_dur[(w_i, s)]),
                            e_act,
                        )
                    else:
                        same_g = [v.index for v in u_g] == [v.index for v in w_g]
                        eg = w_g if u_alw else (u_g if w_alw or same_g else [])
                        if eg:
                            gl = (
                                eg[0]
                                if len(eg) == 1
                                else model.new_bool_var(f"meg_{eid}_{w_i}_{s}")
                            )
                            if len(eg) > 1:
                                model.add_max_equality(gl, eg)
                            gate = bool_and(model, e_act, gl, f"meag_{eid}_{w_i}_{s}")
                            enforce_if(
                                model.add(lb_end[w_i] >= lb_end[u_i] + edv + op_dur[(w_i, s)]),
                                gate,
                            )

    # Seed Master with base layout/method/non-hoist hint (zero extra solve, zero authority).
    seen_mh: set[int] = set()
    for fid, dom in fold_domains.items():
        if len(dom) > 1:
            t_hi = max(dom)
            for t in dom:
                lit = tile_lits[(fid, t)]
                if lit.index not in seen_mh:
                    seen_mh.add(lit.index)
                    model.add_hint(lit, int(t == t_hi))
    for oid in op_ids:
        if (oid, 0) in layout_lits and layout_lits[(oid, 0)].index not in seen_mh:
            seen_mh.add(layout_lits[(oid, 0)].index)
            model.add_hint(layout_lits[(oid, 0)], 1)
        if (oid, 0) in method_lits and method_lits[(oid, 0)].index not in seen_mh:
            seen_mh.add(method_lits[(oid, 0)].index)
            model.add_hint(method_lits[(oid, 0)], 1)
        if oid in hoistable and hoist_vars[oid].index not in seen_mh:
            seen_mh.add(hoist_vars[oid].index)
            model.add_hint(hoist_vars[oid], 0)

    # Objective `z_master` (exact valid relaxation for steady_state_period and finite latency).
    targets, scale, layers = obj.target_ticks, max(1, obj.scale), max(1, obj.layers)
    outer_smax = max((cap for op, cap in shift_max.items() if op not in inner_shift), default=0)
    if obj.metric == "steady_state_period" or outer_smax == 0 or layers <= 1:
        z_max = max(scale, *(horizons[s] * scale // targets[s] + 1 for s in range(n_shapes)))
        z_master = model.new_int_var(0, z_max, "ZM")
        analytic_lb_z = max(
            ((p_min_s[s] * scale + targets[s] - 1) // targets[s] for s in range(n_shapes)),
            default=0,
        )
        for s in range(n_shapes):
            model.add(p_lb[s] * scale <= z_master * targets[s])
    else:
        z_max = max(
            scale,
            *(
                (outer_smax + layers) * horizons[s] * scale // (layers * targets[s]) + 1
                for s in range(n_shapes)
            ),
        )
        z_master = model.new_int_var(0, z_max, "ZM")
        analytic_lb_z = max(
            (
                (((layers - 1) * p_min_s[s]) * scale + layers * targets[s] - 1)
                // (layers * targets[s])
                for s in range(n_shapes)
            ),
            default=0,
        )
        for s in range(n_shapes):
            max_dur_s = model.new_int_var(0, horizons[s], f"mmd_{s}")
            for oid in op_ids:
                model.add(max_dur_s >= op_dur[(oid, s)])
            model.add(
                ((layers - 1) * p_lb[s] + max_dur_s) * scale <= z_master * (layers * targets[s])
            )
    if analytic_lb_z > 0:
        model.add(z_master >= analytic_lb_z)
    raw_max_work = sum(
        max(
            (params.op_costs[raw_by_int[oid]][k][s].duration_ticks for k, _ in op_row_lits[oid]),
            default=0,
        )
        for oid in op_ids
        for s in range(n_shapes)
    ) + sum(
        max((md for _, md in terms_e), default=0) for terms_e in edge_dur_by_eid.values()
    )
    tick_unit = max(1, raw_max_work // 100_000)
    tie_terms: list[cp_model.LinearExpr] = []
    max_tie = 0
    for oid in op_ids:
        tbl = params.op_costs[raw_by_int[oid]]
        rows = op_row_lits[oid]
        for s in range(n_shapes):
            scaled_vals = [
                tbl[k][s].duration_ticks // tick_unit
                + int(any(rid == 1 and amt > 0 for rid, amt in tbl[k][s].resource_demands))
                for k, _ in rows
            ]
            hi_v = max(scaled_vals, default=0)
            if hi_v > 0 and min(scaled_vals) < hi_v:
                max_tie += hi_v
                for (_, rlit), sv in zip(rows, scaled_vals, strict=True):
                    if sv > 0:
                        tie_terms.append(sv * rlit)
    for (_eid, s), terms_e in edge_dur_by_eid.items():
        hi_e = max((md // tick_unit + 1 for _, md in terms_e), default=0)
        if hi_e > 0:
            max_tie += hi_e
            sub_e_lits = edge_work_terms.get((1, s), ())
            for plit, md in terms_e:
                sub_pen = int(any(pl is plit for pl, _ in sub_e_lits))
                if (sv := md // tick_unit + sub_pen) > 0:
                    tie_terms.append(sv * plit)
    tie_scale = max_tie + 1 if (tie_terms and (z_max + 1) * (max_tie + 1) < 10**15) else 1
    if tie_scale > 1:
        tie_var = model.new_int_var(0, max_tie, "MTIE")
        model.add(tie_var == sum(tie_terms))
        model.minimize(z_master * tie_scale + tie_var)
    else:
        model.minimize(z_master)

    return MasterModel(
        model=model,
        z_master=z_master,
        op_ids=op_ids,
        fold_of=fold_of,
        fold_domains=fold_domains,
        tile_lits=tile_lits,
        layout_lits=layout_lits,
        method_lits=method_lits,
        hoist_vars=hoist_vars,
        op_row_lits=op_row_lits,
        edge_entries=edge_entries,
        edge_endpoints=edge_endpoints,
        scale=scale,
        analytic_lb_z=analytic_lb_z,
        tie_scale=tie_scale,
        static_reasons=tuple(f"cap_r{c.resource}_s{c.shape}" for c in caps),
    )


def solve_master(master: MasterModel, budget: float) -> MasterOutcome:
    """Solves Stage-1 Master CP-SAT model within `budget` seconds."""
    solver = configure_solver(len(master.op_ids), budget)
    status = solver.solve(master.model)
    if status == cp_model.MODEL_INVALID:
        return MasterInvalid(master.model.validate())
    if status == cp_model.INFEASIBLE:
        return MasterInfeasible(master.static_reasons or ("master_infeasible",))
    raw_lb = solver.best_objective_bound
    if math.isfinite(raw_lb):
        lb_proj = (
            math.floor((raw_lb + 1e-9) / master.tie_scale)
            if master.tie_scale > 1
            else math.ceil(raw_lb - 1e-9)
        )
        dual_z = max(master.analytic_lb_z, lb_proj)
    else:
        dual_z = master.analytic_lb_z
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return MasterUnknown(dual_z)
    z_val = int(solver.value(master.z_master))
    if status == cp_model.OPTIMAL or dual_z > z_val:
        dual_z = z_val
    choice = master.extract_choice(solver)
    return MasterSolved(
        choice=choice, z_val=z_val, dual_z=dual_z, optimal=status == cp_model.OPTIMAL
    )
