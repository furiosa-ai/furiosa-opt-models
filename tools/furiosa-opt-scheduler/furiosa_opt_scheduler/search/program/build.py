"""Canonical 4-part `Program` builder over native `ScheduleIr`, `VisaIr`, and 3-axis `Space`."""

from __future__ import annotations

from ...cost.events import Shape
from ...ir.schedule.ir import OpId, ScheduleIr, Val, ValId
from ...ir.schedule.method import ExecMethod
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ..space.method import legal_methods
from ..space.proof import Envelope
from ..space.sequence import collect_folds, fold_tiles, hoistable_ops, shift_caps
from ..space.tensor import LayoutChoice, TransferPlan, tensor_choices, transfer_alternatives
from .constraints import CapContext, build_capacities
from .law import ShiftScope, resource_limits
from .model import (
    BuildConfig,
    EdgeDomain,
    EdgeId,
    EdgeKey,
    MethodVars,
    Objective,
    OpKey,
    Parameters,
    Program,
    SequenceVars,
    ShapeCost,
    TensorVars,
    Variables,
)
from .precedence import build_couplings, build_precedences
from .price import TilePriceCtx, physical_floor, price_edge, price_op

__all__ = ["build_program"]


def build_program(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    machine: Machine,
    config: BuildConfig | None = None,
) -> Program:
    """Assembles clean 4-part `Program(variables, parameters, constraints, objective)`."""
    cfg = config or BuildConfig()
    shapes = envelope.corners()
    shape0 = shapes[0]
    ops = collect_ops(schedule.body)
    op_ids = tuple(op.id for op in ops)
    folds = collect_folds(schedule)
    fold_by_id = {f.fold_id: f for f in folds}

    fold_domains: dict[int, tuple[int, ...]] = {}
    for f in folds:
        dom = fold_tiles(schedule, f.fold_id, envelope, machine, visa).items
        fold_domains[f.fold_id] = dom if dom else (f.tile or 1,)

    fold_of: dict[OpId, int | None] = {op.id: None for op in ops}
    for f in folds:
        for oid in f.direct_op_ids:
            fold_of[oid] = f.fold_id

    hoistable = hoistable_ops(schedule)
    sh_caps = shift_caps(schedule, visa, envelope)
    inner_shift = frozenset(
        oid
        for oid, cap in sh_caps.items()
        if cap > 0 and (fid := fold_of[oid]) is not None and fold_by_id[fid].tile is not None
    )
    deferred = frozenset(
        op.id
        for op in ops
        if op.args and all(not isinstance(a, Val) or a.val in schedule.inputs for a in op.args)
    )

    layouts: dict[OpId, tuple[LayoutChoice, ...]] = {}
    methods: dict[OpId, tuple[ExecMethod, ...]] = {}
    for op in ops:
        l_sp = tensor_choices(op, schedule, visa, shape0, machine)
        layouts[op.id] = l_sp.items
        m_seen: dict[str, ExecMethod] = {}
        for lc in l_sp.items:
            for meth in legal_methods(op, lc, visa, machine).items:
                m_seen.setdefault(meth.model_dump_json(), meth)
        methods[op.id] = tuple(m_seen.values()) if m_seen else (op.method,)

    prod_of: dict[ValId, OpId] = {v: op.id for op in ops for v in op.outs}
    consumers_map: dict[int, list[int]] = {int(oid): [] for oid in op_ids}
    edge_list: list[EdgeDomain] = []
    seen_edges: set[tuple[OpId, OpId, ValId]] = set()

    def edge_scope(u: OpId, w: OpId) -> ShiftScope:
        u_in, w_in = u in inner_shift, w in inner_shift
        if u_in and not w_in:
            return ShiftScope.PRODUCER if fold_of[u] == fold_of[w] else ShiftScope.CONSUMER
        if u_in and w_in and fold_of[u] != fold_of[w]:
            return ShiftScope.NONE
        if w_in and not u_in and fold_of[u] != fold_of[w]:
            return ShiftScope.PRODUCER
        return ShiftScope.BOTH

    for w_op in ops:
        for arg in w_op.args:
            if not isinstance(arg, Val):
                continue
            u_id = prod_of.get(arg.val)
            if u_id is None or u_id == w_op.id:
                continue
            if int(w_op.id) not in consumers_map[int(u_id)]:
                consumers_map[int(u_id)].append(int(w_op.id))
            ek = (u_id, w_op.id, arg.val)
            if ek in seen_edges:
                continue
            seen_edges.add(ek)
            plans_by_pair: dict[tuple[int, int], tuple[TransferPlan, ...]] = {}
            for lu, u_lc in enumerate(layouts[u_id]):
                for lw, w_lc in enumerate(layouts[w_op.id]):
                    dst_vt = w_lc.in_layouts.get(arg.val)
                    if dst_vt is None or u_lc.out_layout == dst_vt:
                        continue
                    if w_lc.elided:
                        plans_by_pair[(lu, lw)] = ()
                        continue
                    plans_by_pair[(lu, lw)] = transfer_alternatives(
                        u_lc.out_layout, dst_vt, shape0, machine
                    ).items
            if plans_by_pair:
                eid = EdgeId(len(edge_list))
                sc = edge_scope(u_id, w_op.id)
                edge_list.append(EdgeDomain(eid, u_id, w_op.id, arg.val, plans_by_pair, 0, sc))

    seq_vars = SequenceVars(fold_domains, hoistable, sh_caps, fold_of, inner_shift, deferred)
    ten_vars = TensorVars(layouts, tuple(edge_list))
    meth_vars = MethodVars(methods)
    variables = Variables(op_ids, seq_vars, ten_vars, meth_vars)

    def trips_for(fid: int | None, tile: int, hoisted: bool, shape: Shape) -> int:
        if hoisted or fid is None:
            return 1
        info = fold_by_id[fid]
        if info.tile is None or tile <= 0:
            return 1
        ax_ext = dict(shape.axes).get(info.axis, info.tile)
        return max(1, (ax_ext + tile - 1) // tile)

    op_costs: dict[OpId, dict[OpKey, tuple[ShapeCost, ...]]] = {}
    for op in ops:
        fid = fold_of[op.id]
        t_dom = fold_domains[fid] if fid is not None else (0,)
        info = fold_by_id[fid] if fid is not None else None
        base_t = (info.tile or 0) if info is not None else 0
        t_sym = info.tile_sym if info is not None else ""
        h_dom = (False, True) if op.id in hoistable else (False,)
        tbl: dict[OpKey, tuple[ShapeCost, ...]] = {}
        for t in t_dom:
            for lu, lc in enumerate(layouts[op.id]):
                for mu, meth in enumerate(methods[op.id]):
                    for ho in h_dom:
                        row = tuple(
                            price_op(
                                op,
                                lc,
                                meth,
                                visa,
                                TilePriceCtx(
                                    t,
                                    base_t,
                                    t_sym,
                                    trips_for(fid, t, ho, sh),
                                    sh,
                                    machine,
                                    cfg.compiler,
                                ),
                            )
                            for sh in shapes
                        )
                        tbl[(t, lu, mu, ho)] = row
        op_costs[op.id] = tbl

    edge_costs: dict[EdgeId, dict[EdgeKey, tuple[ShapeCost, ...]]] = {}
    for edge in edge_list:
        p_fid = fold_of[edge.producer]
        fid = p_fid if p_fid is not None else fold_of[edge.consumer]
        t_dom = fold_domains[fid] if fid is not None else (0,)
        info = fold_by_id[fid] if fid is not None else None
        base_t = (info.tile or 0) if info is not None else 0
        t_sym = info.tile_sym if info is not None else ""
        etbl: dict[EdgeKey, tuple[ShapeCost, ...]] = {}
        for (lu, lw), plans in edge.plans.items():
            dst_vt = layouts[edge.consumer][lw].in_layouts[edge.val]
            for pidx, plan in enumerate(plans):
                for t in t_dom:
                    row = tuple(
                        price_edge(
                            plan,
                            dst_vt,
                            TilePriceCtx(
                                t,
                                base_t,
                                t_sym,
                                trips_for(fid, t, False, sh),
                                sh,
                                machine,
                                cfg.compiler,
                            ),
                        )
                        for sh in shapes
                    )
                    etbl[(t, lu, lw, pidx)] = row
        edge_costs[edge.id] = etbl

    smax = max(sh_caps.values(), default=0)
    horizons: list[int] = []
    for s in range(len(shapes)):
        tot = sum(
            max((row[s].duration_ticks for row in op_costs[oid].values()), default=0)
            for oid in op_ids
        )
        tot += sum(
            max((row[s].duration_ticks for row in edge_costs[e.id].values()), default=0)
            for e in edge_list
        )
        horizons.append(max(1, tot * (smax + 2) + 10))

    limits = resource_limits(machine, cfg.compiler)
    parameters = Parameters(shapes, op_costs, edge_costs, tuple(horizons), limits)
    precs = build_precedences(schedule, ops, variables)
    cons_tup = {k: tuple(v) for k, v in consumers_map.items()}
    caps = build_capacities(
        variables, parameters, CapContext(cons_tup, visa.static, machine, cfg.compiler)
    )
    coups = build_couplings(schedule, ops, hoistable)
    targets = cfg.targets or tuple(physical_floor(schedule, visa, sh, machine) for sh in shapes)
    objective = Objective(cfg.metric, targets, cfg.layers, cfg.scale)
    return Program(variables, parameters, (*precs, *caps, *coups), objective)
