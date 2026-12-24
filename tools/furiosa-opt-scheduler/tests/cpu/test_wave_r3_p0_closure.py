"""Wave R3-B RED->GREEN regression suite closing Astra R3-A P0s, Packet<D>, and root cap."""

from __future__ import annotations

import importlib
import itertools
import math
import time
from types import MappingProxyType

import pytest

from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.cost.route import component_switch_config, factorized_route
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.visa import control as vc
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine
from furiosa_opt_scheduler.machine.compiler import CODE_REGION_BYTES
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.optimization.csp import benders as benders_mod
from furiosa_opt_scheduler.optimization.csp import benders_sub as sub_mod
from furiosa_opt_scheduler.optimization.csp import modulo as modulo_mod
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, Target, certify, solve
from furiosa_opt_scheduler.search.certificate import RegionOutcome, Unknown
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program import (
    Capacity,
    Demand,
    EdgeDomain,
    EdgeId,
    Guard,
    MethodVars,
    Objective,
    ObjectiveMetric,
    Parameters,
    Precedence,
    Program,
    ResourceId,
    SegmentSpec,
    SequenceVars,
    ShapeCost,
    ShiftScope,
    Span,
    TensorVars,
    Variables,
)
from furiosa_opt_scheduler.search.solver import cegis as cegis_mod
from furiosa_opt_scheduler.search.solver.nest import NestQuery
from furiosa_opt_scheduler.search.space.method import legal_methods
from furiosa_opt_scheduler.search.space.operand import LayoutChoice
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.transfer import TransferKind, TransferPlan

part_mod = importlib.import_module("furiosa_opt_scheduler.search.solver.partition")


def make_bf16_dm(sym: str, size: int, hidden: int = 128) -> sc.Dm:
    return sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Stride(inner=mp.Symbol(symbol="H", size=hidden), stride=16),
        element=mp.Pair(
            left=mp.Symbol(symbol=sym, size=size),
            right=mp.Modulo(inner=mp.Symbol(symbol="H", size=hidden), modulo=16),
        ),
    )


def make_bf16_hbm(sym: str, size: int, hidden: int = 128) -> sc.Hbm:
    return sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        element=mp.Pair(
            left=mp.Symbol(symbol=sym, size=size),
            right=mp.Symbol(symbol="H", size=hidden),
        ),
    )


def make_cost(
    ticks: int,
    engines: frozenset[ResourceId] = frozenset(),
    dm: int = 0,
) -> ShapeCost:
    dur = Duration(ticks * 1e-3)
    return ShapeCost(Interval(dur, dur), work.Memory(dm=dm), work.Memory(), engines)


def make_layout(dm: sc.Dm, *, is_base: bool = True) -> LayoutChoice:
    return LayoutChoice(MappingProxyType({}), dm, is_base=is_base)


def bf_oracle_opt(program: Program, max_period: int) -> int | None:
    """Independent brute-force integer-start/shift enumerator (zero calls to `solve_program`)."""
    vars_p, params, obj = program.variables, program.parameters, program.objective
    op_ids = tuple(int(o) for o in vars_p.op_ids)
    n_shapes = len(params.shapes)
    assert n_shapes == 1, "small oracle handles single-shape trees"
    scale = max(1, obj.scale)
    tgt = obj.target_ticks[0]
    finite = obj.metric is ObjectiveMetric.FINITE_EXECUTION_LATENCY
    layers = max(1, obj.layers) if finite else 1

    best_z: int | None = None
    lay_domains = [range(len(vars_p.tensor.layouts[sc.OpId(o)])) for o in op_ids]
    meth_domains = [range(len(vars_p.method.methods[sc.OpId(o)])) for o in op_ids]
    sh_domains = [range(vars_p.sequence.shift_max.get(sc.OpId(o), 0) + 1) for o in op_ids]

    for lays in itertools.product(*lay_domains):
        lay_m = dict(zip(op_ids, lays, strict=True))
        for meths in itertools.product(*meth_domains):
            meth_m = dict(zip(op_ids, meths, strict=True))
            durs: dict[int, int] = {}
            ok_op = True
            for o in op_ids:
                key = (0, lay_m[o], meth_m[o], False)
                if key not in params.op_costs[sc.OpId(o)]:
                    ok_op = False
                    break
                durs[o] = params.op_costs[sc.OpId(o)][key][0].duration_ticks
            if not ok_op:
                continue

            act_edges: list[tuple[EdgeDomain, int, int]] = []
            edge_ok = True
            for ed in vars_p.tensor.edges:
                lu = 0 if ed.producer is None else lay_m[int(ed.producer)]
                lw = lay_m[int(ed.consumer)]
                if (lu, lw) not in ed.plans:
                    continue
                plans = ed.plans[(lu, lw)]
                if not plans:
                    edge_ok = False
                    break
                row = params.edge_costs.get(ed.id, {}).get((0, lu, lw, 0))
                if row is None:
                    edge_ok = False
                    break
                act_edges.append((ed, 0, row[0].duration_ticks))
            if not edge_ok:
                continue

            for shs in itertools.product(*sh_domains):
                sh_m = dict(zip(op_ids, shs, strict=True))
                if (
                    finite
                    and layers <= 1
                    and any(
                        sh_m[o] > 0 for o in op_ids if sc.OpId(o) not in vars_p.sequence.inner_shift
                    )
                ):
                    continue
                for per in range(1, max_period + 1):
                    if any(durs[o] > per for o in op_ids):
                        continue
                    if any(ed_d > per for _, _, ed_d in act_edges):
                        continue
                    st_domains = [range(per - durs[o] + 1) for o in op_ids]
                    ed_domains = [range(per - ed_d + 1) for _, _, ed_d in act_edges]
                    for op_sts in itertools.product(*st_domains):
                        st_m = dict(zip(op_ids, op_sts, strict=True))
                        en_m = {o: st_m[o] + durs[o] for o in op_ids}
                        # Check precedences.
                        prec_ok = True
                        for c in program.constraints:
                            if not isinstance(c, Precedence):
                                continue
                            if (
                                c.consumer_layouts is not None
                                and lay_m[c.consumer] not in c.consumer_layouts
                            ):
                                continue
                            if c.scope is ShiftScope.NONE:
                                ds = 0
                            elif c.scope is ShiftScope.PRODUCER:
                                ds = sh_m[c.producer]
                            elif c.scope is ShiftScope.CONSUMER:
                                ds = -sh_m[c.consumer]
                            else:
                                ds = sh_m[c.producer] - sh_m[c.consumer]
                                if (
                                    vars_p.sequence.shift_max.get(sc.OpId(c.consumer), 0) > 0
                                    and sh_m[c.producer] < sh_m[c.consumer] - c.distance
                                ):
                                    prec_ok = False
                                    break
                            if en_m[c.producer] - st_m[c.consumer] > (ds + c.distance) * per:
                                prec_ok = False
                                break
                        if not prec_ok:
                            continue

                        for ed_sts in itertools.product(*ed_domains):
                            e_ok = True
                            for (ed, _, ed_d), est in zip(act_edges, ed_sts, strict=True):
                                p = None if ed.producer is None else int(ed.producer)
                                if p is not None and est < en_m[p]:
                                    e_ok = False
                                    break
                                p_sh = 0 if p is None else sh_m[p]
                                cons = tuple(int(c) for c in (ed.consumers or (ed.consumer,)))
                                for cid in cons:
                                    if ed.scope is ShiftScope.NONE:
                                        ds_e = 0
                                    elif ed.scope is ShiftScope.PRODUCER:
                                        ds_e = p_sh
                                    elif ed.scope is ShiftScope.CONSUMER:
                                        ds_e = -sh_m[cid]
                                    else:
                                        ds_e = p_sh - sh_m[cid]
                                    if est + ed_d - st_m[cid] > (ds_e + ed.distance) * per:
                                        e_ok = False
                                        break
                                if not e_ok:
                                    break
                            if not e_ok:
                                continue

                            # Check exclusive & memory capacities at every tick t in [0, per).
                            cap_ok = True
                            for c in program.constraints:
                                if not isinstance(c, Capacity):
                                    continue
                                rid, lim = c.resource, c.limit
                                for t in range(per):
                                    load = 0
                                    for d in c.demands:
                                        if d.amount <= 0 or d.owner is None:
                                            continue
                                        g = d.guard
                                        bad_l = g.layout is not None and g.layout != lay_m[d.owner]
                                        bad_m = g.method is not None and g.method != meth_m[d.owner]
                                        if bad_l or bad_m:
                                            continue
                                        if d.span.is_static:
                                            load += d.amount
                                        elif d.span.begin is not None:
                                            b0 = st_m[d.span.begin]
                                            e0 = max(en_m[e] for e in d.span.ends)
                                            if b0 <= t < e0:
                                                load += d.amount
                                    for (ed, _, ed_d), est in zip(act_edges, ed_sts, strict=True):
                                        lu = 0 if ed.producer is None else lay_m[int(ed.producer)]
                                        lw = lay_m[int(ed.consumer)]
                                        sc_e = params.edge_costs[ed.id][(0, lu, lw, 0)][0]
                                        dems_e = sc_e.resource_demands
                                        amt = next((a for r, a in dems_e if r == rid), 0)
                                        if (
                                            amt > 0
                                            and not c.enforce_zero_duration
                                            and est <= t < est + ed_d
                                        ):
                                            load += amt
                                    if load > lim:
                                        cap_ok = False
                                        break
                                if not cap_ok:
                                    break
                                if not cap_ok:
                                    break
                            if not cap_ok:
                                continue

                            if finite and layers > 1 and any(v > 0 for v in sh_m.values()):
                                pro = max(
                                    (sh_m[o] * per - st_m[o] for o in op_ids),
                                    default=0,
                                )
                                epi = max(
                                    (en_m[o] - sh_m[o] * per for o in op_ids),
                                    default=0,
                                )
                                for (ed, _, ed_d), est in zip(act_edges, ed_sts, strict=True):
                                    esh = 0 if ed.producer is None else sh_m[int(ed.producer)]
                                    pro = max(pro, esh * per - est)
                                    epi = max(epi, est + ed_d - esh * per)
                                pro = max(0, pro)
                                epi = max(0, min(per, epi))
                                num = pro + (layers - 1) * per + epi
                                z_cand = math.ceil((num * scale) / (layers * tgt))
                            else:
                                z_cand = math.ceil((per * scale) / tgt)
                            if best_z is None or z_cand < best_z:
                                best_z = z_cand
    return best_z


# ---------------------------------------------------------------------------
# (A.1) Hardware Packet<D> split in cost/route.py (V260Scaled -> V261Scaled)
# ---------------------------------------------------------------------------


def test_packet_split_rejects_v260_to_v261_illegal_switch() -> None:
    """`V260Scaled -> V261Scaled` must return `None` for Switch (Packet<f8e4m3>=32, NOT 384!)."""
    mach = Machine()
    og = mp.Symbol(symbol="OutGroups", size=4)
    inter = mp.Symbol(symbol="Intermediate", size=12288)
    rt64 = mp.Symbol(symbol="RowTile64", size=64)
    one = mp.Broadcast(size=1)
    cl2 = mp.Broadcast(size=2)

    inter_half = mp.Stride(inner=mp.Modulo(inner=inter, modulo=768), stride=384)
    v260_sl = mp.Pair(
        left=og,
        right=mp.Pair(
            left=inter_half,
            right=mp.Pair(
                left=mp.Modulo(inner=mp.Stride(inner=rt64, stride=8), modulo=2),
                right=mp.Pair(
                    left=mp.Modulo(inner=mp.Stride(inner=rt64, stride=16), modulo=2),
                    right=mp.Padding(inner=one, padding=4),
                ),
            ),
        ),
    )
    v260_el = mp.Pair(
        left=mp.Modulo(inner=rt64, modulo=8),
        right=mp.Pair(
            left=mp.Stride(inner=rt64, stride=32),
            right=mp.Modulo(inner=inter, modulo=384),
        ),
    )
    v261_sl = mp.Pair(
        left=og,
        right=mp.Pair(
            left=inter_half,
            right=mp.Pair(
                left=mp.Padding(inner=one, padding=2),
                right=mp.Padding(inner=one, padding=8),
            ),
        ),
    )
    v261_el = mp.Pair(
        left=mp.Modulo(inner=rt64, modulo=8),
        right=mp.Pair(
            left=mp.Stride(inner=rt64, stride=8),
            right=mp.Modulo(inner=inter, modulo=384),
        ),
    )
    v260_data = sc.Dm(
        scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=v260_sl, element=v260_el
    )
    v261_data = sc.Dm(
        scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=v261_sl, element=v261_el
    )
    v260_sc = sc.Dm(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=v260_sl,
        element=mp.Pair(
            left=mp.Stride(inner=mp.Modulo(inner=inter, modulo=384), stride=128),
            right=mp.Pair(
                left=mp.Stride(inner=rt64, stride=32),
                right=mp.Modulo(inner=rt64, modulo=8),
            ),
        ),
    )
    v261_sc = sc.Dm(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=v261_sl,
        element=mp.Pair(
            left=mp.Stride(inner=mp.Modulo(inner=inter, modulo=384), stride=128),
            right=rt64,
        ),
    )
    sizes = {"OutGroups": 4, "Intermediate": 12288, "RowTile64": 64}

    assert component_switch_config(v260_data, v261_data, sizes, mach) is None
    assert factorized_route((v260_sl, v261_sl), (v260_el, v261_el), sizes, 8, 128) is None

    # Legal methods on a Tdma Transfer V260Scaled -> V261Scaled must NOT propose SwitchMethod!
    v260_scaled = sc.Scaled(data=v260_data, scale=v260_sc, format=sc.ScaleFormat.FP8_BLOCK)
    v261_scaled = sc.Scaled(data=v261_data, scale=v261_sc, format=sc.ScaleFormat.FP8_BLOCK)
    op = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    choice = LayoutChoice(MappingProxyType({sc.ValId(0): v260_scaled}), v261_scaled, is_base=True)
    visa = VisaIr(function="v260_261", chips=1, ops={})
    meths = legal_methods(op, choice, visa, mach).items
    assert not any(isinstance(m, mt.SwitchMethod) for m in meths), (
        f"illegal Switch proposed: {meths}"
    )


# ---------------------------------------------------------------------------
# (A.2) Multi-Regime partition.py root budget cap (<= 25% when len(var_axes) > 0)
# ---------------------------------------------------------------------------


def test_partition_caps_root_budget_share_for_multi_regime_splitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `len(var_axes) > 0`, root `solve_rect` uses <= 25% of budget so splitting runs."""
    mach = Machine()
    hbm = make_bf16_hbm("RowCap", 128, 128)
    dm = make_bf16_dm("RowTile", 64, 128)
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    c = sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(4), out=sc.ValId(5))
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(c,),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                params=(sc.TensorParam(tensor=dm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), loop_t),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(2)), loop_t, sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(4),),
                aliases=((0, 0),),
            ),
        ),
    )
    ir = sc.ScheduleIr(
        family="root_cap",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(5),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): hbm,
            sc.ValId(3): dm,
            sc.ValId(4): hbm,
            sc.ValId(5): hbm,
        },
        body=(sc.Empty(out=sc.ValId(1)), fold),
    )
    rd = work.Hbm("op:0", 64 * 128 * 2, 256, work.HbmDirection.READ, work.Engine.TDMA)
    wr = work.Hbm("op:1", 64 * 128 * 2, 256, work.HbmDirection.WRITE, work.Engine.TDMA)
    visa = VisaIr(
        function="root_cap", chips=1, ops={sc.OpId(0): OpWork((rd,)), sc.OpId(1): OpWork((wr,))}
    )
    env = Envelope((AxisRange("Row", range(1, 129)),))

    recorded_budgets_s: list[float] = []
    orig_solve_nests = part_mod.solve_nests

    def spy_solve_nests(src: sc.ScheduleIr, v: VisaIr, query: NestQuery) -> RegionOutcome:
        recorded_budgets_s.append(query.budget.microseconds * 1e-6)
        return orig_solve_nests(src, v, query)

    monkeypatch.setattr(part_mod, "solve_nests", spy_solve_nests)
    total_s = 10.0
    part_mod.partition(ir, visa, env, Target(mach, Compiler.ideal()), Duration(total_s * 1e6))
    assert recorded_budgets_s, "solve_nests was never called"
    assert recorded_budgets_s[0] <= total_s * 0.25 + 0.05, (
        f"root solve_nests grabbed {recorded_budgets_s[0]:.2f}s > 25% of {total_s:.2f}s"
    )


# ---------------------------------------------------------------------------
# (B.1) Astra P0-1: Conditional edge must NOT add path LB when inactive
# ---------------------------------------------------------------------------


def test_p0_1_conditional_edge_inactive_at_layout0_returns_optimal_4() -> None:
    """Astra P0-1: 3-op counterexample (A=3, C=1, B=4@L0 or B=1+edge1@L1) must give Optimal 4."""
    dm = make_bf16_dm("RowTile", 64)
    lc0, lc1 = make_layout(dm, is_base=True), make_layout(dm, is_base=False)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sh = Shape((("Row", 64),))
    a, b, c = sc.OpId(0), sc.OpId(1), sc.OpId(2)
    op_costs = {
        a: {(0, 0, 0, False): (make_cost(3),)},
        b: {
            (0, 0, 0, False): (make_cost(4),),
            (0, 1, 0, False): (make_cost(1),),
        },
        c: {(0, 0, 0, False): (make_cost(1),)},
    }
    ed0 = EdgeDomain(
        id=EdgeId(0),
        producer=a,
        consumer=b,
        val=sc.ValId(0),
        plans={(0, 1): (TransferPlan(TransferKind.DMA_COPY, None, ()),)},
        distance=0,
        scope=ShiftScope.BOTH,
    )
    edge_costs = {EdgeId(0): {(0, 0, 1, 0): (make_cost(1),)}}
    prog = Program(
        variables=Variables(
            op_ids=(a, b, c),
            sequence=SequenceVars(
                folds={},
                hoistable=frozenset(),
                shift_max={a: 0, b: 0, c: 0},
                fold_of={a: None, b: None, c: None},
                segments=(SegmentSpec((), "", (0, 1, 2), None),),
            ),
            tensor=TensorVars(layouts={a: (lc0,), b: (lc0, lc1), c: (lc0,)}, edges=(ed0,)),
            method=MethodVars(methods={a: (m0,), b: (m0,), c: (m0,)}),
        ),
        parameters=Parameters(
            shapes=(sh,),
            op_costs=op_costs,
            edge_costs=edge_costs,
            horizons=(20,),
            resource_limits={},
        ),
        constraints=(
            Precedence(producer=0, consumer=2, distance=0, scope=ShiftScope.BOTH),
            Precedence(
                producer=0,
                consumer=1,
                distance=0,
                scope=ShiftScope.BOTH,
                consumer_layouts=frozenset({1}),
            ),
        ),
        objective=Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(1e-3),), layers=1, scale=1000
        ),
    )

    bf_opt = bf_oracle_opt(prog, max_period=10)
    assert bf_opt == 4000, f"brute-force oracle expected 4000, got {bf_opt}"

    res = csp.solve_program(
        prog, budget=2.0, validator=lambda s: isinstance(check_solution(prog, s), Ok)
    )
    assert isinstance(res, csp.Optimal), f"expected Optimal, got {res!r}"
    assert res.dual == pytest.approx(4.0, abs=1e-4)
    assert res.primal == pytest.approx(4.0, abs=1e-4)
    assert isinstance(check_solution(prog, res.solution), Ok)


# ---------------------------------------------------------------------------
# (B.2) Astra P0-2: Multi-consumer edges, negative consumer shift, cyclic Kahn
# ---------------------------------------------------------------------------


def test_p0_2a_multi_consumer_edge_timing_rank_and_liveness() -> None:
    """Astra P0-2a: shared transfer 0->(1,2) on op 3's exclusive queue must give P=7 (not P=6)."""
    dm = make_bf16_dm("RowTile", 64)
    lc0 = make_layout(dm)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    ops = tuple(sc.OpId(i) for i in range(4))
    durs = (2, 1, 4, 1)
    q_rid = int(ResourceId.TDMA)

    for n_shapes in (1, 2):
        shapes = tuple(Shape((("Row", 64 * (i + 1)),)) for i in range(n_shapes))
        op_costs = {
            ops[i]: {
                (0, 0, 0, False): tuple(
                    make_cost(durs[i], frozenset({ResourceId.TDMA}) if i == 3 else frozenset())
                    for _ in range(n_shapes)
                )
            }
            for i in range(4)
        }
        ed0 = EdgeDomain(
            id=EdgeId(0),
            producer=ops[0],
            consumer=ops[1],
            consumers=(ops[1], ops[2]),
            val=sc.ValId(0),
            plans={(0, 0): (TransferPlan(TransferKind.DMA_COPY, None, ()),)},
            distance=0,
            scope=ShiftScope.BOTH,
        )
        edge_costs = {
            EdgeId(0): {
                (0, 0, 0, 0): tuple(
                    make_cost(1, frozenset({ResourceId.TDMA})) for _ in range(n_shapes)
                )
            }
        }
        caps = tuple(
            Capacity(
                resource=q_rid,
                shape=s,
                limit=1,
                demands=(Demand(owner=3, span=Span(begin=3, ends=(3,)), amount=1, guard=Guard()),),
            )
            for s in range(n_shapes)
        )
        prog = Program(
            variables=Variables(
                op_ids=ops,
                sequence=SequenceVars(
                    folds={},
                    hoistable=frozenset(),
                    shift_max={o: 0 for o in ops},
                    fold_of={o: None for o in ops},
                    segments=(SegmentSpec((), "", (0, 1, 2, 3), None),),
                ),
                tensor=TensorVars(layouts={o: (lc0,) for o in ops}, edges=(ed0,)),
                method=MethodVars(methods={o: (m0,) for o in ops}),
            ),
            parameters=Parameters(
                shapes=shapes,
                op_costs=op_costs,
                edge_costs=edge_costs,
                horizons=(20,) * n_shapes,
                resource_limits={q_rid: 1},
            ),
            constraints=(
                Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.BOTH),
                Precedence(producer=0, consumer=2, distance=0, scope=ShiftScope.BOTH),
                *caps,
            ),
            objective=Objective(
                ObjectiveMetric.STEADY_STATE_PERIOD,
                (Duration(1e-3),) * n_shapes,
                layers=1,
                scale=1000,
            ),
        )
        res = csp.solve_program(prog, budget=2.0)
        assert isinstance(res, csp.Optimal), f"n_shapes={n_shapes}: got {res!r}"
        chk = check_solution(prog, res.solution)
        assert isinstance(chk, Ok), f"n_shapes={n_shapes}: checker rejected: {chk}"
        assert res.solution.sequence.timings[0].period == 7


def test_p0_2b_negative_consumer_shift_enforced_in_one_bit_fast_path() -> None:
    """Astra P0-2b: durations (1,2,2), shift caps (0,1,0), 0->1 CONSUMER, 1->2 BOTH."""
    dm = make_bf16_dm("RowTile", 64)
    lc0 = make_layout(dm)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    ops = tuple(sc.OpId(i) for i in range(3))
    durs = (1, 2, 2)
    for n_shapes in (1, 2):
        shapes = tuple(Shape((("Row", 64 * (i + 1)),)) for i in range(n_shapes))
        op_costs = {
            ops[i]: {(0, 0, 0, False): tuple(make_cost(durs[i]) for _ in range(n_shapes))}
            for i in range(3)
        }
        prog = Program(
            variables=Variables(
                op_ids=ops,
                sequence=SequenceVars(
                    folds={},
                    hoistable=frozenset(),
                    shift_max={ops[0]: 0, ops[1]: 1, ops[2]: 0},
                    fold_of={o: None for o in ops},
                    segments=(SegmentSpec((), "", (0, 1, 2), None),),
                ),
                tensor=TensorVars(layouts={o: (lc0,) for o in ops}, edges=()),
                method=MethodVars(methods={o: (m0,) for o in ops}),
            ),
            parameters=Parameters(
                shapes=shapes,
                op_costs=op_costs,
                edge_costs={},
                horizons=(20,) * n_shapes,
                resource_limits={},
            ),
            constraints=(
                Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.CONSUMER),
                Precedence(producer=1, consumer=2, distance=0, scope=ShiftScope.BOTH),
            ),
            objective=Objective(
                ObjectiveMetric.STEADY_STATE_PERIOD,
                (Duration(1e-3),) * n_shapes,
                layers=1,
                scale=1000,
            ),
        )
        res = csp.solve_program(prog, budget=2.0)
        assert isinstance(res, csp.Optimal), f"n_shapes={n_shapes}: got {res!r}"
        chk = check_solution(prog, res.solution)
        assert isinstance(chk, Ok), f"n_shapes={n_shapes}: checker rejected: {chk}"
        assert res.solution.sequence.shifts[1] == 0
        assert res.solution.sequence.timings[0].period == 5


def test_p0_2c_cyclic_zero_tick_kahn_rejected_single_and_multi_shape() -> None:
    """Astra P0-2c: two zero-tick ops with arcs both ways + 1-tick op must be ProvenInfeasible."""
    dm = make_bf16_dm("RowTile", 64)
    lc0 = make_layout(dm)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    ops = tuple(sc.OpId(i) for i in range(3))
    durs = (0, 0, 1)
    for n_shapes in (1, 2):
        shapes = tuple(Shape((("Row", 64 * (i + 1)),)) for i in range(n_shapes))
        op_costs = {
            ops[i]: {(0, 0, 0, False): tuple(make_cost(durs[i]) for _ in range(n_shapes))}
            for i in range(3)
        }
        prog = Program(
            variables=Variables(
                op_ids=ops,
                sequence=SequenceVars(
                    folds={},
                    hoistable=frozenset(),
                    shift_max={o: 0 for o in ops},
                    fold_of={o: None for o in ops},
                    segments=(SegmentSpec((), "", (0, 1, 2), None),),
                ),
                tensor=TensorVars(layouts={o: (lc0,) for o in ops}, edges=()),
                method=MethodVars(methods={o: (m0,) for o in ops}),
            ),
            parameters=Parameters(
                shapes=shapes,
                op_costs=op_costs,
                edge_costs={},
                horizons=(10,) * n_shapes,
                resource_limits={},
            ),
            constraints=(
                Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.BOTH),
                Precedence(producer=1, consumer=0, distance=0, scope=ShiftScope.BOTH),
            ),
            objective=Objective(
                ObjectiveMetric.STEADY_STATE_PERIOD,
                (Duration(1e-3),) * n_shapes,
                layers=1,
                scale=1000,
            ),
        )
        res = csp.solve_program(prog, budget=2.0)
        assert isinstance(res, csp.ProvenInfeasible), f"n_shapes={n_shapes}: got {res!r}"


# ---------------------------------------------------------------------------
# (B.3) Astra P0-3: Finite peels include active transfers or fail closed
# ---------------------------------------------------------------------------


def test_p0_3_finite_peel_never_understates_external_or_internal_transfers() -> None:
    """Astra P0-3: finite peel must not return understated 13-tick (4.334) Optimal."""
    dm = make_bf16_dm("RowTile", 64)
    lc0 = make_layout(dm)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sh = Shape((("Row", 64),))
    a, b = sc.OpId(0), sc.OpId(1)

    # Case 1: External transfer [0,3) -> shifted A [3,4) -> B [0,4), 3 layers, target 1.
    ed_ext = EdgeDomain(
        id=EdgeId(0),
        producer=None,
        consumer=a,
        val=sc.ValId(0),
        plans={(0, 0): (TransferPlan(TransferKind.DMA_COPY, None, ()),)},
        distance=0,
        scope=ShiftScope.NONE,
    )
    prog_ext = Program(
        variables=Variables(
            op_ids=(a, b),
            sequence=SequenceVars(
                folds={},
                hoistable=frozenset(),
                shift_max={a: 1, b: 0},
                fold_of={a: None, b: None},
                segments=(SegmentSpec((), "", (0, 1), None),),
            ),
            tensor=TensorVars(layouts={a: (lc0,), b: (lc0,)}, edges=(ed_ext,)),
            method=MethodVars(methods={a: (m0,), b: (m0,)}),
        ),
        parameters=Parameters(
            shapes=(sh,),
            op_costs={
                a: {(0, 0, 0, False): (make_cost(1),)},
                b: {(0, 0, 0, False): (make_cost(4),)},
            },
            edge_costs={EdgeId(0): {(0, 0, 0, 0): (make_cost(3),)}},
            horizons=(20,),
            resource_limits={},
        ),
        constraints=(Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.BOTH),),
        objective=Objective(
            ObjectiveMetric.FINITE_EXECUTION_LATENCY, (Duration(1e-3),), layers=3, scale=1000
        ),
    )
    res_ext = csp.solve_program(prog_ext, budget=2.0)
    # Must NEVER report understated Optimal 4.334 (13 ticks)! Either Unknown or >= 16/3 = 5.334.
    if isinstance(res_ext, csp.Optimal | csp.Bounded):
        assert res_ext.primal >= 5.333, f"understated finite peel primal={res_ext.primal}"
    else:
        assert isinstance(res_ext, csp.Unknown), f"unexpected outcome: {res_ext!r}"

    # Case 2: Internal producer u=[0,1) -> e=[1,4) -> next-iter w=[0,2); epilogue must count e.
    z_op = sc.OpId(2)
    ed_int = EdgeDomain(
        id=EdgeId(0),
        producer=a,
        consumer=b,
        val=sc.ValId(0),
        plans={(0, 0): (TransferPlan(TransferKind.DMA_COPY, None, ()),)},
        distance=1,
        scope=ShiftScope.BOTH,
    )
    prog_int = Program(
        variables=Variables(
            op_ids=(a, b, z_op),
            sequence=SequenceVars(
                folds={},
                hoistable=frozenset(),
                shift_max={a: 0, b: 0, z_op: 1},
                fold_of={a: None, b: None, z_op: None},
                segments=(SegmentSpec((), "", (0, 1, 2), None),),
            ),
            tensor=TensorVars(layouts={a: (lc0,), b: (lc0,), z_op: (lc0,)}, edges=(ed_int,)),
            method=MethodVars(methods={a: (m0,), b: (m0,), z_op: (m0,)}),
        ),
        parameters=Parameters(
            shapes=(sh,),
            op_costs={
                a: {(0, 0, 0, False): (make_cost(1),)},
                b: {(0, 0, 0, False): (make_cost(2),)},
                z_op: {(0, 0, 0, False): (make_cost(1),)},
            },
            edge_costs={EdgeId(0): {(0, 0, 0, 0): (make_cost(3),)}},
            horizons=(12,),
            resource_limits={},
        ),
        constraints=(Precedence(producer=2, consumer=1, distance=0, scope=ShiftScope.BOTH),),
        objective=Objective(
            ObjectiveMetric.FINITE_EXECUTION_LATENCY, (Duration(1e-3),), layers=3, scale=1000
        ),
    )
    bf_int = bf_oracle_opt(prog_int, max_period=6)
    res_int = csp.solve_program(prog_int, budget=2.0)
    assert isinstance(res_int, csp.Optimal)
    assert bf_int is not None
    assert res_int.primal == pytest.approx(bf_int / 1000.0, abs=1e-4)


# ---------------------------------------------------------------------------
# (B.4) Astra P0-4: Timed-out tie node & unproved ties must NEVER return Optimal
# ---------------------------------------------------------------------------


def test_p0_4_timed_out_tie_returns_bounded_never_false_optimal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P0-4: layout 0 (A=2) timed out vs layout 1 (A=3) must return Bounded."""
    dm = make_bf16_dm("RowTile", 64)
    lc0, lc1 = make_layout(dm, is_base=True), make_layout(dm, is_base=False)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sh = Shape((("Row", 64),))
    a, b, c = sc.OpId(0), sc.OpId(1), sc.OpId(2)
    prog = Program(
        variables=Variables(
            op_ids=(a, b, c),
            sequence=SequenceVars(
                folds={},
                hoistable=frozenset(),
                shift_max={a: 0, b: 0, c: 0},
                fold_of={a: None, b: None, c: None},
                segments=(SegmentSpec((), "", (0, 1, 2), None),),
            ),
            tensor=TensorVars(layouts={a: (lc0, lc1), b: (lc0,), c: (lc0,)}, edges=()),
            method=MethodVars(methods={a: (m0,), b: (m0,), c: (m0,)}),
        ),
        parameters=Parameters(
            shapes=(sh,),
            op_costs={
                a: {(0, 0, 0, False): (make_cost(2),), (0, 1, 0, False): (make_cost(3),)},
                b: {(0, 0, 0, False): (make_cost(1),)},
                c: {(0, 0, 0, False): (make_cost(4),)},
            },
            edge_costs={},
            horizons=(20,),
            resource_limits={},
        ),
        constraints=(Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.BOTH),),
        objective=Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(1e-3),), layers=1, scale=1000
        ),
    )

    orig_sft = benders_mod.solve_fixed_timing

    def inject_timeout_l0(
        p: Program, choice: csp.MasterChoice, budget: float = 5.0, *, deadline: float | None = None
    ):
        if choice.layouts[0] == 0:
            return sub_mod.Stage2Unknown(0)
        return orig_sft(p, choice, budget, deadline=deadline)

    monkeypatch.setattr(benders_mod, "solve_fixed_timing", inject_timeout_l0)
    stats: list[csp.BendersStats] = []
    res = csp.solve_benders(prog, budget=2.0, stats=stats)
    assert isinstance(res, csp.Bounded), f"timed-out tie must return Bounded, got {res!r}"
    assert res.dual == pytest.approx(4.0, abs=1e-4)
    assert res.primal == pytest.approx(4.0, abs=1e-4)


def test_p0_4_skipped_tie_break_marks_ties_optimal_false() -> None:
    """Expired deadline after primary OPTIMAL must set `ties_optimal=False`."""
    dm = make_bf16_dm("RowTile", 64)
    lc0 = make_layout(dm)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sh = Shape((("Row", 64),))
    a, b = sc.OpId(0), sc.OpId(1)
    prog = Program(
        variables=Variables(
            op_ids=(a, b),
            sequence=SequenceVars(
                folds={},
                hoistable=frozenset(),
                shift_max={a: 1, b: 0},
                fold_of={a: None, b: None},
                segments=(SegmentSpec((), "", (0, 1), None),),
            ),
            tensor=TensorVars(layouts={a: (lc0,), b: (lc0,)}, edges=()),
            method=MethodVars(methods={a: (m0,), b: (m0,)}),
        ),
        parameters=Parameters(
            shapes=(sh,),
            op_costs={
                a: {(0, 0, 0, False): (make_cost(2),)},
                b: {(0, 0, 0, False): (make_cost(2),)},
            },
            edge_costs={},
            horizons=(10,),
            resource_limits={},
        ),
        constraints=(Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.BOTH),),
        objective=Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(1e-3),), layers=1, scale=1000
        ),
    )
    ch = csp.MasterChoice({}, {0: 0, 1: 0}, {0: 0, 1: 0}, {0: False, 1: False}, {})
    # Give enough deadline for primary solve (~3ms) but < 0.02s so tie-break is skipped.
    res = sub_mod.solve_fixed_timing(prog, ch, budget=0.015, deadline=time.monotonic() + 0.015)
    if isinstance(res, sub_mod.Stage2Optimal):
        assert not res.ties_optimal, "skipped tie-break solve must NOT set ties_optimal=True"


# ---------------------------------------------------------------------------
# (B.5) Astra P0-5: Reopen bound inversion (old_lb > u_z) rejected with ModelInvalid
# ---------------------------------------------------------------------------


def test_p0_5_reopen_bound_inversion_rejected_as_model_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P0-5: Unknown(LB=3000) followed by Bounded(U=2000, LB=1000) -> ModelInvalid."""
    dm = make_bf16_dm("RowTile", 64)
    lc0 = make_layout(dm)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sh = Shape((("Row", 64),))
    a = sc.OpId(0)
    prog = Program(
        variables=Variables(
            op_ids=(a,),
            sequence=SequenceVars(
                folds={},
                hoistable=frozenset(),
                shift_max={a: 0},
                fold_of={a: None},
                segments=(SegmentSpec((), "", (0,), None),),
            ),
            tensor=TensorVars(layouts={a: (lc0,)}, edges=()),
            method=MethodVars(methods={a: (m0,)}),
        ),
        parameters=Parameters(
            shapes=(sh,),
            op_costs={a: {(0, 0, 0, False): (make_cost(2),)}},
            edge_costs={},
            horizons=(10,),
            resource_limits={},
        ),
        constraints=(),
        objective=Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(1e-3),), layers=1, scale=1000
        ),
    )
    ch = csp.MasterChoice({}, {0: 0}, {0: 0}, {0: False}, {})
    valid_res = sub_mod.solve_fixed_timing(prog, ch, budget=1.0)
    assert isinstance(valid_res, sub_mod.Stage2Optimal)
    valid_sol = valid_res.solution

    calls = 0

    def fake_sft(
        p: Program, choice: csp.MasterChoice, budget: float = 5.0, *, deadline: float | None = None
    ):
        nonlocal calls
        calls += 1
        if calls == 1:
            return sub_mod.Stage2Unknown(3000)
        return sub_mod.Stage2Bounded(valid_sol, 2000, 1000)

    monkeypatch.setattr(benders_mod, "solve_fixed_timing", fake_sft)
    res = csp.solve_benders(
        prog, budget=2.0, validator=lambda s: isinstance(check_solution(prog, s), Ok)
    )
    assert isinstance(res, csp.ModelInvalid), (
        f"expected ModelInvalid on reopen inversion, got {res!r}"
    )


# ---------------------------------------------------------------------------
# (B.6) Astra P0-6: Digest, Launch exception probing, corner != envelope Optimal, split LB
# ---------------------------------------------------------------------------


def test_p0_6_target_digest_includes_machine_and_sub_trf_scale() -> None:
    """`target_digest` must change when `sub_trf_scale` or `Machine` rates change."""
    m1 = Machine()
    m2 = m1.with_rates([r.nominal * 0.5 for r in m1.rates()])
    c1 = Compiler.ideal()
    c2 = Compiler(rev="ideal", sub_trf_scale=2.5)
    assert cegis_mod.target_digest(Target(m1, c1)) != cegis_mod.target_digest(Target(m1, c2))
    assert cegis_mod.target_digest(Target(m1, c1)) != cegis_mod.target_digest(Target(m2, c1))


def test_p0_6_launch_exception_on_2d_rect_never_understated_optimal() -> None:
    """Astra P0-6: Launch exception `(66, 67)` inside `[1, 129)^2` is never understated Optimal."""
    mach, comp = Machine(), Compiler.ideal()
    hbm = make_bf16_hbm("Row", 128, 128)
    op0 = sc.Op(
        id=sc.OpId(0),
        op="PagedAttend",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir = sc.ScheduleIr(
        family="launch_exc",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): hbm, sc.ValId(1): hbm},
        body=(op0,),
    )
    leaf = work.Dpe(
        "op:0",
        64 * 128 * 128,
        mp.Scalar.BF16,
        work.ComputeUnit.MAIN,
        axes=("Cache", "Head", "Rows"),
    )
    ctrl: vc.Body = (
        vc.Read(var=0, tensor=10, index=vc.Const(0), limit=32),
        vc.Loop(var=1, begin=0, end=32, extent=vc.Var(0), body=(leaf,)),
    )
    visa = VisaIr(
        function="launch_exc",
        chips=1,
        digest="exc_d",
        ops={sc.OpId(0): OpWork(items=(leaf,), control=ctrl)},
    )
    ln_small = vc.Launch(digest="exc_d", inputs=(vc.Input(10, (2,)),))
    ln_large = vc.Launch(digest="exc_d", inputs=(vc.Input(10, (16,)),))
    launches = (
        ((("Row", 66), ("Context", 67)), ln_large),
        ((), ln_small),
    )
    env_rect = Envelope(
        (AxisRange("Row", range(1, 129)), AxisRange("Context", range(1, 129))),
        launches=launches,
    )
    env_pt = Envelope(
        (AxisRange("Row", range(66, 67)), AxisRange("Context", range(67, 68))),
        launches=launches,
    )
    res_pt = solve(ir, visa, env_pt, Target(mach, comp), Duration(2_000_000))
    assert isinstance(res_pt, Optimal)
    pt_obj = res_pt.objective

    res_rect = solve(ir, visa, env_rect, Target(mach, comp), Duration(3_000_000))
    # Must NOT return Optimal with primal below singleton (66, 67)!
    assert not isinstance(res_rect, Optimal) or res_rect.objective >= pt_obj - 1e-3, (
        f"rectangle returned false Optimal {res_rect.objective} < singleton (66,67) {pt_obj}"
    )
    if isinstance(res_rect, Optimal | Bounded):
        assert res_rect.certificate.primal_upper >= pt_obj - 1e-3, (
            f"rectangle primal {res_rect.certificate.primal_upper} < singleton (66,67) {pt_obj}"
        )
        assert isinstance(certify(res_rect, ir, visa, env_rect, Target(mach, comp)), Ok)


def test_p0_6_multi_point_corner_solve_never_promoted_to_optimal_without_proof() -> None:
    """Corner-only solve on a multi-point rectangle must report Bounded with sound LB."""
    mach, comp = Machine(), Compiler.ideal()
    hbm = make_bf16_hbm("RowCap", 128, 128)
    dm = make_bf16_dm("RowTile", 64, 128)
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    c = sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(4), out=sc.ValId(5))
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(c,),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                params=(sc.TensorParam(tensor=dm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), loop_t),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(2)), loop_t, sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(4),),
                aliases=((0, 0),),
            ),
        ),
    )
    ir = sc.ScheduleIr(
        family="multi_pt_bound",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(5),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): hbm,
            sc.ValId(3): dm,
            sc.ValId(4): hbm,
            sc.ValId(5): hbm,
        },
        body=(sc.Empty(out=sc.ValId(1)), fold),
    )
    rd = work.Hbm("op:0", 64 * 128 * 2, 256, work.HbmDirection.READ, work.Engine.TDMA)
    wr = work.Hbm("op:1", 64 * 128 * 2, 256, work.HbmDirection.WRITE, work.Engine.TDMA)
    visa = VisaIr(
        function="multi_pt_bound",
        chips=1,
        ops={sc.OpId(0): OpWork((rd,)), sc.OpId(1): OpWork((wr,))},
    )
    env = Envelope((AxisRange("Row", range(65, 129)),))
    res = solve(ir, visa, env, Target(mach, comp), Duration(2_000_000))
    assert isinstance(res, Bounded), (
        f"multi-point rectangle must be Bounded, got {type(res).__name__}"
    )
    assert res.certificate.dual_lower <= res.certificate.primal_upper + 1e-6
    assert isinstance(certify(res, ir, visa, env, Target(mach, comp)), Ok)


# ---------------------------------------------------------------------------
# (B.7) Astra P0-7: Centralized code admission & no 50ms post-build floor
# ---------------------------------------------------------------------------


def test_p0_7_code_admission_consistent_across_root_and_singleton_paths() -> None:
    """Astra P0-7: oversized code estimate returns Unknown on both range and singleton paths."""
    mach = Machine()
    hbm_w = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="Hidden", size=4096),
    )
    hbm_out = make_bf16_hbm("RowCap", 192, 4096)
    dm_w = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Stride(inner=mp.Symbol(symbol="Hidden", size=4096), stride=16),
        element=mp.Modulo(inner=mp.Symbol(symbol="Hidden", size=4096), modulo=16),
    )
    dm_x = make_bf16_dm("RowTile", 64, 4096)
    sched = sc.ScheduleIr(
        family="code_admit",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(6),),
        values={
            sc.ValId(0): hbm_w,
            sc.ValId(1): dm_w,
            sc.ValId(2): hbm_out,
            sc.ValId(3): hbm_out,
            sc.ValId(4): dm_x,
            sc.ValId(5): hbm_out,
            sc.ValId(6): hbm_out,
        },
        body=(
            sc.Empty(out=sc.ValId(2)),
            sc.Fold(
                axis="Row",
                tile=64,
                start=sc.Start(axis="Row"),
                end=sc.End(axis="Row"),
                var="t",
                carries=(
                    sc.Carry(
                        init=sc.ValId(2), param=sc.ValId(3), result=sc.ValId(5), out=sc.ValId(6)
                    ),
                ),
                body=(
                    sc.Op(
                        id=sc.OpId(0),
                        op="Transfer",
                        method=mt.TdmaMethod(),
                        args=(sc.Val(val=sc.ValId(0)),),
                        outs=(sc.ValId(1),),
                    ),
                    sc.Op(
                        id=sc.OpId(1),
                        op="Contract",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(1)), sc.Idx(index=sc.Loop(var="t"))),
                        outs=(sc.ValId(4),),
                    ),
                    sc.Op(
                        id=sc.OpId(2),
                        op="Transfer",
                        method=mt.TdmaMethod(),
                        args=(
                            sc.Val(val=sc.ValId(4)),
                            sc.Val(val=sc.ValId(3)),
                            sc.Idx(index=sc.Loop(var="t")),
                        ),
                        outs=(sc.ValId(5),),
                        aliases=((1, 0),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="code_admit",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                (work.Hbm("op:0", 200_000_000, 256, work.HbmDirection.READ, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork(
                (
                    work.Dpe(
                        "op:1",
                        2_000_000_000,
                        mp.Scalar.F8E4M3,
                        work.ComputeUnit.MAIN,
                        axes=("RowTile",),
                    ),
                ),
                axes={"RowTile": 64},
            ),
            sc.OpId(2): OpWork(
                (
                    work.Hbm(
                        "op:2",
                        524_288,
                        256,
                        work.HbmDirection.WRITE,
                        work.Engine.TDMA,
                        axes=("RowTile",),
                    ),
                ),
                axes={"RowTile": 64},
            ),
        },
    )
    comp = Compiler(rev="too_big", code_region_bytes=CODE_REGION_BYTES, code_op_bytes=1_000_000)
    res_range = solve(
        sched,
        visa,
        Envelope((AxisRange("Row", range(96, 193)),)),
        Target(mach, comp),
        Duration(2_000_000),
    )
    res_single = solve(
        sched,
        visa,
        Envelope((AxisRange("Row", range(96, 97)),)),
        Target(mach, comp),
        Duration(2_000_000),
    )
    assert isinstance(res_range, Unknown), (
        f"range bypassed code admission: {type(res_range).__name__}"
    )
    assert isinstance(res_single, Unknown), (
        f"singleton falsely claimed {type(res_single).__name__} from heuristic estimate"
    )


def test_p0_7_configure_solver_has_no_50ms_floor() -> None:
    """`configure_solver` respects sub-50ms remaining deadlines without inflating to 0.05s."""
    s = modulo_mod.configure_solver(4, 0.005)
    assert s.parameters.max_time_in_seconds <= 0.01


# ---------------------------------------------------------------------------
# (B.10) Independent Brute-Force Integer Oracle over small multi-choice trees
# ---------------------------------------------------------------------------


def test_independent_bruteforce_integer_oracle_matches_benders() -> None:
    """Independent integer enumerator verifies Benders `L == OPT == U` without `solve_program`."""
    dm = make_bf16_dm("RowTile", 64)
    lc0, lc1 = make_layout(dm, is_base=True), make_layout(dm, is_base=False)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    m1 = mt.DirectMethod(tu=work.ComputeUnit.SUB)
    sh = Shape((("Row", 64),))
    ops = (sc.OpId(0), sc.OpId(1), sc.OpId(2))
    main_r, sub_r = int(ResourceId.MAIN), int(ResourceId.SUB)

    op_costs = {
        ops[0]: {
            (0, 0, 0, False): (make_cost(2, frozenset({ResourceId.MAIN})),),
            (0, 0, 1, False): (make_cost(3, frozenset({ResourceId.SUB})),),
            (0, 1, 0, False): (make_cost(3, frozenset({ResourceId.MAIN})),),
            (0, 1, 1, False): (make_cost(2, frozenset({ResourceId.SUB})),),
        },
        ops[1]: {
            (0, 0, 0, False): (make_cost(3, frozenset({ResourceId.MAIN})),),
            (0, 0, 1, False): (make_cost(2, frozenset({ResourceId.SUB})),),
            (0, 1, 0, False): (make_cost(1, frozenset({ResourceId.MAIN})),),
            (0, 1, 1, False): (make_cost(2, frozenset({ResourceId.SUB})),),
        },
        ops[2]: {
            (0, 0, 0, False): (make_cost(2, frozenset({ResourceId.MAIN})),),
            (0, 0, 1, False): (make_cost(3, frozenset({ResourceId.SUB})),),
            (0, 1, 0, False): (make_cost(2, frozenset({ResourceId.MAIN})),),
            (0, 1, 1, False): (make_cost(1, frozenset({ResourceId.SUB})),),
        },
    }
    ed = EdgeDomain(
        id=EdgeId(0),
        producer=ops[0],
        consumer=ops[1],
        val=sc.ValId(0),
        plans={
            (0, 1): (TransferPlan(TransferKind.DMA_COPY, None, ()),),
            (1, 0): (TransferPlan(TransferKind.DMA_COPY, None, ()),),
        },
        distance=0,
        scope=ShiftScope.BOTH,
    )
    edge_costs = {
        EdgeId(0): {
            (0, 0, 1, 0): (make_cost(1),),
            (0, 1, 0, 0): (make_cost(2),),
        }
    }
    caps = (
        Capacity(
            resource=main_r,
            shape=0,
            limit=1,
            demands=tuple(
                Demand(owner=i, span=Span(begin=i, ends=(i,)), amount=1, guard=Guard(method=0))
                for i in range(3)
            ),
        ),
        Capacity(
            resource=sub_r,
            shape=0,
            limit=1,
            demands=tuple(
                Demand(owner=i, span=Span(begin=i, ends=(i,)), amount=1, guard=Guard(method=1))
                for i in range(3)
            ),
        ),
    )
    prog = Program(
        variables=Variables(
            op_ids=ops,
            sequence=SequenceVars(
                folds={},
                hoistable=frozenset(),
                shift_max={ops[0]: 1, ops[1]: 0, ops[2]: 0},
                fold_of={o: None for o in ops},
                segments=(SegmentSpec((), "", (0, 1, 2), None),),
            ),
            tensor=TensorVars(layouts={o: (lc0, lc1) for o in ops}, edges=(ed,)),
            method=MethodVars(methods={o: (m0, m1) for o in ops}),
        ),
        parameters=Parameters(
            shapes=(sh,),
            op_costs=op_costs,
            edge_costs=edge_costs,
            horizons=(12,),
            resource_limits={main_r: 1, sub_r: 1},
        ),
        constraints=(
            Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.BOTH),
            Precedence(producer=0, consumer=2, distance=0, scope=ShiftScope.BOTH),
            *caps,
        ),
        objective=Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(1e-3),), layers=1, scale=1000
        ),
    )
    bf_opt = bf_oracle_opt(prog, max_period=6)
    assert bf_opt is not None
    res = csp.solve_benders(
        prog, budget=3.0, validator=lambda s: isinstance(check_solution(prog, s), Ok)
    )
    assert isinstance(res, csp.Optimal)
    assert res.dual == pytest.approx(bf_opt / 1000.0, abs=1e-4)
    assert res.primal == pytest.approx(bf_opt / 1000.0, abs=1e-4)
    assert isinstance(check_solution(prog, res.solution), Ok)
