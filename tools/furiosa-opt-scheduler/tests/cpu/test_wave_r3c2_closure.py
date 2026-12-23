"""Wave R3-C2a regression closure: 5 Astra R3-C1 edge cases + Structural #2/#3 + A25."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler.cost import events as ev
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, certify, solve
from furiosa_opt_scheduler.search.certificate import ProvenInfeasible, Target, Unknown
from furiosa_opt_scheduler.search.certify_bind import (
    verify_replayed_route,
    verify_transfer_geometry,
)
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program import build_program
from furiosa_opt_scheduler.search.program.law import (
    Capacity,
    Demand,
    Guard,
    ObjectiveMetric,
    Precedence,
    ResourceId,
    ShiftScope,
    Span,
)
from furiosa_opt_scheduler.search.program.model import (
    MethodVars,
    Objective,
    Parameters,
    Program,
    SegmentSpec,
    SequenceVars,
    ShapeCost,
    TensorVars,
    Variables,
)
from furiosa_opt_scheduler.search.space import method as m_sp
from furiosa_opt_scheduler.search.space import operand as opd
from furiosa_opt_scheduler.search.space import sequence as seq_sp
from furiosa_opt_scheduler.search.space import transfer as x_sp
from furiosa_opt_scheduler.search.space.proof import (
    AxisRange,
    Envelope,
    uncovered_launch_witnesses,
)
from tests.cpu.test_wave_r3c_closure import make_launch_fixture


def make_scost(ns: int, eng: tuple[ResourceId, ...], dm_amt: int = 0) -> ShapeCost:
    dur = Duration(ns / 1000.0)
    return ShapeCost(Interval(dur, dur), work.Memory(dm=dm_amt), work.Memory(), frozenset(eng))


def test_astra_1_lazy_free_value_witness_no_stopiteration() -> None:
    """`uncovered_launch_witnesses` lazily picks free span coordinates without `StopIteration`."""
    _, _, ln_small, ln_large = make_launch_fixture()
    env = Envelope(
        (AxisRange("Row", range(1, 6)), AxisRange("Context", range(1, 6))),
        launches=(
            ((("Row", 1), ("Context", 1)), ln_small),
            ((("Row", 1), ("Context", 5)), ln_small),
            ((("Row", 5), ("Context", 1)), ln_small),
            ((("Row", 5), ("Context", 5)), ln_small),
            ((("Row", 3),), ln_small),
            ((), ln_large),
        ),
    )
    w = uncovered_launch_witnesses(env)
    assert w, "must return witnesses on [1,6)^2 when corners and midpoint are overridden"
    assert all(1 <= dict(pt)["Row"] <= 5 and 1 <= dict(pt)["Context"] <= 5 for pt in w)


def test_astra_2_per_region_extrema_rejects_false_launch_upper_bound() -> None:
    """Partial and 4-corner launch overrides expose min-coordinate extrema and bound U safely."""
    mach, comp = Machine(), Compiler.rngd()
    ir, visa, ln_small, ln_large = make_launch_fixture()

    env_row1 = Envelope(
        (AxisRange("Row", range(1, 129)), AxisRange("Context", range(1, 129))),
        launches=(((("Row", 1),), ln_small), ((), ln_large)),
    )
    w_r1 = uncovered_launch_witnesses(env_row1)
    assert (("Row", 2), ("Context", 1)) in w_r1
    res_r1 = solve(ir, visa, env_row1, Target(mach, comp), Duration(2_000_000))
    if isinstance(res_r1, Optimal | Bounded):
        assert res_r1.certificate.primal_upper >= 6000.0
        assert isinstance(certify(res_r1, ir, visa, env_row1, Target(mach, comp)), Ok)
    else:
        assert isinstance(res_r1, Unknown)

    env_4c = Envelope(
        (AxisRange("Row", range(1, 129)), AxisRange("Context", range(1, 129))),
        launches=(
            ((("Row", 1), ("Context", 1)), ln_small),
            ((("Row", 1), ("Context", 128)), ln_small),
            ((("Row", 128), ("Context", 1)), ln_small),
            ((("Row", 128), ("Context", 128)), ln_small),
            ((), ln_large),
        ),
    )
    w_4c = uncovered_launch_witnesses(env_4c)
    assert w_4c and any(dict(pt)["Row"] <= 2 and dict(pt)["Context"] <= 2 for pt in w_4c)
    res_4c = solve(ir, visa, env_4c, Target(mach, comp), Duration(3_000_000))
    if isinstance(res_4c, Optimal | Bounded):
        assert res_4c.certificate.primal_upper >= 10536.0
        assert isinstance(certify(res_4c, ir, visa, env_4c, Target(mach, comp)), Ok)
    else:
        assert isinstance(res_4c, Unknown)


def test_astra_3_unconditional_hbm_rf_rejection_across_all_methods() -> None:
    """`Hbm <-> Trf|Vrf` is rejected across Direct, InterChip, and Tdma everywhere."""
    mach, comp = Machine(), Compiler.rngd()
    one, two, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2), mp.Broadcast(size=2)
    sl = mp.Symbol(symbol="Out", size=64)
    el_d = mp.Symbol(symbol="K", size=64)
    el_s = mp.Symbol(symbol="K", size=16)

    hbm_d = sc.Hbm(scalar=mp.Scalar.F8E4M3, chip=one, element=mp.Pair(left=sl, right=el_d))
    hbm_s = sc.Hbm(scalar=mp.Scalar.F32, chip=one, element=mp.Pair(left=sl, right=el_s))
    hbm_sc = sc.Scaled(data=hbm_d, scale=hbm_s, format=sc.ScaleFormat.FP8_BLOCK)
    trf_d = sc.Trf(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=sl,
        lane=mp.Modulo(inner=el_d, modulo=8),
        element=mp.Stride(inner=el_d, stride=8),
    )
    vrf_s = sc.Vrf(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=sl, element=el_s)
    rf_sc = sc.Scaled(data=trf_d, scale=vrf_s, format=sc.ScaleFormat.FP8_BLOCK)
    sh = ev.Shape((("Row", 16),))

    trf_two = trf_d.model_copy(update={"chip": two})
    vrf_two = vrf_s.model_copy(update={"chip": two})
    assert x_sp.transfer_alternatives(hbm_d, trf_two, sh, mach).items == ()
    assert x_sp.transfer_alternatives(hbm_s, vrf_two, sh, mach).items == ()

    env16 = Envelope((AxisRange("Row", range(16, 17)),))
    for src_v, dst_v in (
        (hbm_d, trf_d),
        (trf_d, hbm_d),
        (hbm_s, vrf_s),
        (vrf_s, hbm_s),
        (hbm_sc, rf_sc),
        (rf_sc, hbm_sc),
    ):
        meth = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
        op_dir = sc.Op(
            id=sc.OpId(0),
            op=sc.OpName.TRANSFER,
            method=meth,
            args=(sc.Val(val=sc.ValId(0)),),
            outs=(sc.ValId(1),),
        )
        ir_t = sc.ScheduleIr(
            family="hbm_rf_dir",
            chips=1,
            inputs=(sc.ValId(0),),
            outputs=(sc.ValId(1),),
            values={sc.ValId(0): src_v, sc.ValId(1): dst_v},
            body=(op_dir,),
        )
        visa = VisaIr(function="hbm_rf_dir", chips=1, ops={})
        lc = opd.LayoutChoice({sc.ValId(0): src_v}, dst_v)
        assert m_sp.legal_methods(op_dir, lc, visa, mach).items == ()
        assert verify_replayed_route(op_dir, ir_t, mach) is not None
        assert verify_transfer_geometry(src_v, dst_v, meth, sh, mach) is not None
        res = solve(ir_t, visa, env16, Target(mach, comp), Duration(500_000))
        assert isinstance(res, ProvenInfeasible)


def test_astra_4_all_shape_cross_engine_memory_exclusion_rank() -> None:
    """2-shape 4-op memory exclusion binds shared rank across ALL shapes and proves Optimal 5."""
    dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=1),
        slice=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="E", size=16),
    )
    op_ids = (sc.OpId(0), sc.OpId(1), sc.OpId(2), sc.OpId(3))
    seq_v = SequenceVars(
        folds={},
        fold_of={o: None for o in op_ids},
        hoistable=frozenset(),
        shift_max={o: 0 for o in op_ids},
        segments=(SegmentSpec((), "body", (0, 1, 2, 3), None),),
    )
    ten_v = TensorVars(layouts={o: (opd.LayoutChoice({}, dm),) for o in op_ids}, edges=())
    met_v = MethodVars(
        methods={
            sc.OpId(0): (mt.TdmaMethod(),),
            sc.OpId(1): (mt.PdmaMethod(),),
            sc.OpId(2): (mt.DirectMethod(tu=work.ComputeUnit.MAIN),),
            sc.OpId(3): (mt.DirectMethod(tu=work.ComputeUnit.SUB),),
        }
    )
    c0 = (make_scost(3, (ResourceId.TDMA,)), make_scost(1, (ResourceId.TDMA,)))
    c1 = (make_scost(1, (ResourceId.PDMA,)), make_scost(3, (ResourceId.PDMA,)))
    c2 = (make_scost(1, (ResourceId.MAIN,), 6), make_scost(1, (ResourceId.MAIN,), 6))
    c3 = (make_scost(1, (ResourceId.SUB,), 6), make_scost(1, (ResourceId.SUB,), 6))
    op_costs = {
        sc.OpId(0): {(0, 0, 0, False): c0},
        sc.OpId(1): {(0, 0, 0, False): c1},
        sc.OpId(2): {(0, 0, 0, False): c2},
        sc.OpId(3): {(0, 0, 0, False): c3},
    }
    shapes = (ev.Shape((("Row", 1),)), ev.Shape((("Row", 2),)))
    params = Parameters(
        shapes,
        op_costs,
        {},
        (10, 10),
        {
            int(ResourceId.MAIN): 1,
            int(ResourceId.SUB): 1,
            int(ResourceId.TDMA): 1,
            int(ResourceId.PDMA): 1,
            int(ResourceId.DM): 10,
        },
    )
    constraints = (
        Precedence(0, 2, None, 0, ShiftScope.BOTH),
        Precedence(1, 3, None, 0, ShiftScope.BOTH),
        Capacity(
            int(ResourceId.DM),
            0,
            10,
            (Demand(2, Span(2, (2,)), 6, Guard()), Demand(3, Span(3, (3,)), 6, Guard())),
            enforce_zero_duration=True,
        ),
        Capacity(
            int(ResourceId.DM),
            1,
            10,
            (Demand(2, Span(2, (2,)), 6, Guard()), Demand(3, Span(3, (3,)), 6, Guard())),
            enforce_zero_duration=True,
        ),
    )
    obj = Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(0.001), Duration(0.001)), 1, 1)
    prog = Program(Variables(op_ids, seq_v, ten_v, met_v), params, constraints, obj)
    res = csp.solve_benders(prog, budget=2.0)
    assert isinstance(res, csp.Optimal) and res.primal == 5.0
    assert isinstance(check_solution(prog, res.solution), Ok)

    bad_t0 = replace(
        res.solution.sequence.timings[0],
        period=4,
        starts={0: 0, 1: 0, 3: 1, 2: 3},
        ends={0: 3, 1: 1, 3: 2, 2: 4},
    )
    bad_t1 = replace(
        res.solution.sequence.timings[1],
        period=4,
        starts={0: 0, 1: 0, 2: 1, 3: 3},
        ends={0: 1, 1: 3, 2: 2, 3: 4},
    )
    for rk in ((0, 1, 3, 2), (0, 1, 2, 3)):
        forged = replace(
            res.solution,
            sequence=replace(res.solution.sequence, timings=(bad_t0, bad_t1), ranks={(): rk}),
        )
        assert isinstance(check_solution(prog, forged), Err)


def test_astra_5_indexed_scaled_switch_validates_both_components() -> None:
    """Indexed `Scaled` Switch rejects sub-packet Q4/Q12 scale and accepts aligned Q8 with Layer."""
    mach, comp = Machine(), Compiler.rngd()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    outer = mp.Symbol(symbol="Outer", size=64)
    a2, b2 = mp.Symbol(symbol="A", size=2), mp.Symbol(symbol="B", size=2)
    lay2 = mp.Symbol(symbol="Layer", size=2)
    p32 = mp.Symbol(symbol="P", size=32)
    src_sl = mp.Pair(left=outer, right=mp.Pair(left=a2, right=b2))
    dst_sl = mp.Pair(left=outer, right=mp.Pair(left=b2, right=a2))
    sw_cfg = mt.InterTranspose(slice1=2, slice0=2, time0=1)

    for q_sz, with_layer, expect_ok in (
        (4, False, False),
        (12, False, False),
        (8, False, True),
        (8, True, True),
        (4, True, False),
    ):
        q = mp.Symbol(symbol="Q", size=q_sz)
        s_el_d = mp.Pair(left=lay2, right=p32) if with_layer else p32
        s_el_s = mp.Pair(left=lay2, right=q) if with_layer else q
        s_data = sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=src_sl, element=s_el_d)
        s_scale = sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=src_sl, element=s_el_s)
        s_dm = sc.Scaled(data=s_data, scale=s_scale, format=sc.ScaleFormat.FP8_BLOCK)
        d_dm = sc.Scaled(
            data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=dst_sl, element=p32),
            scale=sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=dst_sl, element=q),
            format=sc.ScaleFormat.FP8_BLOCK,
        )
        op_sw = sc.Op(
            id=sc.OpId(0),
            op=sc.OpName.TRANSFER,
            method=mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=sw_cfg),
            args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="l", off=0))),
            outs=(sc.ValId(1),),
        )
        carry = sc.Carry(init=sc.ValId(2), param=sc.ValId(3), result=sc.ValId(1), out=sc.ValId(4))
        fold = sc.Fold(
            var="l",
            axis="Layer",
            tile=None,
            start=sc.Start(axis="Layer"),
            end=sc.End(axis="Layer"),
            carries=(carry,),
            body=(op_sw,),
        )
        ir_sw = sc.ScheduleIr(
            family="sw_idx",
            chips=1,
            inputs=(sc.ValId(0), sc.ValId(2)),
            outputs=(sc.ValId(4),),
            values={
                sc.ValId(0): s_dm,
                sc.ValId(1): d_dm,
                sc.ValId(2): d_dm,
                sc.ValId(3): d_dm,
                sc.ValId(4): d_dm,
            },
            body=(fold,),
        )
        assert isinstance(ir_sw.check(), Ok)
        visa = VisaIr(function="sw_idx", chips=1, ops={})
        env = Envelope((AxisRange("Layer", range(2, 3)),))
        res = solve(ir_sw, visa, env, Target(mach, comp), Duration(500_000))
        if expect_ok:
            assert isinstance(res, Optimal | Bounded)
            assert isinstance(certify(res, ir_sw, visa, env, Target(mach, comp)), Ok)
        else:
            assert isinstance(res, ProvenInfeasible)
            assert verify_replayed_route(op_sw, ir_sw, mach) is not None


def test_a25_kahn_tie_break_orders_main_tdma_sub() -> None:
    """Equal-start ready ops in 1D Kahn projection emit in `Main -> Tdma -> Sub` order."""
    dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=1),
        slice=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="E", size=16),
    )
    op3 = (sc.OpId(0), sc.OpId(1), sc.OpId(2))
    seq3 = SequenceVars(
        folds={},
        fold_of={o: None for o in op3},
        hoistable=frozenset(),
        shift_max={o: 0 for o in op3},
        segments=(SegmentSpec((), "body", (0, 1, 2), None),),
    )
    ten3 = TensorVars(layouts={o: (opd.LayoutChoice({}, dm),) for o in op3}, edges=())
    met3 = MethodVars(
        methods={
            sc.OpId(0): (mt.DirectMethod(tu=work.ComputeUnit.SUB),),
            sc.OpId(1): (mt.TdmaMethod(),),
            sc.OpId(2): (mt.DirectMethod(tu=work.ComputeUnit.MAIN),),
        }
    )
    oc3 = {
        sc.OpId(0): {(0, 0, 0, False): (make_scost(5, (ResourceId.SUB,)),)},
        sc.OpId(1): {(0, 0, 0, False): (make_scost(5, (ResourceId.TDMA,)),)},
        sc.OpId(2): {(0, 0, 0, False): (make_scost(5, (ResourceId.MAIN,)),)},
    }
    p3 = Program(
        Variables(op3, seq3, ten3, met3),
        Parameters((ev.Shape((("Row", 1),)),), oc3, {}, (20,), {0: 1, 1: 1, 2: 1}),
        (
            Capacity(0, 0, 1, (Demand(2, Span(2, (2,)), 1, Guard()),)),
            Capacity(1, 0, 1, (Demand(0, Span(0, (0,)), 1, Guard()),)),
            Capacity(2, 0, 1, (Demand(1, Span(1, (1,)), 1, Guard()),)),
        ),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(0.005),), 1, 1),
    )
    res = csp.solve_benders(p3, budget=2.0)
    assert isinstance(res, csp.Optimal)
    assert res.solution.sequence.ranks[()] == (2, 1, 0)


def test_structural_outer_prefetch_and_stotrf_shift_unlocked() -> None:
    """`shift_caps` allows depth-0 outer prefetch for large Row and `StoTrf` shift=2."""
    mach = Machine()
    one, cl = mp.Broadcast(size=1), mp.Broadcast(size=1)
    sl = mp.Symbol(symbol="Sl", size=8)
    row_s = mp.Symbol(symbol="RowTile", size=64)
    k_s = mp.Symbol(symbol="K", size=64)
    rk_el = mp.Pair(left=row_s, right=k_s)
    hbm_w = sc.Hbm(scalar=mp.Scalar.BF16, chip=one, element=mp.Pair(left=sl, right=k_s))
    dm_w = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=cl, slice=sl, element=k_s)
    dm_x = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=cl, slice=sl, element=rk_el)
    trf_x = sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl,
        slice=sl,
        lane=mp.Modulo(inner=row_s, modulo=8),
        element=mp.Pair(left=mp.Stride(inner=row_s, stride=8), right=k_s),
    )
    op_w = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="l", off=0))),
        outs=(sc.ValId(1),),
    )
    op_ld = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(2)), sc.Idx(index=sc.Loop(var="t", off=0))),
        outs=(sc.ValId(3),),
    )
    op_st = sc.Op(
        id=sc.OpId(2),
        op=sc.OpName.TRANSFER,
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(3)),),
        outs=(sc.ValId(4),),
    )
    op_ct = sc.Op(
        id=sc.OpId(3),
        op=sc.OpName.CONTRACT,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(4)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(5),),
    )
    op_out = sc.Op(
        id=sc.OpId(4),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(5)), sc.Idx(index=sc.Loop(var="t", off=0))),
        outs=(sc.ValId(6),),
    )
    inner = sc.Fold(
        var="t",
        axis="Row",
        tile=64,
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        body=(op_ld, op_st, op_ct, op_out),
    )
    outer = sc.Fold(
        var="l",
        axis="Layer",
        tile=None,
        start=sc.Start(axis="Layer"),
        end=sc.End(axis="Layer"),
        body=(op_w, inner),
    )
    ir = sc.ScheduleIr(
        family="struct_shift",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(2)),
        outputs=(),
        values={
            sc.ValId(0): hbm_w,
            sc.ValId(1): dm_w,
            sc.ValId(2): hbm_w,
            sc.ValId(3): dm_x,
            sc.ValId(4): trf_x,
            sc.ValId(5): dm_x,
            sc.ValId(6): hbm_w,
        },
        body=(outer,),
    )
    dpe_it = work.Dpe("op:3", 4096, mp.Scalar.BF16, work.ComputeUnit.MAIN, active_slices=8)
    visa = VisaIr(function="struct_shift", chips=1, ops={sc.OpId(3): OpWork(items=(dpe_it,))})
    env = Envelope((AxisRange("Layer", range(4, 5)), AxisRange("Row", range(1024, 1025))))
    caps = seq_sp.shift_caps(ir, visa, env)
    assert caps[sc.OpId(0)] == 1, "outer weight prefetch must remain enabled for Row=1024"
    assert caps[sc.OpId(2)] == 2, "StoTrf transfer must allow shift=2 ping-pong"
    prog = build_program(ir, visa, env, mach)
    assert prog.variables.sequence.shift_max[sc.OpId(0)] == 1
    assert prog.variables.sequence.shift_max[sc.OpId(2)] == 2
