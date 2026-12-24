"""Wave R3-C5a closure tests: TDMA FIFO HOL, logical source slices, rf_war LB, HBM broadcast."""

from __future__ import annotations

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.cost.transfer_synth import synth_transfer_items
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.optimization.csp.benders_master import (
    MasterSolved,
    build_master,
    solve_master,
)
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
from furiosa_opt_scheduler.search.space import operand as opd
from furiosa_opt_scheduler.search.space.sharding import bcast_fusion_map


def make_scost(ticks: int, engs: tuple[ResourceId, ...]) -> ShapeCost:
    d = Duration(ticks / 1000.0)
    return ShapeCost(
        duration=Interval(d, d),
        output=work.Memory(),
        scratch=work.Memory(),
        engines=frozenset(engs),
    )


def test_tdma_fifo_orders_dep_tdma_before_pure_in_weight_tdma() -> None:
    """Dependent TDMA enters single TDMA FIFO ahead of equal-start external-input weight TDMA."""
    dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=1),
        slice=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="E", size=16),
    )
    # op:0 = root_tdma (50 ticks), op:1 = Main producer (10), op:2 = dep_tdma (2), op:3 = Main (10)
    ops = (sc.OpId(0), sc.OpId(1), sc.OpId(2), sc.OpId(3))
    seq = SequenceVars(
        folds={},
        fold_of={o: None for o in ops},
        hoistable=frozenset(),
        shift_max={o: 0 for o in ops},
        segments=(SegmentSpec((), "body", (0, 1, 2, 3), None),),
    )
    ten = TensorVars(layouts={o: (opd.LayoutChoice({}, dm),) for o in ops}, edges=())
    met = MethodVars(
        methods={
            sc.OpId(0): (mt.TdmaMethod(),),
            sc.OpId(1): (mt.DirectMethod(tu=work.ComputeUnit.MAIN),),
            sc.OpId(2): (mt.ClusterSwapMethod(),),
            sc.OpId(3): (mt.DirectMethod(tu=work.ComputeUnit.MAIN),),
        }
    )
    oc = {
        sc.OpId(0): {(0, 0, 0, False): (make_scost(50, (ResourceId.TDMA,)),)},
        sc.OpId(1): {(0, 0, 0, False): (make_scost(10, (ResourceId.MAIN,)),)},
        sc.OpId(2): {(0, 0, 0, False): (make_scost(2, (ResourceId.TDMA,)),)},
        sc.OpId(3): {(0, 0, 0, False): (make_scost(10, (ResourceId.MAIN,)),)},
    }
    prog = Program(
        Variables(ops, seq, ten, met),
        Parameters((Shape((("Row", 1),)),), oc, {}, (200,), {0: 1, 2: 1}),
        (
            Precedence(1, 2, None, 0, ShiftScope.BOTH),
            Precedence(2, 3, None, 0, ShiftScope.BOTH),
            Capacity(
                0,
                0,
                1,
                (
                    Demand(1, Span(1, (1,)), 1, Guard()),
                    Demand(3, Span(3, (3,)), 1, Guard()),
                ),
            ),
            Capacity(
                2,
                0,
                1,
                (
                    Demand(0, Span(0, (0,)), 1, Guard()),
                    Demand(2, Span(2, (2,)), 1, Guard()),
                ),
            ),
        ),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(0.001),), 1, 1),
    )
    res = csp.solve_benders(prog, budget=2.0)
    assert isinstance(res, csp.Optimal)
    tm = res.solution.sequence.timings[0]
    assert tm.period == 62
    assert tm.starts[2] < tm.starts[0], "dep_tdma must precede long root_tdma in TDMA FIFO"
    rank = res.solution.sequence.ranks[()]
    assert rank.index(2) < rank.index(0)


def test_sram_fanout_tracks_logical_source_slices_and_pe_egress() -> None:
    """Fanout>1 Sram records logical source slices and PE span separately for egress pricing."""
    mach, comp = Machine(), Compiler.rngd()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    h32 = mp.Stride(inner=mp.Symbol(symbol="H", size=4096), stride=128)
    pad8 = mp.Padding(inner=mp.Broadcast(size=1), padding=8)
    el = mp.Symbol(symbol="E", size=32768)
    src_all_pe = sc.Dm(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=mp.Pair(left=h32, right=pad8),
        element=el,
    )
    dst_all_pe = sc.Dm(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=mp.Pair(left=mp.Broadcast(size=8), right=h32),
        element=el,
    )
    it_all = synth_transfer_items(src_all_pe, dst_all_pe, mt.TdmaMethod(), "f8", ({}, mach))[0]
    assert isinstance(it_all, work.Sram)
    assert it_all.active_slices == 64
    assert it_all.active_pes == 8

    p64 = mp.Symbol(symbol="P", size=64)
    src_1pe = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=one, slice=p64, element=el)
    dst_4pe = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=one,
        slice=mp.Pair(left=mp.Broadcast(size=4), right=p64),
        element=el,
    )
    it_1pe = synth_transfer_items(src_1pe, dst_4pe, mt.TdmaMethod(), "f4", ({}, mach))[0]
    assert isinstance(it_1pe, work.Sram)
    assert it_1pe.active_slices == 64
    assert it_1pe.active_pes == 1
    d_1pe = duration(it_1pe, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    it_4pe = work.Sram("f4_4pe", it_1pe.bytes_count, 4, False, 64, cross_pe=True, fanout=4)
    d_4pe = duration(it_4pe, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    assert d_1pe > 2.5 * d_4pe


def test_master_rf_war_serialization_lower_bound_is_sound_and_tight() -> None:
    """Stage-1 Master serializes `rf_war` Sub producer + Main consumer (`dual_z >= d_p + d_c`)."""
    dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=1),
        slice=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="E", size=16),
    )
    ops = (sc.OpId(0), sc.OpId(1))
    seq = SequenceVars(
        folds={0: (16,)},
        fold_of={sc.OpId(0): 0, sc.OpId(1): 0},
        hoistable=frozenset(),
        shift_max={sc.OpId(0): 1, sc.OpId(1): 0},
        segments=(SegmentSpec(((0, 0),), "Row", (0, 1), 0),),
        inner_shift=frozenset(ops),
    )
    ten = TensorVars(layouts={o: (opd.LayoutChoice({}, dm),) for o in ops}, edges=())
    met = MethodVars(
        methods={
            sc.OpId(0): (mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=mt.Forwarding()),),
            sc.OpId(1): (mt.DirectMethod(tu=work.ComputeUnit.MAIN),),
        }
    )
    oc = {
        sc.OpId(0): {(16, 0, 0, False): (make_scost(20, (ResourceId.SUB,)),)},
        sc.OpId(1): {(16, 0, 0, False): (make_scost(20, (ResourceId.MAIN,)),)},
    }
    prog = Program(
        Variables(ops, seq, ten, met),
        Parameters((Shape((("Row", 64),)),), oc, {}, (200,), {0: 1, 1: 1}),
        (
            Precedence(0, 1, None, 0, ShiftScope.BOTH, rf_war=True),
            Capacity(1, 0, 1, (Demand(0, Span(0, (0,)), 1, Guard()),)),
            Capacity(0, 0, 1, (Demand(1, Span(1, (1,)), 1, Guard()),)),
        ),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(0.001),), 1, 1),
    )
    master = build_master(prog)
    assert not isinstance(master, csp.ProvenInfeasible | csp.ModelInvalid)
    ms = solve_master(master, 2.0)
    assert isinstance(ms, MasterSolved)
    assert ms.dual_z >= 40, f"expected rf_war LB >= 40 ticks, got {ms.dual_z}"
    res = csp.solve_benders(prog, budget=2.0)
    assert isinstance(res, csp.Optimal)
    assert res.solution.sequence.timings[0].period == 40


def test_hbm_to_dm_broadcast_fusion_elides_dm_fanout() -> None:
    """Law A19: HBM->DM load followed by Direct quantize + Tdma broadcast proposes elided Tdma."""
    mach = Machine()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    cap = mp.Symbol(symbol="Cap", size=128)
    rt = mp.Symbol(symbol="RowTile", size=64)
    g16 = mp.Symbol(symbol="G", size=16)
    k384 = mp.Symbol(symbol="K", size=384)
    hbm_t = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=one,
        element=mp.Pair(left=cap, right=mp.Pair(left=g16, right=k384)),
    )
    pad16 = mp.Padding(inner=mp.Broadcast(size=1), padding=16)
    dm_pad = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Pair(left=g16, right=pad16),
        element=mp.Pair(left=rt, right=k384),
    )
    sc_pad = sc.Scaled(
        data=sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=mp.Pair(left=g16, right=pad16),
            element=mp.Pair(left=rt, right=k384),
        ),
        scale=sc.Dm(
            scalar=mp.Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=mp.Pair(left=g16, right=pad16),
            element=mp.Pair(left=rt, right=mp.Stride(inner=k384, stride=128)),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    bc_sl = mp.Pair(left=mp.Broadcast(size=16), right=g16)
    sc_bc = opd.with_dm(sc_pad, bc_sl)
    assert isinstance(sc_bc, sc.Scaled)
    op_ld = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="t", off=0))),
        outs=(sc.ValId(1),),
    )
    op_q = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(1)),),
        outs=(sc.ValId(2),),
    )
    op_bc = sc.Op(
        id=sc.OpId(2),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    ir = sc.ScheduleIr(
        family="hbm_bcast_fusion",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(3),),
        values={
            sc.ValId(0): hbm_t,
            sc.ValId(1): dm_pad,
            sc.ValId(2): sc_pad,
            sc.ValId(3): sc_bc,
        },
        body=(op_ld, op_q, op_bc),
    )
    ve_it = work.Ve(
        "op:1",
        64 * 384,
        1,
        work.ComputeUnit.MAIN,
        False,
        dtype=mp.Scalar.BF16,
        slice_ops=64 * 384,
    )
    visa = VisaIr(function="hbm_bcast_fusion", chips=1, ops={sc.OpId(1): OpWork(items=(ve_it,))})
    ctx = opd.SpaceCtx(ir, visa, Shape((("Row", 128),)), mach)
    uses = {sc.ValId(1): [op_q], sc.ValId(2): [op_bc]}
    bf = bcast_fusion_map((op_ld, op_q, op_bc), uses, ctx)
    assert sc.OpId(0) in bf and sc.OpId(2) in bf
    assert any(lc.elided for lc in bf[sc.OpId(2)])
    assert any(
        isinstance(lc.out_layout, sc.Dm)
        and isinstance(lc.out_layout.slice, mp.Pair)
        and isinstance(lc.out_layout.slice.left, mp.Broadcast)
        for lc in bf[sc.OpId(0)]
    )
