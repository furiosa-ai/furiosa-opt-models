"""RED-to-GREEN TDD tests for post-Contract `Shift`, TDMA HOL ordering, and `Broadcast1` pricing."""

from __future__ import annotations

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.program.law import Capacity, Precedence, ResourceId, ShiftScope
from furiosa_opt_scheduler.search.solver.derivation import validate_ranked_order
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.sequence import shift_caps


def make_dm(row_ax: str = "RowTile", rows: int = 64) -> sc.Dm:
    chip, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt, hid = mp.Symbol(symbol=row_ax, size=rows), mp.Symbol(symbol="Hidden", size=4096)
    return sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=chip,
        cluster=cl2,
        slice=mp.Stride(inner=hid, stride=16),
        element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=16)),
    )


def make_trf(row_ax: str = "RowTile", rows: int = 64) -> sc.Trf:
    chip, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt, hid = mp.Symbol(symbol=row_ax, size=rows), mp.Symbol(symbol="Hidden", size=4096)
    return sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=chip,
        cluster=cl2,
        slice=mp.Stride(inner=hid, stride=16),
        lane=mp.Modulo(inner=rt, modulo=8),
        element=mp.Pair(left=mp.Stride(inner=rt, stride=8), right=mp.Modulo(inner=hid, modulo=16)),
    )


def make_vrf(row_ax: str = "RowTile", rows: int = 64) -> sc.Vrf:
    chip, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt, hid = mp.Symbol(symbol=row_ax, size=rows), mp.Symbol(symbol="Hidden", size=4096)
    return sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=chip,
        cluster=cl2,
        slice=mp.Stride(inner=hid, stride=16),
        element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=128)),
    )


def make_hbm() -> sc.Hbm:
    chip = mp.Broadcast(size=1)
    rows, hid = mp.Symbol(symbol="Row", size=1024), mp.Symbol(symbol="Hidden", size=4096)
    return sc.Hbm(scalar=mp.Scalar.BF16, chip=chip, element=mp.Pair(left=rows, right=hid))


def test_shift_caps_unlocks_dm_contract_and_wraps_dm_capacity() -> None:
    """DM-producing `Contract` enters inner `shift_caps`, shifts cleanly, and wraps DM capacity."""
    mach = Machine()
    dm, trf, vrf, hbm = make_dm(), make_trf(), make_vrf(), make_hbm()
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="t", off=0))),
        outs=(sc.ValId(2),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    op2 = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(3))),
        outs=(sc.ValId(4),),
    )
    op3 = sc.Op(
        id=sc.OpId(3),
        op="Transfer",
        method=mt.ClusterSwapMethod(),
        args=(sc.Val(val=sc.ValId(4)),),
        outs=(sc.ValId(5),),
    )
    op4 = sc.Op(
        id=sc.OpId(4),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(
            sc.Val(val=sc.ValId(1)),
            sc.Idx(index=sc.Loop(var="t", off=0)),
            sc.Val(val=sc.ValId(5)),
        ),
        outs=(sc.ValId(6),),
        aliases=((0, 0),),
    )
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row", off=0),
        end=sc.End(axis="Row", off=0),
        carries=(
            sc.Carry(
                init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(6), out=sc.ValId(7)
            ),
        ),
        body=(op0, op1, op2, op3, op4),
    )
    ir = sc.ScheduleIr(
        family="pipe_contract",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(7),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): dm,
            sc.ValId(3): vrf,
            sc.ValId(4): dm,
            sc.ValId(5): dm,
            sc.ValId(6): hbm,
            sc.ValId(7): hbm,
        },
        body=(fold,),
    )
    dpe_it = work.Dpe("op:2", 64 * 4096 * 4096, mp.Scalar.BF16, work.ComputeUnit.MAIN, rows=64)
    visa = VisaIr(function="pipe_contract", chips=1, ops={sc.OpId(2): OpWork(items=(dpe_it,))})
    env = Envelope((AxisRange("Row", range(1024, 1025)),))

    caps = shift_caps(ir, visa, env)
    assert caps[sc.OpId(0)] >= 1
    assert caps[sc.OpId(1)] >= 1
    assert caps[sc.OpId(2)] == 1
    assert caps[sc.OpId(4)] == 0

    shifted = rw.apply(
        ir,
        rw.Shift("Row", ((sc.OpId(0), 1), (sc.OpId(1), 1), (sc.OpId(2), 1))),
        mach,
    )
    assert isinstance(shifted, Ok)
    assert isinstance(shifted.value.check(), Ok)

    prog = build_program(ir, visa, env, mach)
    dm_caps = [
        c for c in prog.constraints if isinstance(c, Capacity) and c.resource == int(ResourceId.DM)
    ]
    op2_dems = [d for c in dm_caps for d in c.demands if d.owner == 2 and d.span.ends != (2,)]
    assert op2_dems and all(d.span.wrap for d in op2_dems)
    assert trf is not None


def test_validate_ranked_order_enforces_rf_ssa_without_heuristic_reordering() -> None:
    """`validate_ranked_order` accepts legal RF ranks and rejects SSA inversions directly."""
    dm, trf = make_dm(), make_trf()
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(2),),
    )
    op2 = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(2))),
        outs=(sc.ValId(3),),
    )
    ir = sc.ScheduleIr(
        family="rf_prio",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(3),),
        values={sc.ValId(0): dm, sc.ValId(1): trf, sc.ValId(2): trf, sc.ValId(3): dm},
        body=(op0, op1, op2),
    )
    assert validate_ranked_order(ir.body, (sc.OpId(0), sc.OpId(1), sc.OpId(2))) is None
    assert validate_ranked_order(ir.body, (sc.OpId(1), sc.OpId(0), sc.OpId(2))) is None
    assert validate_ranked_order(ir.body, (sc.OpId(2), sc.OpId(0), sc.OpId(1))) is not None


def test_fold_epilogue_and_future_prefetch_obey_witnessed_rank_order() -> None:
    """Witnessed rank preserves epilogue DMA ahead of future-fold TDMA prefetch."""
    dm, hbm = make_dm(), make_hbm()
    fold1 = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row", off=0),
        end=sc.End(axis="Row", off=0),
        carries=(
            sc.Carry(
                init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(1), out=sc.ValId(2)
            ),
        ),
        body=(),
    )
    wt_future = sc.Op(
        id=sc.OpId(10),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(3)),),
        outs=(sc.ValId(4),),
    )
    ep_swap = sc.Op(
        id=sc.OpId(11),
        op="Transfer",
        method=mt.ClusterSwapMethod(),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(5),),
        origin=sc.OpId(1),
    )
    ep_store = sc.Op(
        id=sc.OpId(12),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(5)),),
        outs=(sc.ValId(6),),
        origin=sc.OpId(2),
    )
    fold2_op = sc.Op(
        id=sc.OpId(13),
        op="Add",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(6)), sc.Val(val=sc.ValId(4))),
        outs=(sc.ValId(7),),
    )
    fold2 = sc.Fold(
        axis="Row",
        tile=64,
        var="u",
        start=sc.Start(axis="Row", off=0),
        end=sc.End(axis="Row", off=0),
        body=(fold2_op,),
    )
    ir = sc.ScheduleIr(
        family="hol_order",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(3)),
        outputs=(sc.ValId(7),),
        values={
            sc.ValId(0): dm,
            sc.ValId(1): dm,
            sc.ValId(2): dm,
            sc.ValId(3): hbm,
            sc.ValId(4): dm,
            sc.ValId(5): dm,
            sc.ValId(6): dm,
            sc.ValId(7): dm,
        },
        body=(fold1, ep_swap, ep_store, wt_future, fold2),
    )
    target = (sc.OpId(11), sc.OpId(12), sc.OpId(10))
    assert validate_ranked_order(ir.body, target) is None
    assert validate_ranked_order(ir.body, (sc.OpId(12), sc.OpId(11), sc.OpId(10))) is not None


def test_switch_broadcast1_to_trf_scales_by_slice1_factor() -> None:
    """`Broadcast1(slice1, slice0>1)` switch duration accounts for `slice1` broadcast copies."""
    mach, comp = Machine(), Compiler.rngd()
    qkv = work.Switch(
        "op:11",
        4 * 1024 * 1024,
        256,
        "Broadcast1",
        slice0=32,
        slice_bytes=2048,
        unit=work.ComputeUnit.SUB,
        slice1=8,
    )
    down = work.Switch(
        "op:56",
        12 * 1024 * 1024,
        64,
        "Broadcast1",
        slice0=16,
        slice_bytes=6144,
        unit=work.ComputeUnit.SUB,
        slice1=4,
    )
    d_qkv = duration(qkv, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    d_down = duration(down, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    assert 14.0 <= d_qkv <= 21.0, f"Broadcast1(8,32) expected ~17.5 us, got {d_qkv:.2f} us"
    assert 11.0 <= d_down <= 16.0, f"Broadcast1(4,16) expected ~13.4 us, got {d_down:.2f} us"


def test_two_stage_shift_assigns_cap2_to_pre_contract_stage_and_replays() -> None:
    """Folds with `>= 3` trips expose `cap=2` on pre-Contract Stage A and `cap=1` on Contract."""
    mach = Machine()
    dm, vrf, hbm = make_dm(), make_vrf(), make_hbm()
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="t", off=0))),
        outs=(sc.ValId(2),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    op2 = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(3))),
        outs=(sc.ValId(4),),
    )
    op3 = sc.Op(
        id=sc.OpId(3),
        op="Transfer",
        method=mt.ClusterSwapMethod(),
        args=(sc.Val(val=sc.ValId(4)),),
        outs=(sc.ValId(5),),
    )
    op4 = sc.Op(
        id=sc.OpId(4),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(
            sc.Val(val=sc.ValId(1)),
            sc.Idx(index=sc.Loop(var="t", off=0)),
            sc.Val(val=sc.ValId(5)),
        ),
        outs=(sc.ValId(6),),
        aliases=((0, 0),),
    )
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row", off=0),
        end=sc.End(axis="Row", off=0),
        carries=(
            sc.Carry(
                init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(6), out=sc.ValId(7)
            ),
        ),
        body=(op0, op1, op2, op3, op4),
    )
    ir = sc.ScheduleIr(
        family="pipe2",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(7),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): dm,
            sc.ValId(3): vrf,
            sc.ValId(4): dm,
            sc.ValId(5): dm,
            sc.ValId(6): hbm,
            sc.ValId(7): hbm,
        },
        body=(fold,),
    )
    dpe_it = work.Dpe("op:2", 64 * 4096 * 4096, mp.Scalar.BF16, work.ComputeUnit.MAIN, rows=64)
    visa = VisaIr(function="pipe2", chips=1, ops={sc.OpId(2): OpWork(items=(dpe_it,))})
    env = Envelope((AxisRange("Row", range(1024, 1025)),))

    caps = shift_caps(ir, visa, env)
    assert caps[sc.OpId(0)] == 2
    assert caps[sc.OpId(1)] == 1
    assert caps[sc.OpId(2)] == 1
    assert caps[sc.OpId(3)] == 0
    assert caps[sc.OpId(4)] == 0

    s1 = rw.apply(ir, rw.Shift("Row", ((sc.OpId(0), 1), (sc.OpId(1), 1), (sc.OpId(2), 1))), mach)
    assert isinstance(s1, Ok)
    s2 = rw.apply(s1.value, rw.Shift("Row", ((sc.OpId(0), 1),)), mach)
    assert isinstance(s2, Ok)
    assert isinstance(s2.value.check(), Ok)


def test_rf_carry_war_marks_trf_to_contract_precedence() -> None:
    """`build_program` marks `Trf -> Contract` edges with `rf_war=True` for in-place RF WAR."""
    mach = Machine()
    dm, trf, hbm = make_dm(), make_trf(), make_hbm()
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="t", off=0))),
        outs=(sc.ValId(2),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    op2 = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(3)), sc.Val(val=sc.ValId(2))),
        outs=(sc.ValId(4),),
    )
    op3 = sc.Op(
        id=sc.OpId(3),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(
            sc.Val(val=sc.ValId(1)),
            sc.Idx(index=sc.Loop(var="t", off=0)),
            sc.Val(val=sc.ValId(4)),
        ),
        outs=(sc.ValId(5),),
        aliases=((0, 0),),
    )
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row", off=0),
        end=sc.End(axis="Row", off=0),
        carries=(
            sc.Carry(
                init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(5), out=sc.ValId(6)
            ),
        ),
        body=(op0, op1, op2, op3),
    )
    ir = sc.ScheduleIr(
        family="rf_war_test",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(6),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): dm,
            sc.ValId(3): trf,
            sc.ValId(4): dm,
            sc.ValId(5): hbm,
            sc.ValId(6): hbm,
        },
        body=(fold,),
    )
    dpe_it = work.Dpe("op:2", 64 * 4096 * 4096, mp.Scalar.BF16, work.ComputeUnit.MAIN, rows=64)
    visa = VisaIr(function="rf_war_test", chips=1, ops={sc.OpId(2): OpWork(items=(dpe_it,))})
    env = Envelope((AxisRange("Row", range(1024, 1025)),))
    prog = build_program(ir, visa, env, mach)
    precs = [
        c
        for c in prog.constraints
        if getattr(c, "producer", None) == 1 and getattr(c, "consumer", None) == 2
    ]
    assert precs and getattr(precs[0], "rf_war", False) is False
    assert getattr(precs[0], "dm_war", False) is True
    assert isinstance(precs[0], Precedence)
    assert precs[0].scope is ShiftScope.BOTH

    big_trf = make_trf(rows=1024)
    assert 2 * big_trf.slice_size() >= mach.chip.cluster.pe.sram.trf
    big_ir = ir.model_copy(update={"values": {**ir.values, sc.ValId(3): big_trf}})
    big_prog = build_program(big_ir, visa, env, mach)
    big_precs = [
        c
        for c in big_prog.constraints
        if getattr(c, "producer", None) == 1 and getattr(c, "consumer", None) == 2
    ]
    assert big_precs and getattr(big_precs[0], "rf_war", False) is True
