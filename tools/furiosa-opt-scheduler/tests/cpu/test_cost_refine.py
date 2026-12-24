"""TDD suite for `OpId`-keyed `cost/`, `refine/`, and `ir.rl.schema.RawRlCommand.op_id`."""

from __future__ import annotations

import inspect
from dataclasses import replace

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.events import Event, EventGraph, Shape, expand
from furiosa_opt_scheduler.cost.floor import FloorScope, Resource, WorkTotals, floor
from furiosa_opt_scheduler.cost.timeline import (
    Convergence,
    Timeline,
    TimelineSpan,
    estimate,
    simulate,
)
from furiosa_opt_scheduler.ir import mapping, work
from furiosa_opt_scheduler.ir.rl import RlIr
from furiosa_opt_scheduler.ir.rl.loops import UnsupportedCommand
from furiosa_opt_scheduler.ir.rl.schema import RawRlCommand, RlSchema
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.trace import Span, Trace, TraceError, WindowSample, parse_trace
from furiosa_opt_scheduler.ir.visa.broadcast import RawBroadcastSpec, parse_broadcast
from furiosa_opt_scheduler.ir.visa.control import (
    Binary,
    BindingError,
    Const,
    Input,
    Launch,
    Read,
    Var,
)
from furiosa_opt_scheduler.ir.visa.control import Branch as VisaBranch
from furiosa_opt_scheduler.ir.visa.control import Loop as VisaLoop
from furiosa_opt_scheduler.ir.visa.control_eval import eval_body
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.refine.compare import CompareError, compare
from furiosa_opt_scheduler.refine.diagnose import ErrorCode, diagnose_trace
from furiosa_opt_scheduler.refine.diff import (
    BarrierExcess,
    CodeOverflow,
    DiffError,
    HbmExcess,
    TransferChange,
    diff_stages,
)
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.branch import compose_branch
from furiosa_opt_scheduler.search.program.law import ResourceId
from furiosa_opt_scheduler.search.program.price import item_engines, price_items

ONE = mapping.Broadcast(size=1)
CL2 = mapping.Broadcast(size=2)
SL8 = mapping.Broadcast(size=8)
BF16 = mapping.Scalar.BF16
FP8 = mapping.Scalar.F8E4M3


def make_dm(rows: int = 64, cols: int = 128, sl: int = 8) -> sc.Dm:
    """Builds a nameless DM tensor mapped over `(RowTile, Hidden)`."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="RowTile", size=rows),
        right=mapping.Symbol(symbol="Hidden", size=cols),
    )
    return sc.Dm(scalar=BF16, chip=ONE, cluster=CL2, slice=mapping.Broadcast(size=sl), element=el)


def make_hbm(rows: int = 256, cols: int = 128) -> sc.Hbm:
    """Builds a nameless HBM tensor mapped over `(Row, Hidden)`."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="Row", size=rows),
        right=mapping.Symbol(symbol="Hidden", size=cols),
    )
    return sc.Hbm(scalar=BF16, chip=ONE, element=el)


def single_op_schedule(
    op_kind: str = "Contract",
    method: mt.ExecMethod | None = None,
    *,
    in_hbm: bool = False,
    out_hbm: bool = False,
    dm_rows: int = 64,
    dm_cols: int = 128,
) -> sc.ScheduleIr:
    """Builds a single-op `ScheduleIr` with `op:0`."""
    in_ty: sc.ValueType = make_hbm() if in_hbm else make_dm(dm_rows, dm_cols)
    out_ty: sc.ValueType = make_hbm() if out_hbm else make_dm(dm_rows, dm_cols)
    meth = method if method is not None else mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sched = sc.ScheduleIr(
        family="test::single",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): in_ty, sc.ValId(1): out_ty},
        body=(
            sc.Op(
                id=sc.OpId(0),
                op=op_kind,
                method=meth,
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(1),),
            ),
        ),
    )
    assert isinstance(sched.check(), Ok)
    return sched


def make_fold_schedule(
    *,
    axis: str = "Row",
    tile: int | None = 64,
    layout_rows: int = 64,
    end_off: int = 0,
    outer_layers: bool = False,
) -> sc.ScheduleIr:
    """Builds a canonical `Fold` schedule (`op:0` TDMA load -> `op:1` DPE compute)."""
    dm_ty = make_dm(rows=layout_rows, cols=128)
    values: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): make_hbm(),
        sc.ValId(1): dm_ty,
        sc.ValId(2): dm_ty,
        sc.ValId(3): dm_ty,
        sc.ValId(4): dm_ty,
        sc.ValId(5): dm_ty,
    }
    inner_fold = sc.Fold(
        axis=axis,
        tile=tile,
        start=sc.Start(axis=axis),
        end=sc.End(axis=axis, off=end_off),
        var="t",
        carries=(
            sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(4), out=sc.ValId(5)),
        ),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="t"))),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Contract",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(4),),
            ),
        ),
    )
    if not outer_layers:
        sched = sc.ScheduleIr(
            family="test::fold",
            chips=1,
            inputs=(sc.ValId(0),),
            outputs=(sc.ValId(5),),
            values=values,
            body=(sc.Empty(out=sc.ValId(1)), inner_fold),
        )
        assert isinstance(sched.check(), Ok)
        return sched
    values[sc.ValId(6)] = dm_ty
    values[sc.ValId(7)] = dm_ty
    outer = sc.Fold(
        axis="Layer",
        tile=None,
        start=sc.Start(axis="Layer"),
        end=sc.End(axis="Layer"),
        var="l",
        carries=(
            sc.Carry(init=sc.ValId(1), param=sc.ValId(6), result=sc.ValId(5), out=sc.ValId(7)),
        ),
        body=(
            sc.Fold(
                axis=axis,
                tile=tile,
                start=sc.Start(axis=axis),
                end=sc.End(axis=axis, off=end_off),
                var="t",
                carries=(
                    sc.Carry(
                        init=sc.ValId(6), param=sc.ValId(2), result=sc.ValId(4), out=sc.ValId(5)
                    ),
                ),
                body=inner_fold.body,
            ),
        ),
    )
    sched = sc.ScheduleIr(
        family="test::layered",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(7),),
        values=values,
        body=(sc.Empty(out=sc.ValId(1)), outer),
    )
    assert isinstance(sched.check(), Ok)
    return sched


def test_raw_rl_command_op_id_extraction() -> None:
    """`RawRlCommand.op_id()` extracts innermost `op:{id}` from `scopes`/`scope`, else `None`."""
    nested = RawRlCommand(scopes=("layer/op:3", "block/op:17"))
    assert nested.op_id() == sc.OpId(17)
    single = RawRlCommand(scope="fn/op:42")
    assert single.op_id() == sc.OpId(42)
    invalid = RawRlCommand(scopes=("layer/op:abc",), scope="no_scope")
    assert invalid.op_id() is None


def test_floor_roofline_and_sram_capacity() -> None:
    """`cost.floor.floor` identifies HBM, DPE, VE, TE, LINK, and SRAM_CAPACITY bottlenecks."""
    machine = Machine()
    shape = Shape((("Row", 64),))
    sched = single_op_schedule(in_hbm=True, out_hbm=True)

    cases: tuple[tuple[work.Item, Resource], ...] = (
        (
            work.Hbm("op:0", 64 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
            Resource.HBM,
        ),
        (
            work.Dpe("op:0", 64 * 10**9, FP8, work.ComputeUnit.MAIN),
            Resource.DPE,
        ),
        (
            work.Ve("op:0", 10**9, 2, work.ComputeUnit.MAIN, dtype=BF16),
            Resource.VE,
        ),
        (
            work.Te("op:0", 10**9, 8, BF16),
            Resource.TE,
        ),
        (
            work.Link("op:0", 64 * 1024 * 1024, 4, work.LinkKind.PCIE),
            Resource.LINK,
        ),
    )
    for item, expected in cases:
        visa = VisaIr("fn", 1, {sc.OpId(0): OpWork(items=(item,))})
        fl = floor(sched, visa, shape, machine)
        assert fl.bottleneck is expected
        assert fl.scope is FloorScope.REALIZED
        assert fl.duration.microseconds > 0.0

    # Red-blue pebble SRAM capacity bound triggers when live DM + scratch exceeds chip DM.
    overflow_visa = VisaIr(
        "fn",
        1,
        {sc.OpId(0): OpWork(items=(), scratch=work.Memory(dm=machine.chip.dm + 32_000_000))},
    )
    sram_fl = floor(sched, overflow_visa, shape, machine)
    assert sram_fl.bottleneck is Resource.SRAM_CAPACITY
    expected_us = (32_000_000 / machine.chip.hbm.peak) * 1e6
    assert sram_fl.duration.microseconds >= expected_us


def test_floor_fold_scaling_branch_and_alpha_zero() -> None:
    """`cost.floor.floor` scales Fold trips, narrow rows, rescaled tiles, Branch; alpha=0."""
    assert "compiler" not in inspect.signature(floor).parameters
    machine = Machine()
    visa = VisaIr(
        "fn",
        1,
        {
            sc.OpId(0): OpWork(
                items=(
                    work.Hbm(
                        "op:0",
                        2_000_000,
                        256,
                        work.HbmDirection.READ,
                        work.Engine.TDMA,
                        axes=("RowTile", "Hidden"),
                    ),
                )
            ),
            sc.OpId(1): OpWork(
                items=(
                    work.Dpe(
                        "op:1",
                        2_000_000_000,
                        FP8,
                        work.ComputeUnit.MAIN,
                        axes=("RowTile", "Hidden"),
                    ),
                )
            ),
        },
    )

    # Outer untiled Fold: 5 layers vs single_period=True -> exact 5x ratio.
    layered = make_fold_schedule(tile=64, layout_rows=64, outer_layers=True)
    fl5 = floor(layered, visa, Shape((("Layer", 5), ("Row", 64))), machine)
    fl1 = floor(layered, visa, Shape((("Layer", 5), ("Row", 64))), machine, single_period=True)
    assert fl5.duration.microseconds == pytest.approx(5.0 * fl1.duration.microseconds, rel=1e-9)

    # Narrow-row scaling: Row=8 (1 narrow group of 8) vs Row=64 (8 groups) -> 1/8 ratio.
    fl_narrow = floor(layered, visa, Shape((("Layer", 1), ("Row", 8))), machine)
    fl_full = floor(layered, visa, Shape((("Layer", 1), ("Row", 64))), machine)
    assert fl_narrow.duration.microseconds == pytest.approx(
        fl_full.duration.microseconds / 8.0, rel=1e-9
    )

    base = make_fold_schedule(tile=64, layout_rows=64)
    fl_base = floor(base, visa, Shape((("Row", 128),)), machine)
    fl_wide = floor(
        make_fold_schedule(tile=128, layout_rows=64), visa, Shape((("Row", 128),)), machine
    )
    assert fl_wide.duration.microseconds == pytest.approx(fl_base.duration.microseconds, rel=1e-9)
    fl_half = floor(
        make_fold_schedule(tile=4, layout_rows=64), visa, Shape((("Row", 128),)), machine
    )
    assert fl_half.bottleneck is Resource.DPE
    assert fl_half.duration.microseconds == pytest.approx(
        2.0 * fl_base.duration.microseconds, rel=1e-9
    )
    hbm_only = VisaIr("hbm", 1, {sc.OpId(0): visa.ops[sc.OpId(0)]})
    fl_hbm_64 = floor(base, hbm_only, Shape((("Row", 128),)), machine)
    fl_hbm_32 = floor(
        make_fold_schedule(tile=32, layout_rows=64), hbm_only, Shape((("Row", 128),)), machine
    )
    assert fl_hbm_32.duration.microseconds == pytest.approx(
        fl_hbm_64.duration.microseconds, rel=1e-9
    )

    # Branch threshold selects then_body (ext <= 16) vs else_body (ext > 16).
    dm_ty = make_dm()
    branch_sched = sc.ScheduleIr(
        family="test::branch",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(3),),
        values={sc.ValId(0): dm_ty, sc.ValId(1): dm_ty, sc.ValId(2): dm_ty, sc.ValId(3): dm_ty},
        body=(
            sc.Branch(
                axis="Row",
                threshold=16,
                inputs=(sc.ValId(0),),
                merges=(sc.Merge(then_val=sc.ValId(1), else_val=sc.ValId(2), out=sc.ValId(3)),),
                then_body=(
                    sc.Op(
                        id=sc.OpId(0),
                        op="Transfer",
                        method=mt.TdmaMethod(),
                        args=(sc.Val(val=sc.ValId(0)),),
                        outs=(sc.ValId(1),),
                    ),
                ),
                else_body=(
                    sc.Op(
                        id=sc.OpId(1),
                        op="Contract",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(0)),),
                        outs=(sc.ValId(2),),
                    ),
                ),
            ),
        ),
    )
    assert isinstance(branch_sched.check(), Ok)
    fl_then = floor(branch_sched, visa, Shape((("Row", 8),)), machine)
    fl_else = floor(branch_sched, visa, Shape((("Row", 64),)), machine)
    assert fl_then.bottleneck is Resource.HBM
    assert fl_else.bottleneck is Resource.DPE

    # Machine monotonicity: halving HBM clock never lowers an HBM-bound floor.
    slower_hbm = replace(machine.chip.hbm, clock=machine.chip.hbm.clock * 0.5)
    slower_machine = replace(machine, chip=replace(machine.chip, hbm=slower_hbm))
    assert (
        floor(branch_sched, visa, Shape((("Row", 8),)), slower_machine).duration >= fl_then.duration
    )

    # WorkTotals monoid laws.
    a = WorkTotals(hbm=10.0, dpe=2.0, max_dpe=1.0, te=0.5, max_te=0.5)
    b = WorkTotals(hbm=5.0, dpe=3.0, max_dpe=2.5, te=1.5, max_te=1.0)
    assert (a + WorkTotals()) == a
    assert (a + b).hbm == 15.0 and (a + b).max_dpe == 2.5 and (a + b).te == 2.0


def test_timeline_five_engine_concurrency_and_war_aliases() -> None:
    """Independent engines overlap; `Op.aliases` enforces WAR ordering across engines."""
    machine = Machine()
    dm_ty = make_dm()
    values: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): dm_ty,
        sc.ValId(1): dm_ty,
        sc.ValId(2): dm_ty,
    }
    visa = VisaIr(
        "fn",
        1,
        {
            sc.OpId(0): OpWork(
                items=(work.Dpe("op:0", 2_000_000_000, FP8, work.ComputeUnit.MAIN),)
            ),
            sc.OpId(1): OpWork(
                items=(work.Hbm("op:1", 2_000_000, 256, work.HbmDirection.WRITE, work.Engine.TDMA),)
            ),
        },
    )

    # Without alias: op:0 (Main) and op:1 (Tdma) both read ValId(0) and run concurrently.
    concurrent = sc.ScheduleIr(
        family="test::conc",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1), sc.ValId(2)),
        values=values,
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Contract",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(1),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Transfer",
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(2),),
            ),
        ),
    )
    # With alias ((0, 0),): op:1 mutates ValId(0) in-place -> WAR waits for op:0 reader.
    aliased = concurrent.model_copy(
        update={
            "body": (
                concurrent.body[0],
                concurrent.body[1].model_copy(update={"aliases": ((0, 0),)}),
            )
        }
    )
    assert isinstance(concurrent.check(), Ok) and isinstance(aliased.check(), Ok)

    tl_conc = estimate(concurrent, Shape(()), machine, visa=visa, compiler=Compiler.ideal())
    tl_war = estimate(aliased, Shape(()), machine, visa=visa, compiler=Compiler.ideal())
    sp_c = {s.op_id: s for s in tl_conc.spans}
    sp_w = {s.op_id: s for s in tl_war.spans}
    assert sp_c[sc.OpId(0)].engine is work.Engine.MAIN
    assert sp_c[sc.OpId(1)].engine is work.Engine.TDMA
    assert sp_c[sc.OpId(1)].start == Interval.ZERO
    assert sp_w[sc.OpId(1)].start.lower >= sp_w[sc.OpId(0)].end.lower
    assert tl_war.total.midpoint > tl_conc.total.midpoint


def test_timeline_fold_conserves_work_and_matches_unrolled() -> None:
    """Exact `Fold` expansion matches explicit unroll, conserves work, and triggers contention."""
    machine = Machine()
    trips = 10
    folded_sched = make_fold_schedule(axis="Row", tile=64, layout_rows=64)
    visa = VisaIr(
        "fn",
        1,
        {
            sc.OpId(0): OpWork(
                items=(work.Hbm("op:0", 1_048_576, 256, work.HbmDirection.READ, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork(
                items=(work.Ve("op:1", 20_000_000, 2, work.ComputeUnit.MAIN, dtype=BF16),)
            ),
        },
    )
    eg_folded = expand(folded_sched, visa, Shape((("Row", trips * 64),)))
    assert len(eg_folded.events) == 2 * trips
    tl_folded = estimate(
        folded_sched, Shape((("Row", trips * 64),)), machine, visa=visa, compiler=Compiler.ideal()
    )
    assert tl_folded.convergence is Convergence.CONVERGED
    for eng in (work.Engine.TDMA, work.Engine.MAIN):
        eng_min = sum(
            duration(ev.item, MemoryContention.UNCONTENDED, machine).lower.microseconds
            for ev in eg_folded.events
            if ev.item.engine is eng
        )
        assert tl_folded.total.upper.microseconds >= eng_min - 1e-6

    # Build an explicit 10-iteration unrolled schedule with identical ops & dependencies.
    dm_ty = make_dm()
    u_vals: dict[sc.ValId, sc.ValueType] = {sc.ValId(0): make_hbm(), sc.ValId(1): dm_ty}
    u_body: list[sc.Stmt] = [sc.Empty(out=sc.ValId(1))]
    u_ops: dict[sc.OpId, OpWork] = {}
    carry_v = sc.ValId(1)
    next_v, next_o = 2, 0
    for _ in range(trips):
        ld_v, cp_v = sc.ValId(next_v), sc.ValId(next_v + 1)
        u_vals[ld_v], u_vals[cp_v] = dm_ty, dm_ty
        ld_o, cp_o = sc.OpId(next_o), sc.OpId(next_o + 1)
        u_ops[ld_o] = visa.ops[sc.OpId(0)]
        u_ops[cp_o] = visa.ops[sc.OpId(1)]
        u_body.append(
            sc.Op(
                id=ld_o,
                op="Transfer",
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(ld_v,),
            )
        )
        u_body.append(
            sc.Op(
                id=cp_o,
                op="Contract",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=carry_v), sc.Val(val=ld_v)),
                outs=(cp_v,),
            )
        )
        carry_v = cp_v
        next_v, next_o = next_v + 2, next_o + 2
    unrolled = sc.ScheduleIr(
        family="test::unrolled",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(carry_v,),
        values=u_vals,
        body=tuple(u_body),
    )
    assert isinstance(unrolled.check(), Ok)
    tl_unrolled = estimate(
        unrolled, Shape(()), machine, visa=VisaIr("fn", 1, u_ops), compiler=Compiler.ideal()
    )
    assert tl_folded.total.midpoint > tl_unrolled.total.midpoint

    s_vals: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): make_hbm(),
        sc.ValId(1): dm_ty,
        sc.ValId(2): dm_ty,
    }
    s_body: list[sc.Stmt] = [sc.Empty(out=sc.ValId(1)), sc.Empty(out=sc.ValId(2))]
    carry_s, buf_s, nv, no = sc.ValId(1), sc.ValId(2), 3, 0
    s_ops: dict[sc.OpId, OpWork] = {}
    for _ in range(trips):
        ld_v, cp_v = sc.ValId(nv), sc.ValId(nv + 1)
        s_vals[ld_v], s_vals[cp_v] = dm_ty, dm_ty
        ld_o, cp_o = sc.OpId(no), sc.OpId(no + 1)
        s_ops[ld_o], s_ops[cp_o] = visa.ops[sc.OpId(0)], visa.ops[sc.OpId(1)]
        s_body.append(
            sc.Op(
                id=ld_o,
                op="Transfer",
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), sc.Val(val=buf_s)),
                outs=(ld_v,),
                aliases=((1, 0),),
            )
        )
        s_body.append(
            sc.Op(
                id=cp_o,
                op="Contract",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=carry_s), sc.Val(val=ld_v)),
                outs=(cp_v,),
            )
        )
        carry_s, buf_s, nv, no = cp_v, ld_v, nv + 2, no + 2
    reused = sc.ScheduleIr(
        family="test::unrolled_reused",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(carry_s,),
        values=s_vals,
        body=tuple(s_body),
    )
    assert isinstance(reused.check(), Ok)
    tl_reused = estimate(
        reused, Shape(()), machine, visa=VisaIr("fn", 1, s_ops), compiler=Compiler.ideal()
    )
    assert tl_folded.total.midpoint.microseconds == pytest.approx(
        tl_reused.total.midpoint.microseconds, rel=1e-6
    )

    # HbmBus contention fixed-point: overlapping TDMA + PDMA increases TDMA duration vs solo TDMA.
    hbm_tdma = work.Hbm("op:0", 8_000_000, 256, work.HbmDirection.READ, work.Engine.TDMA)
    hbm_pdma = work.Hbm("op:1", 8_000_000, 256, work.HbmDirection.READ, work.Engine.PDMA)
    tl_solo = estimate(
        VisaIr("solo", 1, {sc.OpId(0): OpWork(items=(hbm_tdma,))}),
        Shape(()),
        machine,
        compiler=Compiler.ideal(),
    )
    tl_both = estimate(
        VisaIr(
            "both",
            1,
            {sc.OpId(0): OpWork(items=(hbm_tdma,)), sc.OpId(1): OpWork(items=(hbm_pdma,))},
        ),
        Shape(()),
        machine,
        compiler=Compiler.ideal(),
    )
    assert tl_both.convergence is Convergence.CONVERGED
    assert tl_both.total.midpoint > tl_solo.total.midpoint

    # Missing visa on ScheduleIr returns an empty Timeline cleanly (zero raise ValueError).
    tl_empty = estimate(folded_sched, Shape((("Row", 64),)), machine, compiler=Compiler.ideal())
    assert tl_empty.spans == () and tl_empty.total == Interval.ZERO


def test_refine_compare_joins_by_op_id_ranks_residuals_and_rejects_lost_hits() -> None:
    """`refine.compare` joins `Timeline` and `parse_trace` by `OpId`, ranking largest deltas."""
    # Large prefix offset (1000..1400 us) ensures midpoint-envelope avoids interval correlation.
    tl: Timeline[VisaIr] = Timeline(
        spans=(
            TimelineSpan(
                op_id=sc.OpId(0),
                engine=work.Engine.MAIN,
                start=Interval(Duration(1000.0), Duration(1400.0)),
                end=Interval(Duration(1010.0), Duration(1410.0)),
            ),
            TimelineSpan(
                op_id=sc.OpId(1),
                engine=work.Engine.TDMA,
                start=Interval(Duration(1010.0), Duration(1410.0)),
                end=Interval(Duration(1030.0), Duration(1430.0)),
            ),
        ),
        total=Interval(Duration(1030.0), Duration(1430.0)),
    )
    # 2 GHz clock -> 2000 cycles/us. op:0=12us (+2), op:1=55us (+35), unattributed=10us.
    tsv = "\n".join(
        (
            "kind=task\tcluster=0\tdur=154000\tlost_hits=0\tkernel=test_k",
            "kind=tu\tcluster=0\tbegin_cycle=0\tend_cycle=24000\tscope=op:0\tname=op0",
            "kind=dma\tcluster=0\tbegin_cycle=24000\tend_cycle=134000\tscope=layer/op:1\tname=op1",
            "kind=dma\tcluster=0\tbegin_cycle=134000\tend_cycle=154000\tname=unscoped",
        )
    )
    tr_res = parse_trace(tsv, clock_hz=2.0e9)
    assert isinstance(tr_res, Ok)
    cmp_res = compare(tl, tr_res.value)
    assert isinstance(cmp_res, Ok)
    cmp = cmp_res.value
    assert cmp.total_measured_us == pytest.approx(77.0)
    assert cmp.unattributed_us == pytest.approx(10.0)
    assert [r.op_id for r in cmp.ops] == [sc.OpId(1), sc.OpId(0)]
    assert cmp.ops[0].predicted_us == pytest.approx(20.0)
    assert cmp.ops[0].measured_us == pytest.approx(55.0)
    assert cmp.ops[0].delta_us == pytest.approx(35.0)
    assert cmp.ops[0].rel_error == pytest.approx(35.0 / 55.0)
    assert cmp.ops[1].predicted_us == pytest.approx(10.0)
    assert cmp.ops[1].delta_us == pytest.approx(2.0)

    # lost_hits > 0 is rejected at the parse_trace boundary.
    bad_tsv = "kind=task\tcluster=0\tdur=1000\tlost_hits=3\tkernel=test_k"
    bad_tr = parse_trace(bad_tsv)
    assert isinstance(bad_tr, Err) and isinstance(bad_tr.error, TraceError)

    # Invalid Trace metadata returns Err(CompareError) rather than raising.
    bad_trace = Trace("k", 0.0, Duration(1.0), (), (WindowSample(sc.OpId(0), Duration(1.0)),), 1)
    bad_cmp = compare(tl, bad_trace)
    assert isinstance(bad_cmp, Err) and isinstance(bad_cmp.error, CompareError)


def test_cost_invariants_carry_free_conservation_and_disjoint_cancellation() -> None:
    """Carry-free loops conserve work, extra edges never speed up, and compare detects cancel."""
    machine = Machine()
    dm_ty = make_dm()
    hbm_ty = make_hbm(rows=1024)
    sched = sc.ScheduleIr(
        family="test::carry_free",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(0),),
        values={sc.ValId(0): hbm_ty, sc.ValId(1): dm_ty, sc.ValId(2): dm_ty},
        body=(
            sc.Fold(
                axis="Row",
                tile=64,
                start=sc.Start(axis="Row"),
                end=sc.End(axis="Row"),
                var="t",
                carries=(),
                body=(
                    sc.Op(
                        id=sc.OpId(0),
                        op="Transfer",
                        method=mt.TdmaMethod(),
                        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="t"))),
                        outs=(sc.ValId(1),),
                    ),
                    sc.Op(
                        id=sc.OpId(1),
                        op="Contract",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(1)),),
                        outs=(sc.ValId(2),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        "fn",
        1,
        {
            sc.OpId(0): OpWork(
                items=(work.Hbm("op:0", 2_097_152, 256, work.HbmDirection.READ, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork(items=(work.Dpe("op:1", 268_435_456, FP8, work.ComputeUnit.MAIN),)),
        },
    )
    eg = expand(sched, visa, Shape((("Row", 1024),)), machine=machine)
    tl = estimate(sched, Shape((("Row", 1024),)), machine, visa=visa, compiler=Compiler.ideal())
    main_floor = sum(
        duration(ev.item, MemoryContention.UNCONTENDED, machine).lower.microseconds
        for ev in eg.events
        if ev.item.engine is work.Engine.MAIN
    )
    assert tl.total.upper.microseconds >= main_floor - 1e-6

    # Precedence monotonicity: adding a dependency edge never decreases uncontended makespan.
    ev0 = Event(sc.OpId(0), (), work.Ve("op:0", 50_000_000, 2, work.ComputeUnit.MAIN, dtype=BF16))
    ev1 = Event(sc.OpId(1), (), work.Ve("op:1", 50_000_000, 2, work.ComputeUnit.SUB, dtype=BF16))
    _, free_tot, _ = simulate(EventGraph((ev0, ev1), ()), machine, Interval.ZERO)
    _, dep_tot, _ = simulate(EventGraph((ev0, ev1), ((0, 1),)), machine, Interval.ZERO)
    assert dep_tot.midpoint >= free_tot.midpoint

    # Disjoint share identity & cancellation detection with Branch emitted-scope remapping.
    br_sched = sc.ScheduleIr(
        family="test::branch_scope",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(3),),
        values={sc.ValId(0): dm_ty, sc.ValId(1): dm_ty, sc.ValId(2): dm_ty, sc.ValId(3): dm_ty},
        body=(
            sc.Empty(out=sc.ValId(1)),
            sc.Branch(
                axis="Row",
                threshold=16,
                merges=(sc.Merge(then_val=sc.ValId(2), else_val=sc.ValId(2), out=sc.ValId(3)),),
                then_body=(
                    sc.Op(
                        id=sc.OpId(5),
                        op="Contract",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(0)),),
                        outs=(sc.ValId(2),),
                    ),
                ),
                else_body=(
                    sc.Op(
                        id=sc.OpId(9),
                        op="Contract",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(0)),),
                        outs=(sc.ValId(2),),
                    ),
                ),
            ),
        ),
    )
    iv10 = Interval(Duration(10.0), Duration(10.0))
    iv40 = Interval(Duration(40.0), Duration(40.0))
    br_tl: Timeline[sc.ScheduleIr] = Timeline(
        spans=(
            TimelineSpan(sc.OpId(5), work.Engine.MAIN, Interval.ZERO, iv10),
            TimelineSpan(sc.OpId(9), work.Engine.MAIN, iv10, iv40),
        ),
        total=iv40,
    )
    br_tsv = "\n".join(
        (
            "kind=task\tcluster=0\tdur=80000\tlost_hits=0\tkernel=k",
            "kind=main\tcluster=0\tbegin_cycle=0\tend_cycle=50000\tscope=op:0\tname=a",
            "kind=main\tcluster=0\tbegin_cycle=50000\tend_cycle=80000\tscope=op:1\tname=b",
        )
    )
    br_tr = parse_trace(br_tsv, clock_hz=2.0e9)
    assert isinstance(br_tr, Ok)
    br_cmp = compare(br_tl, br_tr.value, br_sched)
    assert isinstance(br_cmp, Ok)
    c = br_cmp.value
    assert sum(s.delta_us for s in c.shares) == pytest.approx(
        c.total_measured_us - c.total_predicted.midpoint.microseconds, abs=1e-9
    )
    assert c.l1_error_us == pytest.approx(30.0)
    assert c.cancellation_us == pytest.approx(30.0)

    sw = work.Switch("op:0", 4_194_304, 1, "Broadcast1", 1, 8_192, work.ComputeUnit.MAIN)
    dpe_only = work.Dpe("op:0", 1 << 32, FP8, work.ComputeUnit.MAIN)
    dpe_fused = replace(dpe_only, fetch=sw)
    d_sw = duration(sw, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    d_dpe = duration(dpe_only, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    d_fused = duration(dpe_fused, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    assert d_fused == pytest.approx(max(d_sw, d_dpe), rel=1e-9)
    assert d_fused < d_sw + d_dpe

    sub_it = work.Switch("op:0", 1_048_576, 1, "InterTranspose", 1, 2_048, work.ComputeUnit.SUB)
    sub_tb = work.Switch(
        "op:0", 1_048_576, 1, "TransposedBroadcast1", 32, 2_048, work.ComputeUnit.SUB
    )
    rngd = Compiler.rngd()
    assert duration(sub_it, MemoryContention.UNCONTENDED, machine, rngd) == duration(
        sub_it, MemoryContention.UNCONTENDED, machine, Compiler.ideal()
    )
    assert duration(
        sub_tb, MemoryContention.UNCONTENDED, machine, rngd
    ).midpoint.microseconds == pytest.approx(
        duration(
            sub_tb, MemoryContention.UNCONTENDED, machine, Compiler.ideal()
        ).midpoint.microseconds
        * rngd.sub_switch_scale
    )

    body = (
        Read(var=1, tensor=10, index=Const(0), limit=8),
        VisaBranch(
            test=Binary("Le", Var(1), Const(2)),
            yes=(work.Ve("op:0", 1_000, 1, work.ComputeUnit.MAIN, dtype=BF16),),
            no=(
                VisaLoop(
                    var=2,
                    begin=0,
                    end=8,
                    extent=Var(1),
                    body=(work.Hbm("op:0", 4_096, 256, work.HbmDirection.READ, work.Engine.TDMA),),
                ),
            ),
        ),
    )
    r_yes = eval_body(body, Launch((Input(10, (1,)),), digest="abc"), "abc")
    assert isinstance(r_yes, Ok) and len(r_yes.value) == 1
    assert isinstance(r_yes.value[0], work.Ve)
    r_no = eval_body(body, Launch((Input(10, (3,)),), digest="abc"), "abc")
    assert isinstance(r_no, Ok) and len(r_no.value) == 3
    r_bad = eval_body(body, Launch((Input(10, (9,)),), digest="abc"), "abc")
    assert isinstance(r_bad, Err) and isinstance(r_bad.error, BindingError)
    r_mis = eval_body(body, Launch((Input(10, (1,)),), digest="bad"), "abc")
    assert isinstance(r_mis, Err) and isinstance(r_mis.error, BindingError)


def test_refine_diff_detects_spill_barrier_transfer_overflow_and_returns_result() -> None:
    """`diff_stages` detects spill, barrier, transfer downgrade, PE overflow, and bad RLIR."""
    machine = Machine()
    dm_ty = make_dm()
    sched = sc.ScheduleIr(
        family="test::diff",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2), sc.ValId(3)),
        values={sc.ValId(0): dm_ty, sc.ValId(1): dm_ty, sc.ValId(2): dm_ty, sc.ValId(3): dm_ty},
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                method=mt.PdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(2),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Contract",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(1)),),
                outs=(sc.ValId(3),),
            ),
        ),
    )
    assert isinstance(sched.check(), Ok)

    pe = machine.chip.cluster.pe
    code_limit = pe.slices * pe.sram.dm
    rl_drifted = RlIr(
        schema=RlSchema.V2,
        function="test_fn",
        chips=1,
        graph=work.Graph(
            items=(
                work.Hbm("op:0", 4096, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Hbm("op:1", 8192, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            edges=(work.Edge("op:0", "op:1", "cluster_sync"),),
        ),
        pe_text=(1024, code_limit + 512),
        tasks=1,
    )
    res = diff_stages(sched, rl_drifted, machine)
    assert isinstance(res, Ok)
    drift = res.value
    assert drift.has_drift
    assert HbmExcess(sc.OpId(1), 8192) in drift.extra_hbm
    assert BarrierExcess(sc.OpId(1), "cluster_sync") in drift.extra_barriers
    assert TransferChange(sc.OpId(0), "Pdma", "Tdma") in drift.transfer_changes
    assert CodeOverflow(1, code_limit + 512, code_limit) in drift.overflow_pes

    # VisaIr -> RlIr exact delta check (extra HBM bytes on op:0, zero false barriers on data edge).
    visa = VisaIr(
        "test_fn",
        1,
        {
            sc.OpId(0): OpWork(
                items=(work.Hbm("op:0", 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork(items=()),
        },
    )
    rl_valid_edge = RlIr(
        schema=RlSchema.V2,
        function="test_fn",
        chips=1,
        graph=work.Graph(
            items=(work.Hbm("op:0", 3072, 256, work.HbmDirection.READ, work.Engine.TDMA),),
            edges=(work.Edge("op:0", "op:1", "data"),),
        ),
        pe_text=(1024,),
        tasks=1,
    )
    vres = diff_stages(visa, rl_valid_edge, machine)
    assert isinstance(vres, Ok)
    assert vres.value.extra_hbm == (HbmExcess(sc.OpId(0), 2048),)
    assert vres.value.extra_barriers == ()
    assert vres.value.overflow_pes == ()

    # Incomplete RLIR returns Err(DiffError) cleanly (zero raise ValueError).
    rl_bad = RlIr(
        schema=RlSchema.V2,
        function="test_fn",
        chips=1,
        graph=work.Graph(items=(), edges=()),
        pe_text=(),
        tasks=1,
        unsupported=(UnsupportedCommand("op:0", "main", "UnknownOp", "missing work", 10),),
    )
    bad_res = diff_stages(sched, rl_bad, machine)
    assert isinstance(bad_res, Err) and isinstance(bad_res.error, DiffError)


def test_branch_and_shift_cloned_ops_preserve_origin_in_cost() -> None:
    """`Branch`/`Shift`-cloned ops keep `Op.origin` and resolve non-zero spans on both arms."""
    machine = Machine()
    base = make_fold_schedule(axis="Row", tile=64, layout_rows=64)
    visa = VisaIr(
        "fn",
        1,
        {
            sc.OpId(0): OpWork(
                items=(work.Hbm("op:0", 524_288, 256, work.HbmDirection.READ, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork(
                items=(work.Ve("op:1", 10_000_000, 2, work.ComputeUnit.MAIN, dtype=BF16),)
            ),
        },
    )

    shifted_res = rw.apply(base, rw.Shift(axis="Row", shifts=((sc.OpId(0), 1),)), machine)
    assert isinstance(shifted_res, Ok)
    shifted = shifted_res.value
    cloned_ops = [op for op in collect_ops(shifted.body) if op.id not in visa.ops]
    assert cloned_ops and all(op.origin in visa.ops for op in cloned_ops)

    branched_res = compose_branch("Row", 64, base, shifted)
    assert isinstance(branched_res, Ok)
    branched = branched_res.value
    assert isinstance(branched.body[0], sc.Branch)
    else_ops = collect_ops(branched.body[0].else_body)
    assert else_ops and all(op.origin in visa.ops for op in else_ops)

    for rows in (64, 256):
        sh = Shape((("Row", rows),))
        eg = expand(branched, visa, sh, machine=machine)
        tl = estimate(branched, sh, machine, visa=visa, compiler=Compiler.ideal())
        fl = floor(branched, visa, sh, machine)
        assert len(eg.events) >= 2
        assert len(tl.spans) == len(eg.events)
        assert tl.total.midpoint.microseconds > 1.0
        assert fl.duration.microseconds > 0.1


def test_relayout_coalescing_and_insert_transfer_cost() -> None:
    """`Relayout` `32 B -> 256 B` drops timeline & floor cost; `InsertTransfer` gets items."""
    machine = Machine()
    row_sym = mapping.Symbol(symbol="RowTile", size=64)
    col_sym = mapping.Symbol(symbol="Hidden", size=4096)
    hbm_ty = sc.Hbm(
        scalar=BF16,
        chip=ONE,
        element=mapping.Pair(left=mapping.Symbol(symbol="RowCap", size=1024), right=col_sym),
    )
    dm_sub = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=mapping.Stride(inner=col_sym, stride=16),
        element=mapping.Pair(left=row_sym, right=mapping.Modulo(inner=col_sym, modulo=16)),
    )
    dm_coal = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=mapping.Pair(
            left=mapping.Stride(inner=col_sym, stride=128),
            right=mapping.Modulo(inner=row_sym, modulo=8),
        ),
        element=mapping.Pair(
            left=mapping.Stride(inner=row_sym, stride=8),
            right=mapping.Modulo(inner=col_sym, modulo=128),
        ),
    )
    sched = sc.ScheduleIr(
        family="test::coal_cost",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): hbm_ty, sc.ValId(1): dm_sub, sc.ValId(2): hbm_ty},
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
                outs=(sc.ValId(2),),
                aliases=((0, 0),),
            ),
        ),
    )
    visa = VisaIr(
        "fn",
        1,
        {
            sc.OpId(0): OpWork(
                items=(
                    work.Hbm(
                        "op:0",
                        1_048_576,
                        32,
                        work.HbmDirection.WRITE,
                        work.Engine.TDMA,
                        2,
                        8,
                        512,
                        2,
                    ),  # fmt: skip
                )
            )
        },
    )
    sh = Shape((("Row", 1),))
    tl_before = estimate(sched, sh, machine, visa=visa, compiler=Compiler.ideal())
    fl_before = floor(sched, visa, sh, machine)

    coal_res = rw.apply(sched, rw.Relayout(val=sc.ValId(1), layout=dm_coal), machine)
    assert isinstance(coal_res, Ok)
    tl_after = estimate(coal_res.value, sh, machine, visa=visa, compiler=Compiler.ideal())
    fl_after = floor(coal_res.value, visa, sh, machine)
    assert tl_before.total.upper.microseconds == pytest.approx(165.81, rel=1e-2)
    assert tl_after.total.upper.microseconds == pytest.approx(1.89, rel=1e-2)
    assert fl_after.duration.microseconds == pytest.approx(
        fl_before.duration.microseconds / 8.0, rel=1e-6
    )

    ins_res = rw.apply(
        sched,
        rw.InsertTransfer(
            producer=sc.ValId(1),
            consumers=(sc.OpId(0),),
            val=sc.ValId(3),
            layout=dm_coal,
            method=mt.SwitchMethod(
                tu=work.ComputeUnit.SUB, switch=mt.InterTranspose(slice1=32, slice0=8, time0=8)
            ),
        ),
        machine,
    )
    assert isinstance(ins_res, Ok)
    eg_ins = expand(ins_res.value, visa, sh, machine=machine)
    synth_events = [ev for ev in eg_ins.events if ev.op_id == sc.OpId(1)]
    assert len(synth_events) == 1
    assert isinstance(synth_events[0].item, work.Switch)
    assert synth_events[0].item.engine is work.Engine.SUB


def test_price_items_takes_parallel_per_engine_max() -> None:
    """`price_items` accumulates per `Engine` and returns parallel cross-engine `max`."""
    machine, compiler = Machine(), Compiler.ideal()
    it_main = work.Dpe("op:26", 4_294_967_296, BF16, work.ComputeUnit.MAIN)
    it_tdma = work.Hbm("op:26", 8_388_608, 256, work.HbmDirection.READ, work.Engine.TDMA)
    it_sub = work.Switch(
        "op:26", 2_097_152, 8, "Broadcast01", slice0=8, slice_bytes=4096, unit=work.ComputeUnit.SUB
    )
    d_main = duration(it_main, MemoryContention.UNCONTENDED, machine, compiler)
    d_tdma = duration(it_tdma, MemoryContention.UNCONTENDED, machine, compiler)
    d_sub = duration(it_sub, MemoryContention.UNCONTENDED, machine, compiler)

    got = price_items((it_main, it_tdma, it_sub), 1.0, 2, None, (machine, compiler))
    expected = d_main.max(d_tdma).max(d_sub) * 2
    serial = (d_main + d_tdma + d_sub) * 2
    assert got.lower.microseconds == pytest.approx(expected.lower.microseconds, rel=1e-9)
    assert got.upper.microseconds == pytest.approx(expected.upper.microseconds, rel=1e-9)
    assert got.midpoint < serial.midpoint


def test_broadcast1_dpe_ring_pricing_retains_slice1_and_slice0() -> None:
    """DPE-fed `Broadcast1` prices exact `(B/32) * slice1 * slice0` cycles across `(s1, s0)`."""
    machine = Machine()
    launch_lo = machine.chip.cluster.pe.tu.dpe.launch.interval.lower.microseconds

    p4_32 = parse_broadcast(
        RawBroadcastSpec.model_validate({"Dim1Broadcast": {"dim0_volume": 32, "dim1_volume": 4}})
    )
    assert (p4_32.label, p4_32.ring_size, p4_32.slice0, p4_32.slice1) == ("Broadcast1", 128, 32, 4)

    sw4_32 = work.Switch(
        "op:0", 4_194_304, 128, "Broadcast1", 32, 8_192, work.ComputeUnit.MAIN, slice1=4
    )
    sw2_32 = work.Switch(
        "op:0", 8_388_608, 64, "Broadcast1", 32, 16_384, work.ComputeUnit.MAIN, slice1=2
    )
    sw4_16 = work.Switch(
        "op:0", 4_194_304, 64, "Broadcast1", 16, 8_192, work.ComputeUnit.MAIN, slice1=4
    )
    base_dpe = work.Dpe("op:0", 1 << 20, FP8, work.ComputeUnit.MAIN)
    d4_32 = duration(replace(base_dpe, fetch=sw4_32), MemoryContention.UNCONTENDED, machine)
    d2_32 = duration(replace(base_dpe, fetch=sw2_32), MemoryContention.UNCONTENDED, machine)
    d4_16 = duration(replace(base_dpe, fetch=sw4_16), MemoryContention.UNCONTENDED, machine)

    assert d4_32 == d2_32
    assert d4_32.lower.microseconds - launch_lo == pytest.approx(32.768, rel=1e-6)
    assert d4_16.lower.microseconds - launch_lo == pytest.approx(16.384, rel=1e-6)


def test_dpe_holds_ve_exclusively_and_two_sub_barrier() -> None:
    """`Dpe` serializes `Sub` `Ve`, and two consecutive `Sub` ops gate following `Main`."""
    machine = Machine()
    dpe = work.Dpe("op:0", 6_400_000_000, FP8, work.ComputeUnit.MAIN)
    ve_sub = work.Ve("op:1", 10_000_000, 1, work.ComputeUnit.SUB, dtype=BF16)
    assert ResourceId.VE in item_engines((dpe,), None)
    assert ResourceId.SWITCH in item_engines(
        (work.Ve("op:2", 1_000_000, 1, work.ComputeUnit.MAIN, inter_slice=True, dtype=BF16),),
        None,
    )

    g_ve = EventGraph(
        events=(Event(sc.OpId(0), (), dpe), Event(sc.OpId(1), (), ve_sub)),
        edges=(),
    )
    spans, _, _ = simulate(g_ve, machine, Interval.ZERO)
    assert spans[1].start.midpoint >= spans[0].end.midpoint

    sw1 = work.Switch("op:1", 4_194_304, 8, "Broadcast1", 8, 8_192, work.ComputeUnit.SUB, slice1=2)
    sw2 = work.Switch("op:2", 16_384, 2, "Broadcast1", 2, 64, work.ComputeUnit.SUB, slice1=1)
    dpe2 = work.Dpe("op:3", 1_000_000_000, FP8, work.ComputeUnit.MAIN)
    g_sub = EventGraph(
        events=(
            Event(sc.OpId(0), (), dpe2),
            Event(sc.OpId(1), (), sw1),
            Event(sc.OpId(2), (), sw2),
            Event(sc.OpId(3), (), dpe2),
        ),
        edges=(),
    )
    sp2, _, _ = simulate(g_sub, machine, Interval.ZERO)
    assert sp2[3].start.midpoint >= sp2[1].end.midpoint


def test_diagnose_trace_conservation_and_lockstep_witness() -> None:
    """`diagnose_trace` conserves 100% of wall time and surfaces lock-step overlap witnesses."""
    tr = Trace(
        kernel="test",
        clock_hz=2.0e9,
        total=Duration(50.0),
        spans=(
            Span(sc.OpId(1), "main", "TuExec", 0, 0, 40_000, 40_000),
            Span(sc.OpId(2), "dma", "DMA", 0, 1_000, 39_980, 38_980),
            Span(sc.OpId(3), "sub", "StoTrf", 0, 40_000, 100_000, 60_000),
        ),
        windows=(),
        tasks=1,
    )
    diag = diagnose_trace(tr, floor_us=10.0)
    parts = diag.main_us + diag.sub_only_us + diag.dma_only_us + diag.sync_only_us + diag.idle_us
    assert parts == pytest.approx(diag.total_us, abs=1e-6)
    assert diag.main_us == pytest.approx(20.0)
    assert diag.sub_only_us == pytest.approx(30.0)
    assert any(d.code is ErrorCode.E04_EXPOSED_SUB for d in diag.diagnostics)
    assert any(w.victim_op == sc.OpId(1) and w.blocker_op == sc.OpId(2) for w in diag.witnesses)
