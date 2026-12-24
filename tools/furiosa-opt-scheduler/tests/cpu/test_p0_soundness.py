"""TDD regression tests for cross-model P0 soundness fixes and EXP6 generic unlocks."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.cost.events import Shape, expand
from furiosa_opt_scheduler.cost.floor import floor
from furiosa_opt_scheduler.cost.timeline import estimate
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.mapping import (
    Broadcast,
    Modulo,
    Padding,
    Pair,
    Scalar,
    Stride,
    Symbol,
)
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.ir import (
    AxisParam,
    Carry,
    Dm,
    End,
    Fold,
    Hbm,
    Idx,
    Loop,
    Op,
    OpId,
    OpName,
    Scaled,
    ScaleFormat,
    ScheduleIr,
    Start,
    TensorParam,
    Trf,
    Val,
    ValId,
    ValueType,
    Vrf,
)
from furiosa_opt_scheduler.ir.schedule.method import (
    Broadcast1,
    DirectMethod,
    SwitchMethod,
    TdmaMethod,
)
from furiosa_opt_scheduler.ir.schedule.rewrite.axis_sem import chunk_map
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, Memory
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.certificate import (
    Bounded,
    Certificate,
    LeafProof,
    Optimal,
    RegionSolved,
    RegretBound,
)
from furiosa_opt_scheduler.search.certify import certify
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program import (
    Capacity,
    Demand,
    Guard,
    MethodSol,
    ObjectiveMetric,
    Precedence,
    SequenceSol,
    ShapeTiming,
    ShiftScope,
    Solution,
    Span,
    TensorSol,
)
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.program.constraints import CapContext, build_capacities
from furiosa_opt_scheduler.search.program.law import ResourceId
from furiosa_opt_scheduler.search.program.model import (
    BuildConfig,
    EdgeDomain,
    EdgeId,
    MethodVars,
    Objective,
    Parameters,
    Program,
    SequenceVars,
    ShapeCost,
    TensorVars,
    Variables,
)
from furiosa_opt_scheduler.search.program.price import TilePriceCtx, physical_floor, price_op
from furiosa_opt_scheduler.search.solver.nest import solve_region
from furiosa_opt_scheduler.search.space.operand import find_scale_pairs
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.route_match import factorized_route
from furiosa_opt_scheduler.search.space.sequence import shift_caps
from furiosa_opt_scheduler.search.space.tensor import (
    LayoutChoice,
    TransferKind,
    TransferPlan,
    all_tensor_choices,
    slice_factor_choices,
    tensor_choices,
)


def dummy_layout() -> LayoutChoice:
    one = Broadcast(size=1)
    vt: ValueType = Dm(
        scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=Symbol(symbol="A")
    )
    return LayoutChoice({}, vt)


def dummy_plan() -> TransferPlan:
    return TransferPlan(TransferKind.DMA_COPY, None, ())


def ticks_cost(
    dur: int,
    engines: frozenset[ResourceId] = frozenset(),
    output: Memory | None = None,
) -> ShapeCost:
    d = Duration.from_ticks(dur)
    return ShapeCost(Interval(d, d), output or Memory(), Memory(), engines)


def test_p0_2_wrapped_edge_overflow_rejected() -> None:
    """Wrapped edge ending past period (end[p]=9, dur=3, P=10, c=[3,4)) must be rejected."""
    lc = (dummy_layout(),)
    mc = (DirectMethod(tu=ComputeUnit.MAIN),)
    ed = EdgeDomain(
        EdgeId(0),
        OpId(0),
        OpId(1),
        ValId(0),
        {(0, 0): (dummy_plan(),)},
        distance=1,
        scope=ShiftScope.NONE,
    )
    vars_p = Variables(
        (OpId(0), OpId(1)),
        SequenceVars({}, frozenset(), {OpId(0): 0, OpId(1): 0}, {OpId(0): None, OpId(1): None}),
        TensorVars({OpId(0): lc, OpId(1): lc}, (ed,)),
        MethodVars({OpId(0): mc, OpId(1): mc}),
    )
    params = Parameters(
        (Shape((("A", 8),)),),
        {
            OpId(0): {(0, 0, 0, False): (ticks_cost(9),)},
            OpId(1): {(0, 0, 0, False): (ticks_cost(1),)},
        },
        {EdgeId(0): {(0, 0, 0, 0): (ticks_cost(3, frozenset({ResourceId.TDMA})),)}},
        (10,),
        {int(ResourceId.TDMA): 1},
    )
    prog = Program(
        vars_p,
        params,
        (
            Precedence(0, 1, 0, 1, ShiftScope.NONE),
            Capacity(int(ResourceId.TDMA), 0, 1, (), False),
        ),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(10),)),
    )
    sol = Solution(
        SequenceSol(
            {},
            {0: False, 1: False},
            {0: 0, 1: 0},
            (ShapeTiming(0, 10, {0: 0, 1: 3}, {0: 9, 1: 4}, {0: 9}),),
            ranks={(): (0, 1)},
            edge_ranks={0: 1},
            edge_shifts={0: 0},
        ),
        TensorSol({0: 0, 1: 0}, {0: 0}),
        MethodSol({0: 0, 1: 0}),
    )
    res = check_solution(prog, sol)
    assert isinstance(res, Err)
    assert any(v.rule == "EdgeTiming" for v in res.error.items)


def test_p0_2_edge_engine_collision_rejected() -> None:
    """Edge transfer colliding on exclusive TDMA engine with op:2 over [2,5) must be rejected."""
    lc = (dummy_layout(),)
    mc = (DirectMethod(tu=ComputeUnit.MAIN),)
    ed = EdgeDomain(
        EdgeId(0),
        OpId(0),
        OpId(1),
        ValId(0),
        {(0, 0): (dummy_plan(),)},
        distance=0,
        scope=ShiftScope.NONE,
    )
    vars_p = Variables(
        (OpId(0), OpId(1), OpId(2)),
        SequenceVars(
            {},
            frozenset(),
            {OpId(0): 0, OpId(1): 0, OpId(2): 0},
            {OpId(0): None, OpId(1): None, OpId(2): None},
        ),
        TensorVars({OpId(0): lc, OpId(1): lc, OpId(2): lc}, (ed,)),
        MethodVars({OpId(0): mc, OpId(1): mc, OpId(2): mc}),
    )
    params = Parameters(
        (Shape((("A", 8),)),),
        {
            OpId(0): {(0, 0, 0, False): (ticks_cost(2),)},
            OpId(1): {(0, 0, 0, False): (ticks_cost(1),)},
            OpId(2): {(0, 0, 0, False): (ticks_cost(3, frozenset({ResourceId.TDMA})),)},
        },
        {EdgeId(0): {(0, 0, 0, 0): (ticks_cost(3, frozenset({ResourceId.TDMA})),)}},
        (10,),
        {int(ResourceId.TDMA): 1},
    )
    prog = Program(
        vars_p,
        params,
        (
            Precedence(0, 1, 0, 0, ShiftScope.NONE),
            Capacity(
                int(ResourceId.TDMA),
                0,
                1,
                (Demand(2, Span(2, (2,)), 1, Guard()),),
                False,
            ),
        ),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(10),)),
    )
    sol = Solution(
        SequenceSol(
            {},
            {0: False, 1: False, 2: False},
            {0: 0, 1: 0, 2: 0},
            (ShapeTiming(0, 10, {0: 0, 1: 5, 2: 2}, {0: 2, 1: 6, 2: 5}, {0: 2}),),
            ranks={(): (0, 2, 1)},
            edge_ranks={0: 1},
            edge_shifts={0: 0},
        ),
        TensorSol({0: 0, 1: 0, 2: 0}, {0: 0}),
        MethodSol({0: 0, 1: 0, 2: 0}),
    )
    res = check_solution(prog, sol)
    assert isinstance(res, Err)
    assert any(v.rule in ("Capacity", "Rank") for v in res.error.items)


def test_p0_2_edge_only_memory_pool_in_capacities() -> None:
    """Memory pool used only by edges (no base op demands) must still emit a memory Capacity."""
    lc = (dummy_layout(),)
    mc = (DirectMethod(tu=ComputeUnit.MAIN),)
    ed = EdgeDomain(
        EdgeId(0),
        OpId(0),
        OpId(1),
        ValId(0),
        {(0, 0): (dummy_plan(),)},
        distance=0,
        scope=ShiftScope.NONE,
    )
    vars_p = Variables(
        (OpId(0), OpId(1)),
        SequenceVars({}, frozenset(), {OpId(0): 0, OpId(1): 0}, {OpId(0): None, OpId(1): None}),
        TensorVars({OpId(0): lc, OpId(1): lc}, (ed,)),
        MethodVars({OpId(0): mc, OpId(1): mc}),
    )
    params = Parameters(
        (Shape((("A", 8),)),),
        {
            OpId(0): {(0, 0, 0, False): (ticks_cost(1),)},
            OpId(1): {(0, 0, 0, False): (ticks_cost(1),)},
        },
        {EdgeId(0): {(0, 0, 0, 0): (ticks_cost(1, output=Memory(trf=4096)),)}},
        (10,),
        {int(ResourceId.TRF): 65536},
    )
    caps = build_capacities(vars_p, params, CapContext({}, Memory(), Machine(), Compiler.ideal()))
    trf_caps = [c for c in caps if c.resource == int(ResourceId.TRF)]
    assert len(trf_caps) == 1
    assert trf_caps[0].enforce_zero_duration is True


def test_p0_2_two_edges_same_op_pair_both_checked() -> None:
    """Two value-keyed edges between the same (u, w) op pair must both be checked independently."""
    lc = (dummy_layout(),)
    mc = (DirectMethod(tu=ComputeUnit.MAIN),)
    ed0 = EdgeDomain(
        EdgeId(0),
        OpId(0),
        OpId(1),
        ValId(0),
        {(0, 0): (dummy_plan(),)},
        distance=0,
        scope=ShiftScope.NONE,
    )
    ed1 = EdgeDomain(
        EdgeId(1),
        OpId(0),
        OpId(1),
        ValId(1),
        {(0, 0): (dummy_plan(),)},
        distance=0,
        scope=ShiftScope.NONE,
    )
    vars_p = Variables(
        (OpId(0), OpId(1)),
        SequenceVars({}, frozenset(), {OpId(0): 0, OpId(1): 0}, {OpId(0): None, OpId(1): None}),
        TensorVars({OpId(0): lc, OpId(1): lc}, (ed0, ed1)),
        MethodVars({OpId(0): mc, OpId(1): mc}),
    )
    params = Parameters(
        (Shape((("A", 8),)),),
        {
            OpId(0): {(0, 0, 0, False): (ticks_cost(1),)},
            OpId(1): {(0, 0, 0, False): (ticks_cost(1),)},
        },
        {
            EdgeId(0): {(0, 0, 0, 0): (ticks_cost(8),)},
            EdgeId(1): {(0, 0, 0, 0): (ticks_cost(1),)},
        },
        (10,),
        {},
    )
    prog = Program(
        vars_p,
        params,
        (Precedence(0, 1, 1, 0, ShiftScope.NONE),),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(10),)),
    )
    sol = Solution(
        SequenceSol(
            {},
            {0: False, 1: False},
            {0: 0, 1: 0},
            (ShapeTiming(0, 10, {0: 0, 1: 3}, {0: 1, 1: 4}, {0: 1, 1: 1}),),
            ranks={(): (0, 1)},
            edge_ranks={0: 1, 1: 2},
            edge_shifts={0: 0, 1: 0},
        ),
        TensorSol({0: 0, 1: 0}, {0: 0, 1: 0}),
        MethodSol({0: 0, 1: 0}),
    )
    res = check_solution(prog, sol)
    assert isinstance(res, Err)
    assert any(v.rule == "EdgePrecedence" for v in res.error.items)


def test_p0_3_elided_transfer_propagates_consumer_liveness() -> None:
    """`P -> elided Transfer -> C` must extend P's DM live span through C."""
    one = Broadcast(size=1)
    dm = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Symbol(symbol="A", size=128),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(3),),
        values={ValId(0): dm, ValId(1): dm, ValId(2): dm, ValId(3): dm},
        body=(
            Op(
                id=OpId(0),
                op=OpName.ADD,
                params=(),
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)), Val(val=ValId(0))),
                outs=(ValId(1),),
            ),
            Op(
                id=OpId(1),
                op=OpName.TRANSFER,
                params=(TensorParam(tensor=dm),),
                method=TdmaMethod(),
                args=(Val(val=ValId(1)),),
                outs=(ValId(2),),
            ),
            Op(
                id=OpId(2),
                op=OpName.ADD,
                params=(),
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(2)), Val(val=ValId(0))),
                outs=(ValId(3),),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Ve("op:0", 16384, 2, ComputeUnit.MAIN),)),
            OpId(1): OpWork((work.Sram("op:1", 16384, 2, True, 64),)),
            OpId(2): OpWork((work.Ve("op:2", 16384, 2, ComputeUnit.MAIN),)),
        },
    )
    env = Envelope((AxisRange("A", range(128, 129)),))
    prog = build_program(sched, visa, env, Machine(), BuildConfig(compiler=Compiler.ideal()))
    dm_cap = next(
        c for c in prog.constraints if isinstance(c, Capacity) and c.resource == int(ResourceId.DM)
    )
    p_ends = {end for d in dm_cap.demands if d.owner == 0 for end in d.span.ends}
    assert 2 in p_ends


def test_p0_3_relayout_source_preserves_idx_when_unsliced() -> None:
    """`Relayout(source=...)` preserves `Idx` on copy-chain views and rejects unrelated inputs."""
    one = Broadcast(size=1)
    hbm_big = Hbm(
        scalar=Scalar.F32,
        chip=one,
        element=Symbol(symbol="Mid", size=12288),
    )
    vrf_chunk = Vrf(
        scalar=Scalar.F32,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Symbol(symbol="Mid4096", size=64),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0), ValId(9)),
        outputs=(),
        values={ValId(0): hbm_big, ValId(1): hbm_big, ValId(2): vrf_chunk, ValId(9): hbm_big},
        body=(
            Op(
                id=OpId(1),
                op=OpName.TRANSFER,
                params=(TensorParam(tensor=hbm_big),),
                method=TdmaMethod(),
                args=(Val(val=ValId(0)),),
                outs=(ValId(1),),
            ),
            Fold(
                axis="Mid",
                tile=4096,
                start=Start(axis="Mid"),
                end=End(axis="Mid"),
                var="k",
                body=(
                    Op(
                        id=OpId(0),
                        op=OpName.TRANSFER,
                        params=(TensorParam(tensor=vrf_chunk),),
                        method=DirectMethod(tu=ComputeUnit.SUB),
                        args=(Val(val=ValId(0)), Idx(index=Loop(var="k"))),
                        outs=(ValId(2),),
                    ),
                ),
            ),
        ),
    )
    res = rw.apply(sched, rw.Relayout(ValId(2), vrf_chunk, source=ValId(1)), Machine())
    assert isinstance(res, Ok)
    op0 = next(o for o in collect_ops(res.value.body) if o.id == OpId(0))
    assert op0.args == (Val(val=ValId(1)), Idx(index=Loop(var="k")))
    bad = rw.apply(sched, rw.Relayout(ValId(2), vrf_chunk, source=ValId(9)), Machine())
    assert isinstance(bad, Err) and bad.error.rule == "Relayout"


def test_p0_3_carry_used_scale_rejected_by_find_scale_pairs() -> None:
    """A scale value read by a `Fold` carry must not be selected by `find_scale_pairs`."""
    one = Broadcast(size=1)
    cl2 = Broadcast(size=2)
    sl32 = Broadcast(size=32)
    r64 = Symbol(symbol="R", size=64)
    k128 = Symbol(symbol="K", size=128)
    act_t = Scaled(
        data=Trf(
            scalar=Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=sl32,
            lane=Broadcast(size=8),
            element=Pair(left=Broadcast(size=8), right=k128),
        ),
        scale=Vrf(scalar=Scalar.F32, chip=one, cluster=cl2, slice=sl32, element=r64),
        format=ScaleFormat.FP8_BLOCK,
    )
    wt_t = Scaled(
        data=Dm(
            scalar=Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=sl32,
            element=Pair(left=r64, right=k128),
        ),
        scale=Dm(scalar=Scalar.F32, chip=one, cluster=cl2, slice=sl32, element=r64),
        format=ScaleFormat.FP8_BLOCK,
    )
    sc_t = Vrf(scalar=Scalar.F32, chip=one, cluster=cl2, slice=sl32, element=r64)
    out_t = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl32,
        element=Pair(left=r64, right=r64),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0), ValId(1), ValId(4)),
        outputs=(ValId(5),),
        values={
            ValId(0): act_t,
            ValId(1): wt_t,
            ValId(2): sc_t,
            ValId(3): out_t,
            ValId(4): sc_t,
            ValId(5): sc_t,
            ValId(6): sc_t,
        },
        body=(
            Fold(
                axis="L",
                tile=None,
                start=Start(axis="L"),
                end=End(axis="L"),
                var="l",
                carries=(Carry(init=ValId(4), param=ValId(6), result=ValId(2), out=ValId(5)),),
                body=(
                    Op(
                        id=OpId(0),
                        op=OpName.TRANSFER,
                        params=(TensorParam(tensor=sc_t),),
                        method=DirectMethod(tu=ComputeUnit.SUB),
                        args=(Val(val=ValId(1)),),
                        outs=(ValId(2),),
                    ),
                    Op(
                        id=OpId(1),
                        op=OpName.CONTRACT,
                        params=(TensorParam(tensor=out_t),),
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(0)), Val(val=ValId(1)), Val(val=ValId(2))),
                        outs=(ValId(3),),
                    ),
                ),
            ),
        ),
    )
    assert find_scale_pairs(sched) == ()


def test_p0_4_chunk_map_preserves_quant_group_stride() -> None:
    """`chunk_map` preserves quantization group stride (`Stride(K, 128)` -> `Stride(K128, 128)`)."""
    sc_map = Stride(inner=Symbol(symbol="K", size=256), stride=128)
    chunked = chunk_map(sc_map, "K", 256, 128)
    assert isinstance(chunked, Stride)
    assert chunked.stride == 128
    assert chunked.allocated() == 1


def test_p0_4_tile_replay_rejects_normalize_over_tiled_axis() -> None:
    """Replaying `Tile` over a span containing `Normalize` on that axis must be rejected."""
    one = Broadcast(size=1)
    cl2 = Broadcast(size=2)
    sl32 = Broadcast(size=32)
    r64 = Symbol(symbol="R", size=64)
    k256 = Symbol(symbol="K", size=256)
    dm_in = Dm(
        scalar=Scalar.BF16, chip=one, cluster=cl2, slice=sl32, element=Pair(left=r64, right=k256)
    )
    dm_out = Dm(
        scalar=Scalar.BF16, chip=one, cluster=cl2, slice=sl32, element=Pair(left=r64, right=r64)
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0), ValId(1)),
        outputs=(ValId(3),),
        values={ValId(0): dm_in, ValId(1): dm_in, ValId(2): dm_in, ValId(3): dm_out},
        body=(
            Op(
                id=OpId(0),
                op=OpName.NORMALIZE,
                params=(AxisParam(axis=k256),),
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)),),
                outs=(ValId(2),),
            ),
            Op(
                id=OpId(1),
                op=OpName.CONTRACT,
                params=(TensorParam(tensor=dm_out),),
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(2)), Val(val=ValId(1))),
                outs=(ValId(3),),
            ),
        ),
    )
    res = rw.apply(sched, rw.Tile(axis="K", factor=128, span=(OpId(0), OpId(1))), Machine())
    assert isinstance(res, Err)
    assert res.error.rule == "Tile"


def test_p0_4_synthetic_zero_add_carry_copy_have_nonzero_duration() -> None:
    """Introduced `Zero`, `Add`, and same-layout carry `Transfer` ops have non-zero priced cost."""
    one = Broadcast(size=1)
    dm = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Pair(left=Symbol(symbol="R", size=64), right=Symbol(symbol="O", size=128)),
    )
    visa = VisaIr(function="f", chips=1, ops={})
    ctx = TilePriceCtx(0, 0, "", 1, Shape((("R", 64), ("O", 128))), Machine(), Compiler.ideal())
    zero_op = Op(
        id=OpId(10),
        op=OpName.ZERO,
        params=(TensorParam(tensor=dm),),
        method=TdmaMethod(),
        args=(),
        outs=(ValId(10),),
    )
    add_op = Op(
        id=OpId(11),
        op=OpName.ADD,
        params=(),
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(10)), Val(val=ValId(11))),
        outs=(ValId(12),),
    )
    copy_op = Op(
        id=OpId(12),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=dm),),
        method=TdmaMethod(),
        args=(Val(val=ValId(12)),),
        outs=(ValId(13),),
    )
    c_zero = price_op(zero_op, LayoutChoice({}, dm), TdmaMethod(), visa, ctx)
    c_add = price_op(
        add_op,
        LayoutChoice({ValId(10): dm, ValId(11): dm}, dm),
        DirectMethod(tu=ComputeUnit.MAIN),
        visa,
        ctx,
    )
    c_copy = price_op(copy_op, LayoutChoice({ValId(12): dm}, dm), TdmaMethod(), visa, ctx)
    assert c_zero.duration_ticks > 0 and c_zero.engines
    assert c_add.duration_ticks > 0 and c_add.engines
    assert c_copy.duration_ticks > 0 and c_copy.engines


def test_p0_6_static_axis_extent_expanded_in_estimate_and_floor() -> None:
    """`expand`, `estimate`, `floor`, and `physical_floor` must use static `Mid=12288` (3 trips)."""
    one = Broadcast(size=1)
    hbm_mid = Hbm(scalar=Scalar.BF16, chip=one, element=Symbol(symbol="Mid", size=12288))
    dm_chunk = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Pair(left=Symbol(symbol="RowTile", size=64), right=Symbol(symbol="Mid", size=64)),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0),),
        outputs=(),
        values={ValId(0): hbm_mid, ValId(1): dm_chunk},
        body=(
            Fold(
                axis="Mid",
                tile=4096,
                start=Start(axis="Mid"),
                end=End(axis="Mid"),
                var="k",
                body=(
                    Op(
                        id=OpId(0),
                        op=OpName.ADD,
                        params=(),
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(0)), Idx(index=Loop(var="k"))),
                        outs=(ValId(1),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={OpId(0): OpWork((work.Ve("op:0", 1_000_000, 2, ComputeUnit.MAIN),))},
    )
    m = Machine()
    sh_no_mid = Shape((("RowTile", 64),))
    sh_with_mid = Shape((("RowTile", 64), ("Mid", 12288)))
    assert len(expand(sched, visa, sh_no_mid, machine=m).events) == 3
    assert estimate(sched, sh_no_mid, m, visa=visa).total.upper.microseconds == pytest.approx(
        estimate(sched, sh_with_mid, m, visa=visa).total.upper.microseconds
    )
    assert floor(sched, visa, sh_no_mid, m).duration.microseconds == pytest.approx(
        floor(sched, visa, sh_with_mid, m).duration.microseconds
    )
    assert physical_floor(sched, visa, sh_no_mid, m).microseconds == pytest.approx(
        physical_floor(sched, visa, sh_with_mid, m).microseconds
    )


def test_p0_6_edge_costs_apply_nested_in_mult() -> None:
    """Edges inside a nested static fold (`in_mult=3`) must be priced for all 3 trips."""
    one = Broadcast(size=1)
    hbm_mid = Hbm(scalar=Scalar.BF16, chip=one, element=Symbol(symbol="Mid", size=12288))
    hbm_in = Hbm(
        scalar=Scalar.BF16,
        chip=one,
        element=Pair(
            left=Symbol(symbol="RowCap", size=1024), right=Symbol(symbol="Hidden", size=4096)
        ),
    )
    col, row = Symbol(symbol="Hidden", size=4096), Symbol(symbol="RowTile", size=64)
    dm_sub = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Stride(inner=col, stride=16),
        element=Pair(left=row, right=Modulo(inner=col, modulo=16)),
    )
    dm_mid = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Stride(inner=col, stride=16),
        element=Pair(
            left=Stride(inner=Symbol(symbol="MidTile", size=4096), stride=4096),
            right=Pair(left=row, right=Modulo(inner=col, modulo=16)),
        ),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0), ValId(1), ValId(4)),
        outputs=(),
        values={
            ValId(0): hbm_mid,
            ValId(1): hbm_in,
            ValId(2): dm_sub,
            ValId(3): dm_mid,
            ValId(4): dm_mid,
            ValId(5): dm_mid,
            ValId(6): dm_mid,
        },
        body=(
            Fold(
                axis="Row",
                tile=64,
                start=Start(axis="Row"),
                end=End(axis="Row"),
                var="r",
                body=(
                    Fold(
                        axis="Mid",
                        tile=4096,
                        start=Start(axis="Mid"),
                        end=End(axis="Mid"),
                        var="k",
                        carries=(
                            Carry(init=ValId(4), param=ValId(5), result=ValId(3), out=ValId(6)),
                        ),
                        body=(
                            Op(
                                id=OpId(0),
                                op=OpName.TRANSFER,
                                params=(TensorParam(tensor=dm_sub),),
                                method=TdmaMethod(),
                                args=(Val(val=ValId(1)), Idx(index=Loop(var="r"))),
                                outs=(ValId(2),),
                            ),
                            Op(
                                id=OpId(1),
                                op=OpName.NORMALIZE,
                                params=(),
                                method=DirectMethod(tu=ComputeUnit.MAIN),
                                args=(Val(val=ValId(2)), Val(val=ValId(0))),
                                outs=(ValId(3),),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork(
                (work.Hbm("op:0", 524288, 32, work.HbmDirection.READ, Engine.TDMA, 2, 8, 512, 2),)
            ),
            OpId(1): OpWork((work.Ve("op:1", 262144, 2, ComputeUnit.MAIN, slice_ops=512),)),
        },
    )
    m = Machine()
    env = Envelope((AxisRange("Row", range(64, 257)),))
    prog = build_program(sched, visa, env, m, BuildConfig(compiler=Compiler.ideal()))
    assert len(prog.variables.sequence.folds[1]) == 1
    assert len(prog.variables.sequence.folds[0]) > 1
    single_sched = sched.model_copy(
        update={
            "values": {
                **sched.values,
                ValId(0): Hbm(
                    scalar=Scalar.BF16, chip=one, element=Symbol(symbol="Mid", size=4096)
                ),
            }
        }
    )
    prog1 = build_program(single_sched, visa, env, m, BuildConfig(compiler=Compiler.ideal()))
    e3 = next(e for e in prog.variables.tensor.edges if prog.parameters.edge_costs[e.id])
    e1 = next(e for e in prog1.variables.tensor.edges if prog1.parameters.edge_costs[e.id])
    d3 = next(iter(prog.parameters.edge_costs[e3.id].values()))[0].duration_ticks
    d1 = next(iter(prog1.parameters.edge_costs[e1.id].values()))[0].duration_ticks
    assert d3 > 0 and abs(d3 - 3 * d1) <= 3


def test_p0_6_zero_trip_outer_fold_blocks_shift_cap() -> None:
    """An outer `Fold` whose envelope allows 0 trips must not grant `shift_caps > 0`."""
    one = Broadcast(size=1)
    dm = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Symbol(symbol="A", size=64),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0),),
        outputs=(),
        values={ValId(0): dm, ValId(1): dm},
        body=(
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                body=(
                    Op(
                        id=OpId(0),
                        op=OpName.TRANSFER,
                        params=(TensorParam(tensor=dm),),
                        method=TdmaMethod(),
                        args=(Val(val=ValId(0)),),
                        outs=(ValId(1),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(function="f", chips=1, ops={})
    env = Envelope((AxisRange("Layer", range(0, 4)),))
    assert shift_caps(sched, visa, env)[OpId(0)] == 0


def build_two_main_ops_fixture() -> tuple[ScheduleIr, VisaIr, Envelope]:
    one = Broadcast(size=1)
    dm = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Symbol(symbol="A", size=64),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(1), ValId(2)),
        values={ValId(0): dm, ValId(1): dm, ValId(2): dm},
        body=(
            Op(
                id=OpId(0),
                op=OpName.ADD,
                params=(),
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)), Val(val=ValId(0))),
                outs=(ValId(1),),
            ),
            Op(
                id=OpId(1),
                op=OpName.ADD,
                params=(),
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)), Val(val=ValId(0))),
                outs=(ValId(2),),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Ve("op:0", 65536, 2, ComputeUnit.MAIN),)),
            OpId(1): OpWork((work.Ve("op:1", 65536, 2, ComputeUnit.MAIN),)),
        },
    )
    return sched, visa, Envelope((AxisRange("A", range(64, 65)),))


def test_p0_1_certify_rejects_mutated_replayed_route() -> None:
    """`certify()` must reject a derivation whose replayed op route contradicts `Solution`."""
    sched, visa, env = build_two_main_ops_fixture()
    m = Machine()
    res = solve_region(sched, visa, env, m, Duration(1_000_000))
    assert isinstance(res, RegionSolved)
    cur_m = next(o for o in collect_ops(res.schedule.body) if o.id == OpId(0)).method
    assert isinstance(cur_m, DirectMethod)
    alt = DirectMethod(tu=ComputeUnit.SUB if cur_m.tu is ComputeUnit.MAIN else ComputeUnit.MAIN)
    mut_rule = rw.Route(OpId(0), alt)
    mut_deriv = (*res.derivation, mut_rule)
    mut_sched_res = rw.apply(res.schedule, mut_rule, m)
    assert isinstance(mut_sched_res, Ok)
    leaf = LeafProof(env, mut_deriv, res.solution, res.corner_targets)
    cert = Certificate(leaf, res.dual_lower, res.primal_upper, res.pruned)
    rb = RegretBound(res.dual_lower, res.primal_upper)
    out = (
        Optimal(mut_sched_res.value, res.primal_upper, cert)
        if res.optimal
        else Bounded(mut_sched_res.value, rb, cert)
    )
    c_res = certify(out, sched, visa, env, m)
    assert isinstance(c_res, Err)
    assert any(v.rule == "CertifyBind" for v in c_res.error.items)


def test_p0_1_certify_rejects_swapped_exclusive_engine_reorder() -> None:
    """`certify()` must reject a trailing `Reorder` that swaps two same-engine ops vs `Solution`."""
    sched, visa, env = build_two_main_ops_fixture()
    m = Machine()
    res = solve_region(sched, visa, env, m, Duration(1_000_000))
    assert isinstance(res, RegionSolved)
    tm = res.solution.sequence.timings[0]
    first, second = (OpId(0), OpId(1)) if tm.starts[0] < tm.starts[1] else (OpId(1), OpId(0))
    swap_rule = rw.Reorder("", (second, first))
    mut_deriv = (*res.derivation, swap_rule)
    mut_sched_res = rw.apply(res.schedule, swap_rule, m)
    assert isinstance(mut_sched_res, Ok)
    leaf = LeafProof(env, mut_deriv, res.solution, res.corner_targets)
    cert = Certificate(leaf, res.dual_lower, res.primal_upper, res.pruned)
    rb = RegretBound(res.dual_lower, res.primal_upper)
    out = (
        Optimal(mut_sched_res.value, res.primal_upper, cert)
        if res.optimal
        else Bounded(mut_sched_res.value, rb, cert)
    )
    c_res = certify(out, sched, visa, env, m)
    assert isinstance(c_res, Err)
    assert any(v.rule == "CertifyBind" for v in c_res.error.items)


def test_exp6_k4_padded_switch_sharding_legal_pad_order() -> None:
    """`slice_factor_choices` on `Switch` emits `k=4` padded `[..., 1#2, RowTile/8%4]` when ok."""
    one = Broadcast(size=1)
    cl2 = Broadcast(size=2)
    h = Symbol(symbol="H", size=2048)
    rt = Symbol(symbol="RowTile", size=64)
    src_sl = Pair(
        left=Stride(inner=h, stride=64),
        right=Pair(
            left=Padding(inner=one, padding=2),
            right=Stride(inner=Modulo(inner=h, modulo=64), stride=16),
        ),
    )
    out_sl = Pair(left=Stride(inner=h, stride=64), right=Padding(inner=one, padding=8))
    src_dm = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=src_sl,
        element=Pair(left=rt, right=Modulo(inner=h, modulo=16)),
    )
    out_dm = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=out_sl,
        element=Pair(left=rt, right=Modulo(inner=h, modulo=64)),
    )
    sw_op = Op(
        id=OpId(0),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=out_dm),),
        method=SwitchMethod(tu=ComputeUnit.MAIN, switch=Broadcast1(slice1=4, slice0=1)),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    sched = ScheduleIr(
        family="test",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(1),),
        values={ValId(0): src_dm, ValId(1): out_dm},
        body=(sw_op,),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork(
                (work.Switch("op:0", 65536, 4, "Broadcast1", 1, 8192, ComputeUnit.MAIN),)
            )
        },
    )
    m = Machine()
    sh = Shape((("H", 2048), ("RowTile", 64)))
    chs = slice_factor_choices(sw_op, sched, visa, sh, m)
    eff = {"H": 2048, "RowTile": 64}
    k4_hits = [
        c
        for c in chs
        if isinstance(c.out_layout, Dm)
        and factorized_route(
            (src_dm.slice, c.out_layout.slice),
            (src_dm.element, c.out_layout.element),
            eff,
            8,
            256,
        )
        is not None
    ]
    assert k4_hits, (
        f"expected legal k=4 padded Switch choice, got {[c.out_layout.format_rust() for c in chs]}"
    )


def test_exp6_all_tensor_choices_matches_tensor_choices() -> None:
    """Cached `all_tensor_choices` returns identical `LayoutChoice`s to per-op `tensor_choices`."""
    sched, visa, env = build_two_main_ops_fixture()
    m = Machine()
    sh = env.corners()[0]
    bulk = all_tensor_choices(sched, visa, sh, m)
    for op in collect_ops(sched.body):
        assert bulk[op.id] == tensor_choices(op, sched, visa, sh, m).items
