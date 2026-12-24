"""RED-to-GREEN TDD suite for EXP8 list scheduling, warmstart shifts, polish, and P0 fixes."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from furiosa_opt_scheduler.cost.events import Shape, expand
from furiosa_opt_scheduler.cost.floor import floor as cost_floor
from furiosa_opt_scheduler.cost.transfer_synth import synth_op_items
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
from furiosa_opt_scheduler.ir.schedule.ir import (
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
    Vrf,
)
from furiosa_opt_scheduler.ir.schedule.method import (
    Broadcast1,
    DirectMethod,
    InterTranspose,
    SwitchMethod,
    TdmaMethod,
)
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, Memory
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine
from furiosa_opt_scheduler.optimization.csp import (
    Bounded,
    Optimal,
    solve_program,
)
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.certificate import (
    LeafProof,
    PartitionSolved,
    Target,
    resolve_target,
)
from furiosa_opt_scheduler.search.certify_bind import Reconstructed, check_replay_binding
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.program.law import (
    Capacity,
    Coupling,
    CouplingKind,
    Demand,
    ObjectiveMetric,
    Precedence,
    ResourceId,
    ShiftScope,
    Span,
)
from furiosa_opt_scheduler.search.program.model import (
    BuildConfig,
    MethodSol,
    MethodVars,
    Objective,
    Parameters,
    Program,
    SequenceSol,
    SequenceVars,
    ShapeCost,
    ShapeTiming,
    Solution,
    TensorSol,
    TensorVars,
    Variables,
)
from furiosa_opt_scheduler.search.solver.derivation import lower_derivation
from furiosa_opt_scheduler.search.solver.partition import partition
from furiosa_opt_scheduler.search.space.method import legal_methods
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.route_match import factorized_route
from furiosa_opt_scheduler.search.space.sequence import shift_caps
from furiosa_opt_scheduler.search.space.tensor import (
    LayoutChoice,
    all_tensor_choices,
    slice_factor_choices,
    tensor_choices,
)


def dm_type(sym: str, size: int, cols: int = 128) -> Dm:
    """Builds a simple 2-cluster 32-slice BF16 DM tensor."""
    return Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Pair(left=Symbol(symbol=sym, size=size), right=Symbol(symbol="C", size=cols)),
    )


def dummy_layout() -> LayoutChoice:
    """Minimal single-choice `LayoutChoice` for synthetic CSP tests."""
    dt = dm_type("R", 16)
    return LayoutChoice(MappingProxyType({}), dt, None, False)


def exact_iv(us: float) -> Interval:
    """Builds a zero-width `Interval` at `us` microseconds."""
    d = Duration(us)
    return Interval(d, d)


def test_cpsat_solves_dm_ppn_tight_multi_weight_fixture() -> None:
    """CP-SAT finds an optimal finite schedule on a DM_PPN-tight multi-weight DAG."""
    # op:0 (early wt, 6 PPN) -> op:1 (early compute) -> op:2 (heavy mid op, 22 PPN)
    # -> op:4 (late compute), and op:3 (late wt, 12 PPN, no preds!) -> op:4.
    # If interleave=True eagerly fires op:3 at t=0 before op:2 finishes, 6+12+22 > 32 -> deadlock!
    op_ids = tuple(OpId(i) for i in range(5))
    lc = dummy_layout()
    dm_r, tdma_r, main_r = int(ResourceId.DM_PPN), int(ResourceId.TDMA), int(ResourceId.MAIN)
    costs = {
        OpId(0): {
            (0, 0, 0, False): (
                ShapeCost(exact_iv(20.0), Memory(), Memory(), frozenset({ResourceId.TDMA})),
            )
        },
        OpId(1): {
            (0, 0, 0, False): (
                ShapeCost(exact_iv(30.0), Memory(), Memory(), frozenset({ResourceId.MAIN})),
            )
        },
        OpId(2): {
            (0, 0, 0, False): (
                ShapeCost(exact_iv(50.0), Memory(), Memory(), frozenset({ResourceId.MAIN})),
            )
        },
        OpId(3): {
            (0, 0, 0, False): (
                ShapeCost(exact_iv(20.0), Memory(), Memory(), frozenset({ResourceId.TDMA})),
            )
        },
        OpId(4): {
            (0, 0, 0, False): (
                ShapeCost(exact_iv(30.0), Memory(), Memory(), frozenset({ResourceId.MAIN})),
            )
        },
    }
    precs = (
        Precedence(0, 1, None, 0, ShiftScope.BOTH),
        Precedence(1, 2, None, 0, ShiftScope.BOTH),
        Precedence(2, 4, None, 0, ShiftScope.BOTH),
        Precedence(3, 4, None, 0, ShiftScope.BOTH),
    )
    caps = (
        Capacity(
            tdma_r,
            0,
            1,
            (Demand(0, Span(0, (0,)), 1), Demand(3, Span(3, (3,)), 1)),
            False,
        ),
        Capacity(
            main_r,
            0,
            1,
            (Demand(1, Span(1, (1,)), 1), Demand(2, Span(2, (2,)), 1), Demand(4, Span(4, (4,)), 1)),
            False,
        ),
        Capacity(
            dm_r,
            0,
            32,
            (
                Demand(0, Span(0, (0, 1)), 6),
                Demand(2, Span(2, (2,)), 22),
                Demand(3, Span(3, (3, 4)), 12),
            ),
            True,
        ),
    )
    prog = Program(
        Variables(
            op_ids,
            SequenceVars({}, frozenset(), {o: 0 for o in op_ids}, {o: None for o in op_ids}),
            TensorVars({o: (lc,) for o in op_ids}, ()),
            MethodVars({o: (DirectMethod(tu=ComputeUnit.MAIN),) for o in op_ids}),
        ),
        Parameters(
            (Shape((("Row", 16),)),), costs, {}, (200_000,), {dm_r: 32, tdma_r: 1, main_r: 1}
        ),
        (*precs, *caps),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(100.0),)),
    )
    res = solve_program(prog, budget=2.0)
    assert isinstance(res, Optimal)
    assert isinstance(check_solution(prog, res.solution), Ok)


def test_cpsat_solves_outer_shift_with_hoist_and_inner_rf_prefix() -> None:
    """CP-SAT solves outer `Shift` (with `SHIFT_IMPLIES_HOIST`) and inner RF prefix `Shift`."""
    # Part A: outer weight op:0 (hoistable + SHIFT_IMPLIES_HOIST) -> op:1 (Main compute).
    # Unshifted: 40 + 50 = 90 us. Shifted + hoisted: max(40, 50) = 50 us!
    op_ids_a = (OpId(0), OpId(1))
    lc = dummy_layout()
    dm_r, tdma_r, main_r = int(ResourceId.DM), int(ResourceId.TDMA), int(ResourceId.MAIN)
    costs_a = {
        OpId(0): {
            (16, 0, 0, False): (
                ShapeCost(exact_iv(40.0), Memory(dm=1024), Memory(), frozenset({ResourceId.TDMA})),
            ),
            (16, 0, 0, True): (
                ShapeCost(exact_iv(40.0), Memory(dm=1024), Memory(), frozenset({ResourceId.TDMA})),
            ),
        },
        OpId(1): {
            (16, 0, 0, False): (
                ShapeCost(exact_iv(50.0), Memory(), Memory(), frozenset({ResourceId.MAIN})),
            ),
        },
    }
    precs_a = (Precedence(0, 1, None, 0, ShiftScope.BOTH),)
    caps_a = (
        Capacity(tdma_r, 0, 1, (Demand(0, Span(0, (0,)), 1),), False),
        Capacity(main_r, 0, 1, (Demand(1, Span(1, (1,)), 1),), False),
        Capacity(dm_r, 0, 65536, (Demand(0, Span(0, (0, 1), wrap=True), 1024),), True),
    )
    prog_a = Program(
        Variables(
            op_ids_a,
            SequenceVars(
                {0: (16,)}, frozenset({OpId(0)}), {OpId(0): 1, OpId(1): 0}, {OpId(0): 0, OpId(1): 0}
            ),
            TensorVars({o: (lc,) for o in op_ids_a}, ()),
            MethodVars({OpId(0): (TdmaMethod(),), OpId(1): (DirectMethod(tu=ComputeUnit.MAIN),)}),
        ),
        Parameters(
            (Shape((("Row", 16),)),), costs_a, {}, (200_000,), {dm_r: 65536, tdma_r: 1, main_r: 1}
        ),
        (*precs_a, *caps_a, Coupling(0, 0, CouplingKind.SHIFT_IMPLIES_HOIST)),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(50.0),)),
    )
    sol_a = solve_program(prog_a, budget=2.0)
    assert isinstance(sol_a, Optimal)
    assert sol_a.solution.sequence.shifts[0] == 1
    assert sol_a.solution.sequence.hoists[0] is True
    assert sol_a.solution.sequence.timings[0].period == 50_000
    assert isinstance(check_solution(prog_a, sol_a.solution), Ok)

    # Part B: 2-fold program: op:0 (Attention, 64 KiB TRF) -> Fold B
    # [op:1 (Sub, 16 KiB TRF, inner_shift) -> op:2 (Main DPE)]. Inner-fold RF wrap avoids op:0.
    op_ids_b = (OpId(0), OpId(1), OpId(2))
    trf_r, sub_r = int(ResourceId.TRF), int(ResourceId.SUB)
    costs_b = {
        OpId(0): {
            (0, 0, 0, False): (
                ShapeCost(
                    exact_iv(40.0), Memory(), Memory(trf=65536), frozenset({ResourceId.MAIN})
                ),
            )
        },
        OpId(1): {
            (64, 0, 0, False): (
                ShapeCost(exact_iv(35.0), Memory(trf=16384), Memory(), frozenset({ResourceId.SUB})),
            )
        },
        OpId(2): {
            (64, 0, 0, False): (
                ShapeCost(exact_iv(50.0), Memory(), Memory(), frozenset({ResourceId.MAIN})),
            )
        },
    }
    precs_b = (
        Precedence(0, 1, None, 0, ShiftScope.NONE),
        Precedence(0, 2, None, 0, ShiftScope.NONE),
        Precedence(1, 2, None, 0, ShiftScope.PRODUCER),
    )
    caps_b = (
        Capacity(main_r, 0, 1, (Demand(0, Span(0, (0,)), 1), Demand(2, Span(2, (2,)), 1)), False),
        Capacity(sub_r, 0, 1, (Demand(1, Span(1, (1,)), 1),), False),
        Capacity(
            trf_r,
            0,
            65536,
            (
                Demand(0, Span(0, (0,)), 65536),
                Demand(1, Span(1, (1, 2), wrap=True), 16384),
            ),
            True,
        ),
    )
    prog_b = Program(
        Variables(
            op_ids_b,
            SequenceVars(
                {1: (64,)},
                frozenset(),
                {OpId(0): 0, OpId(1): 1, OpId(2): 0},
                {OpId(0): None, OpId(1): 1, OpId(2): 1},
                frozenset({OpId(1)}),
            ),
            TensorVars({o: (lc,) for o in op_ids_b}, ()),
            MethodVars(
                {
                    OpId(0): (DirectMethod(tu=ComputeUnit.MAIN),),
                    OpId(1): (DirectMethod(tu=ComputeUnit.SUB),),
                    OpId(2): (DirectMethod(tu=ComputeUnit.MAIN),),
                }
            ),
        ),
        Parameters(
            (Shape((("Row", 512),)),), costs_b, {}, (300_000,), {trf_r: 65536, main_r: 1, sub_r: 1}
        ),
        (*precs_b, *caps_b),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(90.0),)),
    )
    sol_b = solve_program(prog_b, budget=2.0)
    assert isinstance(sol_b, Optimal | Bounded)
    assert sol_b.solution.sequence.shifts[1] == 1
    assert sol_b.solution.sequence.timings[0].period <= 90_000
    assert isinstance(check_solution(prog_b, sol_b.solution), Ok)


def test_partition_optimizes_past_unshifted_baseline_against_physical_floor() -> None:
    """`partition` optimizes leaves directly against physical floor and finds `Shift(1)` win."""
    one = Broadcast(size=1)
    hbm = Hbm(
        scalar=Scalar.BF16,
        chip=one,
        element=Pair(left=Symbol(symbol="Layer", size=5), right=Symbol(symbol="W", size=16384)),
    )
    dm_w = Dm(
        scalar=Scalar.BF16,
        chip=one,
        cluster=Broadcast(size=2),
        slice=Broadcast(size=32),
        element=Symbol(symbol="W", size=256),
    )
    dm_x = dm_type("R", 16)
    op0 = Op(
        id=OpId(0),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=dm_w),),
        method=TdmaMethod(),
        args=(Val(val=ValId(0)), Idx(index=Loop(var="l"))),
        outs=(ValId(2),),
    )
    op1 = Op(
        id=OpId(1),
        op=OpName.ADD,
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(4)), Val(val=ValId(2))),
        outs=(ValId(3),),
    )
    sched = ScheduleIr(
        family="test::shift_floor",
        chips=1,
        inputs=(ValId(0), ValId(1)),
        outputs=(ValId(5),),
        values={
            ValId(0): hbm,
            ValId(1): dm_x,
            ValId(2): dm_w,
            ValId(3): dm_x,
            ValId(4): dm_x,
            ValId(5): dm_x,
        },
        body=(
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                carries=(Carry(init=ValId(1), param=ValId(4), result=ValId(3), out=ValId(5)),),
                body=(op0, op1),
            ),
        ),
    )
    visa = VisaIr(
        function="test::shift_floor",
        chips=1,
        ops={
            OpId(0): OpWork((work.Hbm("op:0", 2_000_000, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork((work.Dpe("op:1", 40_000_000, Scalar.BF16, ComputeUnit.MAIN),)),
        },
    )
    env = Envelope((AxisRange("Layer", range(5, 6)),))
    tgt = resolve_target(Target(Machine(), Compiler.ideal()))
    prog = build_program(sched, visa, env, tgt.machine, BuildConfig(compiler=tgt.compiler))
    d0 = prog.parameters.op_costs[OpId(0)][(1, 0, 0, False)][0].duration_ticks
    d1 = prog.parameters.op_costs[OpId(1)][(1, 0, 0, False)][0].duration_ticks
    unsh_per = d0 + d1
    res = partition(sched, visa, env, tgt, Duration(5_000_000.0))
    assert isinstance(res, PartitionSolved)
    assert isinstance(res.proof, LeafProof)
    new_per = res.proof.solution.sequence.timings[0].period
    assert new_per < unsh_per, (
        f"partition stopped at unshifted period ({unsh_per}) instead of shifting ({new_per})"
    )
    assert res.proof.corner_targets[0][1] < Duration(unsh_per / 1000.0)


def test_bcast_shard_cache_keys_on_symbol_sizes() -> None:
    """`all_tensor_choices` must key broadcast shard cache by symbol sizes, not `format_rust()`."""
    one, cl2 = Broadcast(size=1), Broadcast(size=2)
    h = Symbol(symbol="H", size=2048)

    def make_scaled_dm(rt_size: int) -> Scaled:
        rt = Symbol(symbol="RowTile", size=rt_size)
        sl = Pair(left=Broadcast(size=8), right=Stride(inner=h, stride=128))
        data = Dm(
            scalar=Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=sl,
            element=Pair(left=rt, right=Modulo(inner=h, modulo=128)),
        )
        scale = Dm(
            scalar=Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=sl,
            element=rt,
        )
        return Scaled(data=data, scale=scale, format=ScaleFormat.FP8_BLOCK)

    s64, s128 = make_scaled_dm(64), make_scaled_dm(128)
    assert s64.format_rust() == s128.format_rust()
    assert s64.axis_sizes() != s128.axis_sizes()
    op0 = Op(
        id=OpId(0),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=s64),),
        method=TdmaMethod(),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    op1 = Op(
        id=OpId(1),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=s128),),
        method=TdmaMethod(),
        args=(Val(val=ValId(2)),),
        outs=(ValId(3),),
    )
    sched = ScheduleIr(
        family="test::bc_cache",
        chips=1,
        inputs=(ValId(0), ValId(2)),
        outputs=(ValId(1), ValId(3)),
        values={ValId(0): s64, ValId(1): s64, ValId(2): s128, ValId(3): s128},
        body=(op0, op1),
    )
    visa = VisaIr(function="f", chips=1, ops={})
    m, sh = Machine(), Shape((("H", 2048),))
    bulk = all_tensor_choices(sched, visa, sh, m)
    single = tensor_choices(op1, sched, visa, sh, m)
    bulk_sizes = sorted(tuple(sorted(c.out_layout.axis_sizes().items())) for c in bulk[OpId(1)])
    single_sizes = sorted(tuple(sorted(c.out_layout.axis_sizes().items())) for c in single.items)
    assert bulk_sizes == single_sizes, (
        f"cache collision: bulk={bulk_sizes} != single={single_sizes}"
    )


def test_switch_derivation_and_method_match_factorized_route() -> None:
    """`legal_methods` and `lower_derivation` must both pick `factorized_route` on padded k=4."""
    one, cl2 = Broadcast(size=1), Broadcast(size=2)
    h, rt = Symbol(symbol="H", size=2048), Symbol(symbol="RowTile", size=64)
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
        family="test::sw_route",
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
    m, eff = Machine(), {"H": 2048, "RowTile": 64}
    chs = slice_factor_choices(sw_op, sched, visa, Shape(tuple(eff.items())), m)
    k4 = next(
        c
        for c in chs
        if isinstance(c.out_layout, Dm)
        and (
            fr := factorized_route(
                (src_dm.slice, c.out_layout.slice),
                (src_dm.element, c.out_layout.element),
                eff,
                8,
                256,
            )
        )
        is not None
        and isinstance(fr[0], InterTranspose)
    )
    assert isinstance(k4.out_layout, Dm)
    exp_sw = factorized_route(
        (src_dm.slice, k4.out_layout.slice),
        (src_dm.element, k4.out_layout.element),
        eff,
        8,
        256,
    )
    assert exp_sw is not None
    meths = legal_methods(sw_op, k4, visa, m).items
    assert any(isinstance(mt, SwitchMethod) and mt.switch == exp_sw[0] for mt in meths), (
        f"legal_methods missed factorized_route {exp_sw[0]}, got {meths}"
    )
    env = Envelope((AxisRange("H", range(2048, 2049)),))
    prog = build_program(sched, visa, env, m)
    lu = next(
        i
        for i, c in enumerate(prog.variables.tensor.layouts[OpId(0)])
        if c.out_layout == k4.out_layout
    )
    mu = next(
        i
        for i, mt in enumerate(prog.variables.method.methods[OpId(0)])
        if isinstance(mt, SwitchMethod) and mt.switch == exp_sw[0]
    )
    dur = prog.parameters.op_costs[OpId(0)][(0, lu, mu, False)][0].duration_ticks
    sol = Solution(
        SequenceSol(
            {}, {0: False}, {0: 0}, (ShapeTiming(0, dur, {0: 0}, {0: dur}),), ranks={(): (0,)}
        ),
        TensorSol({0: lu}, {}),
        MethodSol({0: mu}),
    )
    dr = lower_derivation(sched, prog, sol, m, eff)
    assert isinstance(dr, Ok)
    op_out = dr.value.value.body[0]
    assert isinstance(op_out, Op) and isinstance(op_out.method, SwitchMethod)
    assert op_out.method.switch == exp_sw[0], (
        f"derivation picked {op_out.method.switch} instead of factorized_route {exp_sw[0]}"
    )


def test_certify_bind_rejects_dropped_solved_shift() -> None:
    """`check_replay_binding` must reject a `Solution` shift silently dropped from `deriv`."""
    dm = dm_type("R", 16)
    op0 = Op(
        id=OpId(0),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=dm),),
        method=TdmaMethod(),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    sched = ScheduleIr(
        family="test::drop_sh",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(1),),
        values={ValId(0): dm, ValId(1): dm},
        body=(
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                body=(op0,),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={OpId(0): OpWork((work.Sram("op:0", 8192, 4, False, 64),))},
    )
    env = Envelope((AxisRange("Layer", range(4, 5)),))
    prog = build_program(sched, visa, env, Machine())
    dur = prog.parameters.op_costs[OpId(0)][(1, 0, 0, False)][0].duration_ticks
    sol = Solution(
        SequenceSol(
            {0: 1},
            {0: False},
            {0: 1},
            (ShapeTiming(0, dur, {0: 0}, {0: dur}),),
            ranks={((0, 0),): (0,)},
        ),
        TensorSol({0: 0}, {}, selected_layouts={0: dm}),
        MethodSol({0: 0}, selected_methods={0: TdmaMethod()}),
    )
    res = check_replay_binding(Reconstructed(prog, {}, frozenset()), sol, (), sched, sched)
    assert isinstance(res, Err), "certify_bind must reject solved Shift dropped from replay"


def test_synth_ve_uses_elements_and_vrf_slots_and_wires_events_floor() -> None:
    """`synth_op_items` passes element ops + VRF slots to `work.Ve` and feeds `events`/`floor`."""
    m = Machine()
    dm = dm_type("R", 16, cols=256)
    add_op = Op(
        id=OpId(1),
        op=OpName.ADD,
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(0)), Val(val=ValId(1))),
        outs=(ValId(2),),
    )
    zero_op = Op(
        id=OpId(2),
        op=OpName.ZERO,
        params=(TensorParam(tensor=dm),),
        method=TdmaMethod(),
        args=(),
        outs=(ValId(3),),
    )
    items = synth_op_items(
        add_op, {ValId(0): dm, ValId(1): dm}, dm, DirectMethod(tu=ComputeUnit.MAIN), ({}, m)
    )
    assert len(items) == 1 and isinstance(ve := items[0], work.Ve)
    exp_bytes = dm.per_chip_size()
    exp_elems = (exp_bytes * 8) // dm.scalar.bits
    assert ve.ops == exp_elems, f"Ve.ops must be element count {exp_elems}, got {ve.ops}"
    assert ve.vrf_slots == 2, f"Ve.vrf_slots must be 2 streamed inputs, got {ve.vrf_slots}"

    dummy_op = Op(
        id=OpId(0),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=dm),),
        method=TdmaMethod(),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    sched = ScheduleIr(
        family="test::synth_wire",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(2), ValId(3)),
        values={ValId(0): dm, ValId(1): dm, ValId(2): dm, ValId(3): dm},
        body=(dummy_op, add_op, zero_op),
    )
    visa = VisaIr(function="f", chips=1, ops={OpId(0): OpWork(())})
    sh = Shape((("R", 16), ("C", 256)))
    eg = expand(sched, visa, sh, machine=m)
    assert any(ev.op_id == OpId(1) and isinstance(ev.item, work.Ve) for ev in eg.events)
    assert any(ev.op_id == OpId(2) and isinstance(ev.item, work.Sram) for ev in eg.events)
    fl = cost_floor(sched, visa, sh, m)
    assert fl.duration.microseconds > 0.0


def test_shift_caps_guards_min_trips_at_least_two() -> None:
    """`shift_caps` must block `Shift` whenever `min_trips < 2` (including `Start+1..End` at 1)."""
    dm = dm_type("R", 64)
    op0 = Op(
        id=OpId(0),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=dm),),
        method=TdmaMethod(),
        args=(Val(val=ValId(0)), Idx(index=Loop(var="k"))),
        outs=(ValId(1),),
    )

    def make_fold_sched(axis: str, tile: int | None, s_off: int = 0) -> ScheduleIr:
        return ScheduleIr(
            family="test::min_trips",
            chips=1,
            inputs=(ValId(0),),
            outputs=(ValId(1),),
            values={ValId(0): dm, ValId(1): dm},
            body=(
                Fold(
                    axis=axis,
                    tile=tile,
                    start=Start(axis=axis, off=s_off),
                    end=End(axis=axis),
                    var="k",
                    body=(op0,),
                ),
            ),
        )

    visa = VisaIr(function="f", chips=1, ops={})
    # Start+1..End at extent 1 => 0 trips => must be 0.
    s_off1 = make_fold_sched("Layer", None, s_off=1)
    assert shift_caps(s_off1, visa, Envelope((AxisRange("Layer", range(1, 2)),)))[OpId(0)] == 0
    # Start..End at extent 1 => 1 trip => must be 0.
    s_outer = make_fold_sched("Layer", None, s_off=0)
    assert shift_caps(s_outer, visa, Envelope((AxisRange("Layer", range(1, 2)),)))[OpId(0)] == 0
    assert shift_caps(s_outer, visa, Envelope((AxisRange("Layer", range(2, 5)),)))[OpId(0)] == 1
    # Tiled fold: Row=64..512 with tile=64 => min_trips=1 => 0; Row=128..512 => min_trips=2 => 1.
    s_tiled = make_fold_sched("Row", 64, s_off=0)
    assert shift_caps(s_tiled, visa, Envelope((AxisRange("Row", range(64, 513)),)))[OpId(0)] == 0
    assert shift_caps(s_tiled, visa, Envelope((AxisRange("Row", range(128, 513)),)))[OpId(0)] == 1


def test_order_block_ops_places_rf_carry_result_after_carry_param_readers() -> None:
    """`order_block_ops` places in-place RF carry producers after all carry param readers."""
    one = Broadcast(size=1)
    dm = dm_type("R", 16)
    rf = Scaled(
        data=Trf(
            scalar=Scalar.F8E4M3,
            chip=one,
            cluster=Broadcast(size=2),
            slice=Broadcast(size=32),
            lane=Symbol(symbol="L", size=8),
            element=Symbol(symbol="K", size=128),
        ),
        scale=Vrf(
            scalar=Scalar.F32,
            chip=one,
            cluster=Broadcast(size=2),
            slice=Broadcast(size=32),
            element=Symbol(symbol="R", size=16),
        ),
        format=ScaleFormat.FP8_BLOCK,
    )
    op_use1 = Op(
        id=OpId(1),
        op=OpName.CONTRACT,
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(1)),),
        outs=(ValId(2),),
    )
    op_fill = Op(
        id=OpId(2),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=rf),),
        method=DirectMethod(tu=ComputeUnit.SUB),
        args=(Val(val=ValId(0)),),
        outs=(ValId(3),),
    )
    op_use2 = Op(
        id=OpId(3),
        op=OpName.CONTRACT,
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(1)),),
        outs=(ValId(4),),
    )
    op_trf2 = Op(
        id=OpId(4),
        op=OpName.TRANSFER,
        params=(TensorParam(tensor=rf),),
        method=DirectMethod(tu=ComputeUnit.SUB),
        args=(Val(val=ValId(2)),),
        outs=(ValId(6),),
    )
    op_use3 = Op(
        id=OpId(5),
        op=OpName.CONTRACT,
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(6)),),
        outs=(ValId(7),),
    )
    carry = Carry(init=ValId(0), param=ValId(1), result=ValId(3), out=ValId(5))
    body = (op_use1, op_fill, op_use2, op_trf2, op_use3)
    ir = ScheduleIr(
        family="test::rf_carry_war",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(5),),
        values={
            ValId(0): rf,
            ValId(1): rf,
            ValId(2): dm,
            ValId(3): rf,
            ValId(4): dm,
            ValId(5): rf,
            ValId(6): rf,
            ValId(7): dm,
        },
        body=(
            Fold(
                axis="Row",
                tile=16,
                start=Start(axis="Row"),
                end=End(axis="Row"),
                var="t",
                carries=(carry,),
                body=body,
            ),
        ),
    )
    visa = VisaIr(function="test::rf_carry_war", chips=1, ops={})
    env = Envelope((AxisRange("Row", range(32, 33)),))
    prog = build_program(ir, visa, env, Machine())
    carry_precs = [
        c
        for c in prog.constraints
        if isinstance(c, Precedence) and c.producer == 2 and c.distance == 1
    ]
    assert {c.consumer for c in carry_precs} >= {1, 3}
    assert replace(prog, constraints=prog.constraints) == prog
