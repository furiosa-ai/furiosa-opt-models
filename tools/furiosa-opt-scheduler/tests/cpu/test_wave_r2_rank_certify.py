"""RED-to-GREEN TDD suite for Wave R2-A: shared 1D rank, real dispatch, and 8 Certify checks."""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import MappingProxyType

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.cost.transfer_synth import synth_op_items
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.optimization.csp import Optimal, ProvenInfeasible, solve_program
from furiosa_opt_scheduler.result import Err, Ok, Result
from furiosa_opt_scheduler.search.certificate import (
    Bounded as CertBounded,
)
from furiosa_opt_scheduler.search.certificate import (
    Certificate,
    LeafProof,
    RegionSolved,
    RegretBound,
    Violations,
)
from furiosa_opt_scheduler.search.certificate import (
    Optimal as CertOptimal,
)
from furiosa_opt_scheduler.search.certify import Certified, certify
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program import (
    Capacity,
    Demand,
    EdgeDomain,
    EdgeId,
    MethodSol,
    MethodVars,
    Objective,
    ObjectiveMetric,
    Parameters,
    Precedence,
    Program,
    ResourceId,
    SequenceSol,
    SequenceVars,
    ShapeCost,
    ShapeTiming,
    ShiftScope,
    Solution,
    Span,
    TensorSol,
    TensorVars,
    Variables,
    build_program,
    resource_limits,
)
from furiosa_opt_scheduler.search.solver.derivation import lower_derivation
from furiosa_opt_scheduler.search.solver.nest import solve_region
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.tensor import LayoutChoice, TransferKind, TransferPlan


def make_cost(
    dur: int,
    engines: frozenset[ResourceId] = frozenset(),
    output: work.Memory | None = None,
) -> ShapeCost:
    """Builds a deterministic exact-tick `ShapeCost`."""
    d = Duration.from_ticks(dur)
    return ShapeCost(Interval(d, d), output or work.Memory(), work.Memory(), engines)


def make_dm_layout(sym: str = "R", size: int = 16, cols: int = 128) -> sc.Dm:
    """Builds a 2-cluster 32-slice BF16 DM tensor."""
    return sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Broadcast(size=32),
        element=mp.Pair(
            left=mp.Symbol(symbol=sym, size=size), right=mp.Symbol(symbol="C", size=cols)
        ),
    )


def dummy_lc() -> LayoutChoice:
    return LayoutChoice(MappingProxyType({}), make_dm_layout())


def dummy_plan() -> TransferPlan:
    return TransferPlan(TransferKind.DMA_COPY, None, ())


def test_real_dispatch_contract_and_code_region_constants() -> None:
    """Verifies real RNGD dispatch capacities (32 TDMA tags, 32/36 PDMA, 2.5 MiB CODE region)."""
    mach = Machine()
    comp = Compiler.rngd()
    assert mach.chip.dma.tdma_tags == 32
    assert mach.chip.dma.pdma_request_ids == 32
    assert mach.chip.dma.pdma_pert_queue == 36
    limits = resource_limits(mach, comp)
    assert limits[int(ResourceId.DMA_FIFO)] == 32
    assert comp.code_region_bytes == 2_621_440
    assert comp.code_preferred_bytes == 1_048_576


def test_check5_streamed_ve_add_counts_live_vrf_inputs_not_output_chunks() -> None:
    """8,192 B two-input `Add` requires 2 VRF slots and 1 VE pass, not 3 slots and 2 passes."""
    mach = Machine()
    dm = make_dm_layout("R", 16, cols=256)
    assert dm.slice_size() == 8192
    add_op = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    items = synth_op_items(
        add_op,
        {sc.ValId(0): dm, sc.ValId(1): dm},
        dm,
        mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        ({}, mach),
    )
    assert len(items) == 1 and isinstance(ve := items[0], work.Ve)
    assert ve.vrf_slots == 2
    d2 = duration(ve, MemoryContention.UNCONTENDED, mach)
    ve3 = replace(ve, vrf_slots=3)
    d3 = duration(ve3, MemoryContention.UNCONTENDED, mach)
    assert d2.midpoint.nanoseconds < d3.midpoint.nanoseconds


def test_check1_opposite_corner_orders_rejected_by_checker_and_solver() -> None:
    """A plan with A before B on corner 0 and B before A on corner 1 is rejected."""
    lc = (dummy_lc(),)
    mc = (mt.DirectMethod(tu=work.ComputeUnit.MAIN),)
    vars_p = Variables(
        (sc.OpId(0), sc.OpId(1)),
        SequenceVars(
            {}, frozenset(), {sc.OpId(0): 0, sc.OpId(1): 0}, {sc.OpId(0): None, sc.OpId(1): None}
        ),
        TensorVars({sc.OpId(0): lc, sc.OpId(1): lc}, ()),
        MethodVars({sc.OpId(0): mc, sc.OpId(1): mc}),
    )
    params = Parameters(
        (Shape((("A", 1),)), Shape((("A", 2),))),
        {
            sc.OpId(0): {
                (0, 0, 0, False): (
                    make_cost(5, frozenset({ResourceId.TDMA})),
                    make_cost(5, frozenset({ResourceId.TDMA})),
                )
            },
            sc.OpId(1): {
                (0, 0, 0, False): (
                    make_cost(5, frozenset({ResourceId.TDMA})),
                    make_cost(5, frozenset({ResourceId.TDMA})),
                )
            },
        },
        {},
        (20, 20),
        {int(ResourceId.TDMA): 1},
    )
    cap0 = Capacity(
        int(ResourceId.TDMA),
        0,
        1,
        (Demand(0, Span(0, (0,)), 1), Demand(1, Span(1, (1,)), 1)),
        False,
    )
    cap1 = Capacity(
        int(ResourceId.TDMA),
        1,
        1,
        (Demand(0, Span(0, (0,)), 1), Demand(1, Span(1, (1,)), 1)),
        False,
    )
    prog = Program(
        vars_p,
        params,
        (cap0, cap1),
        Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(10), Duration.from_ticks(10))
        ),
    )
    bad_sol = Solution(
        SequenceSol(
            {},
            {0: False, 1: False},
            {0: 0, 1: 0},
            (
                ShapeTiming(0, 10, {0: 0, 1: 5}, {0: 5, 1: 10}),
                ShapeTiming(1, 10, {0: 5, 1: 0}, {0: 10, 1: 5}),
            ),
            ranks={(): (0, 1)},
        ),
        TensorSol({0: 0, 1: 0}, {}),
        MethodSol({0: 0, 1: 0}),
    )
    res = check_solution(prog, bad_sol)
    assert isinstance(res, Err)
    assert any(v.rule == "Rank" for v in res.error.items)

    solved = solve_program(prog, budget=2.0)
    assert isinstance(solved, Optimal)
    assert () in solved.solution.sequence.ranks
    assert set(solved.solution.sequence.ranks[()]) == {0, 1}
    assert isinstance(check_solution(prog, solved.solution), Ok)


def test_check3_mixed_size_edge_tiles_allows_small_tile_and_fails_closed_missing_row() -> None:
    """Oversized tile 256 must NOT forbid fitting tile 64; missing edge price row fails closed."""
    lc = (dummy_lc(),)
    mc = (mt.DirectMethod(tu=work.ComputeUnit.MAIN),)
    ed = EdgeDomain(EdgeId(0), sc.OpId(0), sc.OpId(1), sc.ValId(0), {(0, 0): (dummy_plan(),)})
    vars_p = Variables(
        (sc.OpId(0), sc.OpId(1)),
        SequenceVars(
            {0: (64, 256)},
            frozenset(),
            {sc.OpId(0): 0, sc.OpId(1): 0},
            {sc.OpId(0): 0, sc.OpId(1): 0},
        ),
        TensorVars({sc.OpId(0): lc, sc.OpId(1): lc}, (ed,)),
        MethodVars({sc.OpId(0): mc, sc.OpId(1): mc}),
    )
    params = Parameters(
        (Shape((("A", 256),)),),
        {
            sc.OpId(0): {
                (64, 0, 0, False): (make_cost(4),),
                (256, 0, 0, False): (make_cost(2),),
            },
            sc.OpId(1): {
                (64, 0, 0, False): (make_cost(4),),
                (256, 0, 0, False): (make_cost(2),),
            },
        },
        {
            EdgeId(0): {
                (64, 0, 0, 0): (make_cost(2, frozenset({ResourceId.TDMA}), work.Memory(dm=250)),),
                (256, 0, 0, 0): (make_cost(2, frozenset({ResourceId.TDMA}), work.Memory(dm=1000)),),
            }
        },
        (30,),
        {int(ResourceId.TDMA): 1, int(ResourceId.DM): 500},
    )
    prog = Program(
        vars_p,
        params,
        (
            Precedence(0, 1, 0, 0, ShiftScope.NONE),
            Capacity(int(ResourceId.TDMA), 0, 1, (), False),
            Capacity(int(ResourceId.DM), 0, 500, (), True),
        ),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(10),)),
    )
    out = solve_program(prog, budget=2.0)
    assert isinstance(out, Optimal), f"fitting small tile 64 wrongly pruned: {out}"
    assert out.solution.sequence.tiles[0] == 64
    assert isinstance(check_solution(prog, out.solution), Ok)

    # Missing price row for ALL tiles must fail closed (ProvenInfeasible), never dur=0!
    missing_prog = replace(
        prog,
        parameters=replace(params, edge_costs={EdgeId(0): {}}),
    )
    out_miss = solve_program(missing_prog, budget=2.0)
    assert isinstance(out_miss, ProvenInfeasible)


def test_check3_missing_extra_starts_and_unknown_pool_rejected() -> None:
    """Checker rejects missing/extra `starts`, `edge_starts`, and unknown resource pool IDs."""
    lc = (dummy_lc(),)
    mc = (mt.DirectMethod(tu=work.ComputeUnit.MAIN),)
    vars_p = Variables(
        (sc.OpId(0),),
        SequenceVars({}, frozenset(), {sc.OpId(0): 0}, {sc.OpId(0): None}),
        TensorVars({sc.OpId(0): lc}, ()),
        MethodVars({sc.OpId(0): mc}),
    )
    params = Parameters(
        (Shape((("A", 1),)),),
        {sc.OpId(0): {(0, 0, 0, False): (make_cost(4),)}},
        {},
        (10,),
        {int(ResourceId.MAIN): 1},
    )
    prog = Program(
        vars_p,
        params,
        (),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(4),)),
    )
    extra_start = Solution(
        SequenceSol(
            {}, {0: False}, {0: 0}, (ShapeTiming(0, 4, {0: 0, 99: 0}, {0: 4}),), ranks={(): (0,)}
        ),
        TensorSol({0: 0}, {}),
        MethodSol({0: 0}),
    )
    res_es = check_solution(prog, extra_start)
    assert isinstance(res_es, Err) and any(v.rule == "Timing" for v in res_es.error.items)

    extra_edge = Solution(
        SequenceSol(
            {}, {0: False}, {0: 0}, (ShapeTiming(0, 4, {0: 0}, {0: 4}, {7: 0}),), ranks={(): (0,)}
        ),
        TensorSol({0: 0}, {}),
        MethodSol({0: 0}),
    )
    res_ee = check_solution(prog, extra_edge)
    assert isinstance(res_ee, Err) and any(v.rule == "EdgeTiming" for v in res_ee.error.items)

    unk_prog = replace(
        prog,
        constraints=(Capacity(999, 0, 1, (Demand(0, Span(0, (0,)), 1),), False),),
    )
    ok_sol = Solution(
        SequenceSol({}, {0: False}, {0: 0}, (ShapeTiming(0, 4, {0: 0}, {0: 4}),), ranks={(): (0,)}),
        TensorSol({0: 0}, {}),
        MethodSol({0: 0}),
    )
    res_unk = check_solution(unk_prog, ok_sol)
    assert isinstance(res_unk, Err) and any(v.rule == "Capacity" for v in res_unk.error.items)


def test_check4_wrong_but_dominating_relayout_source_rejected() -> None:
    """`Relayout(source=...)` rejects unrelated dominating graph input; accepts copy-chain root."""
    one = mp.Broadcast(size=1)
    hbm = sc.Hbm(scalar=mp.Scalar.F32, chip=one, element=mp.Symbol(symbol="Mid", size=12288))
    vrf = sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=mp.Broadcast(size=2),
        slice=mp.Broadcast(size=32),
        element=mp.Symbol(symbol="Mid4096", size=64),
    )
    sched_bad = sc.ScheduleIr(
        family="test",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(),
        values={sc.ValId(0): hbm, sc.ValId(1): hbm, sc.ValId(2): vrf},
        body=(
            sc.Fold(
                axis="Mid",
                tile=4096,
                start=sc.Start(axis="Mid"),
                end=sc.End(axis="Mid"),
                var="k",
                body=(
                    sc.Op(
                        id=sc.OpId(0),
                        op=sc.OpName.TRANSFER,
                        params=(sc.TensorParam(tensor=vrf),),
                        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
                        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="k"))),
                        outs=(sc.ValId(2),),
                    ),
                ),
            ),
        ),
    )
    bad = rw.apply(sched_bad, rw.Relayout(sc.ValId(2), vrf, source=sc.ValId(1)), Machine())
    assert isinstance(bad, Err)
    assert bad.error.rule == "Relayout"


def test_check6_shift_requires_min_trips_ge_2_for_chosen_tile() -> None:
    """Extent 128, source tile 64, chosen tile 128 leaves 1 trip -> Shift(1) MUST FAIL."""
    mach = Machine()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    hbm = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=one,
        element=mp.Pair(
            left=mp.Symbol(symbol="Row", size=128), right=mp.Symbol(symbol="H", size=64)
        ),
    )
    dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Broadcast(size=32),
        element=mp.Pair(
            left=mp.Symbol(symbol="RowTile", size=64), right=mp.Symbol(symbol="H", size=64)
        ),
    )
    op0 = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="t"))),
        outs=(sc.ValId(2),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(1)), sc.Idx(index=sc.Loop(var="t")), sc.Val(val=sc.ValId(2))),
        outs=(sc.ValId(3),),
        aliases=((0, 0),),
    )
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(
            sc.Carry(init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(3), out=sc.ValId(4)),
        ),
        body=(op0, op1),
    )
    sched = sc.ScheduleIr(
        family="shift_trips",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(4),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): dm,
            sc.ValId(3): hbm,
            sc.ValId(4): hbm,
        },
        body=(fold,),
    )
    visa = VisaIr(function="shift_trips", chips=1, ops={})
    env = Envelope((AxisRange("Row", range(128, 129)),))
    prog = build_program(sched, visa, env, mach)
    assert 64 in prog.variables.sequence.folds[0]
    assert 128 in prog.variables.sequence.folds[0]
    assert prog.variables.sequence.fold_min_trips[(0, 64)] == 2
    assert prog.variables.sequence.fold_min_trips[(0, 128)] == 1

    # Manually construct a Solution with tile=128 AND shift[0]=1 -> check_solution MUST REJECT!
    d0 = prog.parameters.op_costs[sc.OpId(0)][(128, 0, 0, False)][0].duration_ticks
    d1 = prog.parameters.op_costs[sc.OpId(1)][(128, 0, 0, False)][0].duration_ticks
    bad_sol = Solution(
        SequenceSol(
            {0: 128},
            {0: False, 1: False},
            {0: 1, 1: 0},
            (ShapeTiming(0, d0 + d1, {0: d1, 1: 0}, {0: d1 + d0, 1: d1}),),
            ranks={((0, 0),): (1, 0)},
        ),
        TensorSol({0: 0, 1: 0}, {}),
        MethodSol({0: 0, 1: 0}),
    )
    chk = check_solution(prog, bad_sol)
    assert isinstance(chk, Err)
    assert any(v.rule == "ShiftTrips" for v in chk.error.items)

    # Also verify solver refuses tile=128 + shift=1 even if forced to tile=128.
    forced_t128 = replace(
        prog,
        variables=replace(
            prog.variables,
            sequence=replace(prog.variables.sequence, folds={0: (128,)}),
        ),
    )
    out = solve_program(forced_t128, budget=2.0)
    assert isinstance(out, Optimal)
    assert out.solution.sequence.shifts[0] == 0

    # At extent 129 (tile + 1), tile=128 has 2 trips -> Shift(1) IS allowed!
    env129 = Envelope((AxisRange("Row", range(129, 130)),))
    prog129 = build_program(sched, visa, env129, mach)
    assert prog129.variables.sequence.fold_min_trips[(0, 128)] == 2

    # Start+1 on extent 128 with tile 64 has only 1 trip -> Shift(1) forbidden!
    fold_s1 = fold.model_copy(update={"start": sc.Start(axis="Row", off=1)})
    sched_s1 = sched.model_copy(update={"body": (fold_s1,)})
    prog_s1 = build_program(sched_s1, visa, env, mach)
    assert prog_s1.variables.sequence.fold_min_trips[(0, 64)] == 1

    # Zero-trip fold is NOT clamped to 1!
    fold_z = fold.model_copy(update={"start": sc.Start(axis="Row", off=2)})
    sched_z = sched.model_copy(update={"body": (fold_z,)})
    prog_z = build_program(sched_z, visa, env, mach)
    assert prog_z.variables.sequence.fold_min_trips[(0, 64)] == 0
    assert prog_z.parameters.op_costs[sc.OpId(0)][(64, 0, 0, False)][0].duration_ticks == 0


def test_check6_nested_2x3_folds_price_six_and_hoist_removes_only_inner_loop() -> None:
    """Nested 2x3 folds multiply to 6 trips for op; hoisting inner op leaves 2 trips, not 1."""
    mach = Machine()
    dm = make_dm_layout("R", 16, cols=64)
    inner_op = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(1),),
    )
    inner = sc.Fold(
        axis="B",
        tile=None,
        var="j",
        start=sc.Start(axis="B"),
        end=sc.End(axis="B"),
        body=(inner_op,),
    )
    outer = sc.Fold(
        axis="A",
        tile=None,
        var="i",
        start=sc.Start(axis="A"),
        end=sc.End(axis="A"),
        body=(inner,),
    )
    sched = sc.ScheduleIr(
        family="nested_2x3",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): dm, sc.ValId(1): dm},
        body=(outer,),
    )
    ve = work.Ve("op:0", 2048, 2, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=64)
    visa = VisaIr(function="nested_2x3", chips=1, ops={sc.OpId(0): OpWork(items=(ve,))})
    env = Envelope((AxisRange("A", range(2, 3)), AxisRange("B", range(3, 4))))
    prog = build_program(sched, visa, env, mach)
    tbl = prog.parameters.op_costs[sc.OpId(0)]
    d_unhoisted = tbl[(1, 0, 0, False)][0].duration_ticks
    d_hoisted = tbl[(1, 0, 0, True)][0].duration_ticks
    unit_d = duration(ve, MemoryContention.UNCONTENDED, mach).upper.nanoseconds
    assert abs(d_unhoisted - 6 * unit_d) <= 2
    assert abs(d_hoisted - 2 * unit_d) <= 2


def test_check7_exp8_fold_boundary_rf_carry_fails_inside_and_passes_outside() -> None:
    """EXP8: full-TRF [0,2), reader [2,3), producer [3,4) fails inside fold, passes outside."""
    lc = (dummy_lc(),)
    mc = (mt.DirectMethod(tu=work.ComputeUnit.MAIN),)

    def make_prog(sibling_in_fold: bool) -> tuple[Program, Solution]:
        fold_of = {
            sc.OpId(0): 0 if sibling_in_fold else None,
            sc.OpId(1): 0,
            sc.OpId(2): 0,
        }
        vars_p = Variables(
            (sc.OpId(0), sc.OpId(1), sc.OpId(2)),
            SequenceVars(
                {0: (64,)},
                frozenset(),
                {sc.OpId(0): 0, sc.OpId(1): 0, sc.OpId(2): 1},
                fold_of,
                inner_shift=frozenset({sc.OpId(2)}),
                fold_min_trips={(0, 64): 4},
            ),
            TensorVars({sc.OpId(0): lc, sc.OpId(1): lc, sc.OpId(2): lc}, ()),
            MethodVars({sc.OpId(0): mc, sc.OpId(1): mc, sc.OpId(2): mc}),
        )

        def t_k(oid: int):
            return (64, 0, 0, False) if fold_of[sc.OpId(oid)] is not None else (0, 0, 0, False)

        params = Parameters(
            (Shape((("R", 256),)),),
            {
                sc.OpId(0): {t_k(0): (make_cost(2, output=work.Memory(trf=65536)),)},
                sc.OpId(1): {t_k(1): (make_cost(1),)},
                sc.OpId(2): {t_k(2): (make_cost(1, output=work.Memory(trf=16384)),)},
            },
            {},
            (10,),
            {int(ResourceId.TRF): 65536},
        )
        trf_cap = Capacity(
            int(ResourceId.TRF),
            0,
            65536,
            (
                Demand(0, Span(0, (0,)), 65536),
                Demand(2, Span(2, (2, 1), wrap=True), 16384),
            ),
            True,
        )
        prec = Precedence(2, 1, None, 0, ShiftScope.BOTH, rf_war=True)
        # Force exact timing: op0 [0,2), op1 [2,3), op2 [3,4), shift[2]=1
        prog = Program(
            vars_p,
            params,
            (prec, trf_cap),
            Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(4),)),
        )
        sol = Solution(
            SequenceSol(
                {0: 64},
                {0: False, 1: False, 2: False},
                {0: 0, 1: 0, 2: 1},
                (ShapeTiming(0, 4, {0: 0, 1: 2, 2: 3}, {0: 2, 1: 3, 2: 4}),),
                ranks={(): (0, 1, 2)},
            ),
            TensorSol({0: 0, 1: 0, 2: 0}, {}),
            MethodSol({0: 0, 1: 0, 2: 0}),
        )
        return prog, sol

    # Inside fold: full-TRF sibling [0,2) collides with live incoming carry [L=0, b_read=3) -> FAIL!
    prog_in, sol_in = make_prog(sibling_in_fold=True)
    res_in = check_solution(prog_in, sol_in)
    assert isinstance(res_in, Err)
    assert any(v.rule == "Capacity" for v in res_in.error.items)
    solved_in = solve_program(prog_in, budget=2.0)
    assert isinstance(solved_in, Optimal)
    assert solved_in.solution.sequence.shifts[2] == 0

    prog_out, sol_out = make_prog(sibling_in_fold=False)
    assert isinstance(check_solution(prog_out, sol_out), Ok)
    solved_out = solve_program(prog_out, budget=2.0)
    assert isinstance(solved_out, Optimal)
    assert isinstance(check_solution(prog_out, solved_out.solution), Ok)


def test_synthetic_216k_hol_regression_matches_enumeration() -> None:
    """216k HOL regression: swap-first when ready, load-first when late, dependency honored."""
    lc = (dummy_lc(),)
    mc = (mt.DirectMethod(tu=work.ComputeUnit.MAIN),)

    def solve_hol(
        d_pre: int, d_load: int, d_swap: int, d_comp: int, swap_dep_load0: bool
    ) -> tuple[int, tuple[int, ...]]:
        has_pre = d_pre > 0
        oids = (sc.OpId(0), sc.OpId(1), sc.OpId(2), sc.OpId(3)) + ((sc.OpId(4),) if has_pre else ())
        op_costs = {
            sc.OpId(0): {(0, 0, 0, False): (make_cost(d_load, frozenset({ResourceId.TDMA})),)},
            sc.OpId(1): {(0, 0, 0, False): (make_cost(d_load, frozenset({ResourceId.TDMA})),)},
            sc.OpId(2): {(0, 0, 0, False): (make_cost(d_swap, frozenset({ResourceId.TDMA})),)},
            sc.OpId(3): {(0, 0, 0, False): (make_cost(d_comp, frozenset({ResourceId.MAIN})),)},
        }
        if has_pre:
            op_costs[sc.OpId(4)] = {
                (0, 0, 0, False): (make_cost(d_pre, frozenset({ResourceId.MAIN})),)
            }
        precs = [Precedence(2, 3, None, 0, ShiftScope.NONE)]
        if has_pre:
            precs.append(Precedence(4, 2, None, 0, ShiftScope.NONE))
        if swap_dep_load0:
            precs.append(Precedence(0, 2, None, 0, ShiftScope.NONE))
        tdma_dems = (
            Demand(0, Span(0, (0,)), 1),
            Demand(1, Span(1, (1,)), 1),
            Demand(2, Span(2, (2,)), 1),
        )
        main_dems = (Demand(3, Span(3, (3,)), 1),) + (
            (Demand(4, Span(4, (4,)), 1),) if has_pre else ()
        )
        hor = d_pre + 2 * d_load + d_swap + d_comp + 100
        prog = Program(
            Variables(
                oids,
                SequenceVars({}, frozenset(), {o: 0 for o in oids}, {o: None for o in oids}),
                TensorVars({o: lc for o in oids}, ()),
                MethodVars({o: mc for o in oids}),
            ),
            Parameters(
                (Shape((("R", 1),)),),
                op_costs,
                {},
                (hor,),
                {int(ResourceId.TDMA): 1, int(ResourceId.MAIN): 1},
            ),
            (
                *precs,
                Capacity(int(ResourceId.TDMA), 0, 1, tdma_dems, False),
                Capacity(int(ResourceId.MAIN), 0, 1, main_dems, False),
            ),
            Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(1000),)),
        )
        out = solve_program(prog, budget=2.0)
        assert isinstance(out, Optimal)
        assert isinstance(check_solution(prog, out.solution), Ok)
        rank_ord = out.solution.sequence.ranks[()]
        tdma_ord = tuple(o for o in rank_ord if o in (0, 1, 2))
        return out.solution.sequence.timings[0].period, tdma_ord

    # Case 1: Ready swap vs two ready 108k loads + 250k compute chain hiding both loads!
    # Load-first makespan: 108k + 108k + 10k + 250k = 476,000.
    # Swap-first makespan: max(10k + 250k, 10k + 108k + 108k) = 260,000 -> saves 216,000 cycles!
    p1, ord1 = solve_hol(
        d_pre=0, d_load=108_000, d_swap=10_000, d_comp=250_000, swap_dep_load0=False
    )
    assert p1 == 260_000
    assert ord1[0] == 2
    assert 476_000 - p1 == 216_000

    # Case 2: Late-ready swap (pre=220k -> swap=10k -> comp=50k):
    # Load-first: loads finish at 216k <= 220k, swap [220k,230k], comp [230k,280k] -> 280,000!
    # Swap-first: swap [220k,230k], loads [230k,446k] -> 446,000! Load-first wins!
    p2, ord2 = solve_hol(
        d_pre=220_000, d_load=108_000, d_swap=10_000, d_comp=50_000, swap_dep_load0=False
    )
    assert p2 == 280_000
    assert ord2[2] == 2

    p3, ord3 = solve_hol(
        d_pre=0, d_load=108_000, d_swap=10_000, d_comp=150_000, swap_dep_load0=True
    )
    assert p3 == 268_000
    assert ord3 == (0, 2, 1)


def test_exhaustive_small_integer_rank_matches_brute_force_enumeration() -> None:
    """Exhaustive <=6-op multi-shape enumeration matches CP-SAT feasibility and exact objective."""
    lc = (dummy_lc(),)
    mc = (mt.DirectMethod(tu=work.ComputeUnit.MAIN),)
    # 5 ops across 2 shapes sharing TDMA(0,1,2) and MAIN(3,4), with dep 0->3 and 2->4.
    durs_s0 = {0: 3, 1: 4, 2: 2, 3: 5, 4: 4}
    durs_s1 = {0: 6, 1: 2, 2: 5, 3: 3, 4: 6}
    eng_of = {
        0: ResourceId.TDMA,
        1: ResourceId.TDMA,
        2: ResourceId.TDMA,
        3: ResourceId.MAIN,
        4: ResourceId.MAIN,
    }
    deps = ((0, 3), (2, 4))

    def eval_perm(perm: tuple[int, ...], durs: dict[int, int]) -> int | None:
        pos = {o: i for i, o in enumerate(perm)}
        for u, v in deps:
            if pos[u] > pos[v]:
                return None
        end_of: dict[int, int] = {}
        eng_free: dict[ResourceId, int] = {ResourceId.TDMA: 0, ResourceId.MAIN: 0}
        for o in perm:
            ready = max((end_of[u] for u, v in deps if v == o), default=0)
            st = max(ready, eng_free[eng_of[o]])
            en = st + durs[o]
            end_of[o] = en
            eng_free[eng_of[o]] = en
        return max(end_of.values())

    tgt0, tgt1, scale = 10, 12, 1000
    best_z = 10**9
    for perm in itertools.permutations(range(5)):
        p0 = eval_perm(perm, durs_s0)
        p1 = eval_perm(perm, durs_s1)
        if p0 is None or p1 is None:
            continue
        z0 = (p0 * scale + tgt0 - 1) // tgt0
        z1 = (p1 * scale + tgt1 - 1) // tgt1
        best_z = min(best_z, max(z0, z1))

    oids = tuple(sc.OpId(i) for i in range(5))
    prog = Program(
        Variables(
            oids,
            SequenceVars({}, frozenset(), {o: 0 for o in oids}, {o: None for o in oids}),
            TensorVars({o: lc for o in oids}, ()),
            MethodVars({o: mc for o in oids}),
        ),
        Parameters(
            (Shape((("R", 1),)), Shape((("R", 2),))),
            {
                sc.OpId(i): {
                    (0, 0, 0, False): (
                        make_cost(durs_s0[i], frozenset({eng_of[i]})),
                        make_cost(durs_s1[i], frozenset({eng_of[i]})),
                    )
                }
                for i in range(5)
            },
            {},
            (40, 40),
            {int(ResourceId.TDMA): 1, int(ResourceId.MAIN): 1},
        ),
        (
            *(Precedence(u, v, None, 0, ShiftScope.NONE) for u, v in deps),
            Capacity(
                int(ResourceId.TDMA),
                0,
                1,
                tuple(Demand(i, Span(i, (i,)), 1) for i in (0, 1, 2)),
                False,
            ),
            Capacity(
                int(ResourceId.TDMA),
                1,
                1,
                tuple(Demand(i, Span(i, (i,)), 1) for i in (0, 1, 2)),
                False,
            ),
            Capacity(
                int(ResourceId.MAIN),
                0,
                1,
                tuple(Demand(i, Span(i, (i,)), 1) for i in (3, 4)),
                False,
            ),
            Capacity(
                int(ResourceId.MAIN),
                1,
                1,
                tuple(Demand(i, Span(i, (i,)), 1) for i in (3, 4)),
                False,
            ),
        ),
        Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD,
            (Duration.from_ticks(tgt0), Duration.from_ticks(tgt1)),
            scale=scale,
        ),
    )
    out = solve_program(prog, budget=3.0)
    assert isinstance(out, Optimal)
    assert isinstance(check_solution(prog, out.solution), Ok)
    assert round(out.primal * scale) == best_z


def test_certify_rejects_reversed_rf_pair_without_reorder_and_mutation_matrix() -> None:
    """Single-field mutation matrix and reversed RF pair without `Reorder` fail with exact rules."""
    mach = Machine()
    dm = make_dm_layout("R", 16, cols=64)
    trf = sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Broadcast(size=32),
        lane=mp.Broadcast(size=1),
        element=mp.Pair(left=mp.Symbol(symbol="R", size=16), right=mp.Symbol(symbol="C", size=64)),
    )
    op0 = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        params=(sc.TensorParam(tensor=trf),),
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        params=(sc.TensorParam(tensor=trf),),
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(2),),
    )
    sched = sc.ScheduleIr(
        family="rf_pair",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1), sc.ValId(2)),
        values={sc.ValId(0): dm, sc.ValId(1): trf, sc.ValId(2): trf},
        body=(op0, op1),
    )
    visa = VisaIr(function="rf_pair", chips=1, ops={})
    env = Envelope((AxisRange("R", range(16, 17)),))
    res = solve_region(sched, visa, env, mach, Duration(2_000_000))
    assert isinstance(res, RegionSolved)

    def run_cert(
        deriv: tuple[rw.Rewrite, ...], sol: Solution, target_ir: sc.ScheduleIr
    ) -> Result[Certified, Violations]:
        leaf = LeafProof(env, deriv, sol, res.corner_targets)
        cert = Certificate(leaf, res.dual_lower, res.primal_upper, res.pruned)
        out = (
            CertOptimal(target_ir, res.primal_upper, cert)
            if res.optimal
            else CertBounded(target_ir, RegretBound(res.dual_lower, res.primal_upper), cert)
        )
        return certify(out, sched, visa, env, mach)

    # Baseline certifies cleanly!
    assert isinstance(run_cert(res.derivation, res.solution, res.schedule), Ok)

    # 1) Mutate rank in Solution (reversed RF pair with NO Reorder in derivation) -> CertifyBind!
    no_reorder_deriv = tuple(st for st in res.derivation if not isinstance(st, rw.Reorder))
    no_reorder_ir = rw.replay(sched, no_reorder_deriv, mach, {"R": 16})
    assert isinstance(no_reorder_ir, Ok)
    rev_rank_sol = replace(
        res.solution,
        sequence=replace(res.solution.sequence, ranks={(): (1, 0)}),
    )
    c_rf = run_cert(no_reorder_deriv, rev_rank_sol, no_reorder_ir.value.value)
    assert isinstance(c_rf, Err)
    assert any(v.rule in ("CertifyBind", "Rank") for v in c_rf.error.items)

    # 2) Mutate method in Solution -> CertifyBind / Duration!
    bad_method_sol = replace(
        res.solution,
        method=MethodSol(
            {0: 0, 1: 0},
            selected_methods={
                0: mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                1: mt.DirectMethod(tu=work.ComputeUnit.SUB),
            },
        ),
    )
    c_m = run_cert(res.derivation, bad_method_sol, res.schedule)
    assert isinstance(c_m, Err)
    assert any(v.rule == "CertifyBind" for v in c_m.error.items)

    # 3) Mutate shift in Solution -> Domain / CertifyBind!
    bad_shift_sol = replace(
        res.solution,
        sequence=replace(res.solution.sequence, shifts={0: 1, 1: 0}),
    )
    c_sh = run_cert(res.derivation, bad_shift_sol, res.schedule)
    assert isinstance(c_sh, Err)
    assert any(v.rule in ("Domain", "CertifyBind") for v in c_sh.error.items)

    # 4) Mutate layout in Solution -> CertifyBind!
    bad_layout_sol = replace(
        res.solution,
        tensor=TensorSol(
            res.solution.tensor.layouts,
            res.solution.tensor.edges,
            selected_layouts={0: dm, 1: trf},
        ),
    )
    c_lay = run_cert(res.derivation, bad_layout_sol, res.schedule)
    assert isinstance(c_lay, Err)
    assert any(v.rule == "CertifyBind" for v in c_lay.error.items)

    # 5) Mutate extra edge_start in Solution -> EdgeTiming!
    t0 = res.solution.sequence.timings[0]
    bad_edge_sol = replace(
        res.solution,
        sequence=replace(
            res.solution.sequence,
            timings=(replace(t0, edge_starts={0: 0}),),
        ),
    )
    c_es = run_cert(res.derivation, bad_edge_sol, res.schedule)
    assert isinstance(c_es, Err)
    assert any(v.rule == "EdgeTiming" for v in c_es.error.items)

    # 6) Mutate inserted group (extra unexpected InsertTransfer in derivation) -> CertifyBind!
    extra_ins = rw.InsertTransfer(
        sc.ValId(0),
        (sc.OpId(0),),
        sc.ValId(99),
        dm,
        mt.DirectMethod(tu=work.ComputeUnit.SUB),
    )
    ins_deriv = (extra_ins, *no_reorder_deriv)
    ins_rep = rw.replay(sched, ins_deriv, mach, {"R": 16})
    assert isinstance(ins_rep, Ok)
    c_ins = run_cert(ins_deriv, res.solution, ins_rep.value.value)
    assert isinstance(c_ins, Err)
    assert any(v.rule == "CertifyBind" for v in c_ins.error.items)


def test_derivation_emits_exact_witnessed_rank_including_identity() -> None:
    """`lower_derivation` emits literal witnessed rank via `Reorder` and rejects cycles."""
    mach = Machine()
    dm = make_dm_layout("R", 16, cols=64)
    op0 = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(1),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(2),),
    )
    sched = sc.ScheduleIr(
        family="id_rank",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): dm, sc.ValId(1): dm, sc.ValId(2): dm},
        body=(op0, op1),
    )
    ve = work.Ve("op:0", 2048, 2, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=64)
    visa = VisaIr(
        function="id_rank", chips=1, ops={sc.OpId(0): OpWork((ve,)), sc.OpId(1): OpWork((ve,))}
    )
    env = Envelope((AxisRange("R", range(16, 17)),))
    prog = build_program(sched, visa, env, mach)
    out = solve_program(prog, budget=2.0)
    assert isinstance(out, Optimal)
    assert out.solution.sequence.ranks[()] == (0, 1)

    d_ok = lower_derivation(sched, prog, out.solution, mach, {"R": 16})
    assert isinstance(d_ok, Ok)
    reorders = [st for st in d_ok.value.steps if isinstance(st, rw.Reorder)]
    assert any(
        tuple(o for o in r.order if o in (sc.OpId(0), sc.OpId(1))) == (sc.OpId(0), sc.OpId(1))
        for r in reorders
    )

    # Illegal rank (1 before 0, violating SSA 0 -> 1) MUST REJECT, NEVER repair!
    bad_rank = replace(
        out.solution,
        sequence=replace(out.solution.sequence, ranks={(): (1, 0)}),
    )
    d_bad = lower_derivation(sched, prog, bad_rank, mach, {"R": 16})
    assert isinstance(d_bad, Err)
    assert d_bad.error.rule == "Reorder"
