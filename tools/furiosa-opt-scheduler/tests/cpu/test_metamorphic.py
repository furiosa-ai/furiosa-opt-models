"""Metamorphic invariants and P0/P1 soundness regression tests for the scheduler."""

from __future__ import annotations

from dataclasses import replace

import pytest

from furiosa_opt_scheduler import cost
from furiosa_opt_scheduler.cost import Floor, Resource, Shape
from furiosa_opt_scheduler.ir import ScheduleIr, VisaIr, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Pair, Scalar, Symbol
from furiosa_opt_scheduler.ir.schedule import At, Dma, Each, Index, IteratorKind, Operand, Run, Tu
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, HbmTensor
from furiosa_opt_scheduler.machine import (
    Compiler,
    Duration,
    Interval,
    Machine,
    MemoryContention,
    Overhead,
)
from furiosa_opt_scheduler.optimization import (
    CspAllowed,
    CspCapacity,
    CspDemand,
    CspDuration,
    CspOptimal,
    CspPrecedence,
    CspSpec,
    ObjectiveMetric,
    solve_csp,
)
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import (
    AxisRange,
    Bounded,
    FloorLevel,
    FloorStage,
    InvariantViolation,
    Optimal,
    RelaxSpec,
    Target,
    Unknown,
    analyze,
    hierarchy,
    relax,
    solve,
)
from furiosa_opt_scheduler.search import certify as verify
from furiosa_opt_scheduler.search.analyze import check_hierarchy, counterfactual_gain
from furiosa_opt_scheduler.search.certify import check_assignment
from furiosa_opt_scheduler.search.program import (
    Assignment,
    Axis,
    Choice,
    ChoiceId,
    Objective,
    Operation,
    OperationChoice,
    OperationId,
    Parameters,
    Program,
    ShapeTiming,
    Tensor,
    TensorId,
    Variables,
    build,
    law,
)
from furiosa_opt_scheduler.search.program.assignment import modulo_bounds
from furiosa_opt_scheduler.search.solver import RegionOutcome, RegionSolution, partition

ONE = Broadcast(size=1)
READ = work.HbmDirection.READ
PAR = IteratorKind.PARALLEL


def dm_tensor(name: str, elems: int, scalar: Scalar = Scalar.BF16) -> DmTensor:
    return DmTensor(
        name=name,
        scalar=scalar,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Broadcast(size=elems),
    )


def test_relax_capacity_monotone() -> None:
    """Relaxing a resource capacity limit never worsens the exact optimal period."""
    durs = (
        CspDuration("d0", 0, 0, ((0, 10),)),
        CspDuration("d1", 1, 0, ((0, 12),)),
        CspDuration("d2", 2, 0, ((0, 15),)),
    )
    dems = (CspDemand(0, (0,), 2), CspDemand(1, (1,), 2), CspDemand(2, (2,), 1))
    periods: list[int] = []
    for limit in (2, 3, 4):
        spec = CspSpec(
            num_ops=3,
            num_shapes=1,
            choice_shift_max=((0,), (0,), (0,)),
            shape_floors=(10,),
            durations=durs,
            capacities=(CspCapacity("mem", 0, limit, dems),),
            budget_seconds=2.0,
        )
        res = solve_csp(spec)
        assert isinstance(res, CspOptimal)
        periods.append(res.shapes[0].period)
    assert periods[2] <= periods[1] <= periods[0]
    assert periods[2] < periods[0]


def test_add_constraint_monotone() -> None:
    """Adding precedence, capacity, or allowed laws never improves the exact optimum."""
    durs = (
        CspDuration("d0", 0, 0, ((0, 5), (1, 14))),
        CspDuration("d1", 1, 0, ((0, 8), (1, 11))),
        CspDuration("d2", 2, 0, ((0, 7), (1, 9))),
    )
    base = CspSpec(
        num_ops=3,
        num_shapes=1,
        choice_shift_max=((0, 0), (0, 0), (0, 0)),
        shape_floors=(5,),
        durations=durs,
        budget_seconds=2.0,
    )
    with_prec = replace(base, precedences=(CspPrecedence("p01", 0, 1, 0),))
    eng = CspCapacity(
        "eng", 0, 1, (CspDemand(0, (0,), 1), CspDemand(1, (1,), 1), CspDemand(2, (2,), 1))
    )
    with_cap = replace(with_prec, capacities=(eng,))
    with_allow = replace(with_cap, allowed=(CspAllowed("a0", (0,), tuples=((1,),)),))

    periods: list[int] = []
    for spec in (base, with_prec, with_cap, with_allow):
        res = solve_csp(spec)
        assert isinstance(res, CspOptimal)
        periods.append(res.shapes[0].period)
    assert periods[0] <= periods[1] <= periods[2] <= periods[3]
    assert periods[3] > periods[0]


def test_unknown_blocks_optimality(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Unknown topology in disjunctive search lowers dual_lower and blocks Optimal."""
    pos = (Index(var="r"), Index(var="n"))
    runs = (
        Run(
            bind="w",
            op="LoadWt",
            named="lw",
            position=pos,
            operands=(),
            output="w",
            axes=(("Out", PAR),),
            dma=Dma.TENSOR,
        ),
        Run(
            bind="y",
            op="Matmul",
            named="mm",
            position=pos,
            operands=(Operand(name="w"),),
            output="y",
            axes=(("Row", PAR), ("Out", PAR)),
            tu=Tu.MAIN,
        ),
    )
    inner = Each(
        axis="Out", tile=32, count="outs", var="n", carry="acc",
        bind="in_o", init="acc", result="y", body=runs,
    )  # fmt: skip
    outer = Each(
        axis="Row", tile=32, count="rows", var="r", carry="acc",
        bind="out_o", init="acc", result="in_o", body=(inner,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unk",
        chips=1,
        counts=(("Row", "rows", 32), ("Out", "outs", 32)),
        tensors=(dm_tensor("w", 4096), dm_tensor("y", 4096)),
        body=(outer,),
    )
    visa = VisaIr(
        "unk",
        1,
        work.Graph(
            (
                work.Hbm("lw", 4 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    m = Machine()
    real_solve = partition.solve_region
    calls = 0

    def mixed_solve(prog: Program, budget: Duration) -> RegionOutcome:
        nonlocal calls
        calls += 1
        if calls == 2:
            return Unknown(lower_bound=0.75)
        return real_solve(prog, budget)

    monkeypatch.setattr(partition, "solve_region", mixed_solve)
    out = solve(sched, visa, partition.pg.Envelope(()), m, Duration.parse("2s"))
    assert calls >= 2
    assert isinstance(out, Bounded) and not isinstance(out, Optimal)
    assert out.certificate.dual_lower <= 0.75 + 1e-9
    assert out.objective.lower == out.certificate.dual_lower

    def always_unk(_p: Program, _b: Duration) -> RegionOutcome:
        return Unknown(lower_bound=0.6)

    monkeypatch.setattr(partition, "solve_region", always_unk)
    all_unk = solve(sched, visa, partition.pg.Envelope(()), m, Duration.parse("2s"))
    assert isinstance(all_unk, Unknown) and all_unk.lower_bound == 0.6


def test_floor_invariant_debt_and_fit() -> None:
    """Physical cost.floor() is strictly invariant to Compiler debt and calibrated rates."""
    run = Run(bind="y", op="Op", named="op0", position=(), operands=(), output="y")
    sched = ScheduleIr(
        family="fl", chips=1, counts=(), tensors=(dm_tensor("y", 1024),), body=(run,)
    )
    visa = VisaIr(
        "fl",
        1,
        work.Graph(
            (
                work.Hbm("op0", 32 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("op0", 5 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("op0", 10**9, 2, work.ComputeUnit.MAIN),
                work.Link("op0", 2 * 1024 * 1024, 1, work.LinkKind.PCIE),
            ),
            (),
        ),
    )
    shape = Shape(())
    m_base = Machine()
    m_slow = m_base.with_rates((200e9, 100e9, 150e9, 100e12, 50e12))
    fl_base = cost.floor(sched, visa, shape, m_base)
    assert cost.floor(sched, visa, shape, m_slow) == fl_base

    debt = Compiler("debt", sram_reserve=0.4, extra_sync=Overhead(Duration(25.0), Duration(2.0)))
    env = partition.pg.Envelope(())
    p_ideal = build(sched, visa, env, Target(m_base, Compiler()))
    p_debt = build(sched, visa, env, Target(m_base, debt))
    assert p_debt.objective.shape_floors == p_ideal.objective.shape_floors
    tl_slow = cost.estimate(sched, shape, m_slow, visa=visa)
    tl_base = cost.estimate(sched, shape, m_base, visa=visa)
    assert tl_slow.total != tl_base.total
    tl_debt = cost.estimate(sched, shape, m_base, visa=visa, compiler=debt)
    assert tl_debt.compiler_gap > Duration.ZERO


def test_modulo_zero_tamper_rejected() -> None:
    """Tampering nonzero-shift prologue/epilogue to zero is rejected by verify()."""
    pl = (Index(var="l"),)
    runs = (
        Run(bind="w", op="Load", named="lw", position=pl, operands=(), output="w", dma=Dma.TENSOR),
        Run(
            bind="y",
            op="MM",
            named="mm",
            position=pl,
            operands=(Operand(name="w"),),
            output="y",
            tu=Tu.MAIN,
        ),
    )
    loop = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="y",
        bind="out", init="y", result="y", body=runs,
    )  # fmt: skip
    sched = ScheduleIr(
        family="mod",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(dm_tensor("w", 4096), dm_tensor("y", 4096)),
        body=(loop,),
    )
    visa = VisaIr(
        "mod",
        1,
        work.Graph(
            (
                work.Hbm("lw", 40 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 4 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    m, env = Machine(), partition.pg.Envelope(())
    out = solve(sched, visa, env, m, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, visa, env, m), Ok)

    reg = out.certificate.regimes[0]
    assert any(dec.shift > 0 for dec in reg.assignment.operations)
    st0 = reg.assignment.shapes[0]
    assert st0.prologue > Duration.ZERO or st0.epilogue > Duration.ZERO

    zeroed = replace(st0, prologue=Duration.ZERO, epilogue=Duration.ZERO)
    tampered_reg = replace(reg, assignment=replace(reg.assignment, shapes=(zeroed,)))
    tampered = replace(out, certificate=replace(out.certificate, regimes=(tampered_reg,)))
    checked = verify(tampered, sched, visa, env, m)
    assert isinstance(checked, Err) and "modulo" in checked.error.site


def test_floor_violation_not_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Contradictory floor bounds return Err(InvariantViolation) instead of clamping."""
    f0 = FloorStage(FloorLevel.PHYSICAL, Duration(100.0), Duration(100.0), True)
    f1 = FloorStage(FloorLevel.PRECEDENCE, Duration(120.0), Duration(130.0), False)
    f2 = FloorStage(FloorLevel.ENGINES, Duration(120.0), Duration(130.0), False)
    f3 = FloorStage(FloorLevel.MEMORY, Duration(120.0), Duration(130.0), False)
    f4_bad = FloorStage(FloorLevel.ALLOWED, Duration(90.0), Duration(90.0), True)
    res = check_hierarchy((f0, f1, f2, f3, f4_bad))
    assert isinstance(res, Err) and isinstance(res.error, InvariantViolation)

    inverted = FloorStage(FloorLevel.PRECEDENCE, Duration(150.0), Duration(100.0), False)
    f4_hi = FloorStage(FloorLevel.ALLOWED, Duration(150.0), Duration(160.0), False)
    res_inv = check_hierarchy((f0, inverted, f2, f3, f4_hi))
    assert isinstance(res_inv, Err) and res_inv.error.site == "precedence"

    run = Run(bind="y", op="Op", named="op0", position=(), operands=(), output="y")
    sched = ScheduleIr(
        family="hv", chips=1, counts=(), tensors=(dm_tensor("y", 1024),), body=(run,)
    )
    visa = VisaIr(
        "hv", 1, work.Graph((work.Hbm("op0", 32 * 1024 * 1024, 256, READ, work.Engine.TDMA),), ())
    )

    def fake_stage(
        _p: Program, _l: tuple[law.Law, ...], _b: Duration, level: FloorLevel
    ) -> Ok[FloorStage]:
        return Ok(FloorStage(level, Duration(1.0), Duration(1.0), True))

    monkeypatch.setattr(analyze, "solve_stage", fake_stage)
    h_res = hierarchy(sched, visa, Shape(()), Machine(), Duration.parse("1s"))
    assert isinstance(h_res, Err) and isinstance(h_res.error, InvariantViolation)


def test_solve_stage_quantization_lower_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optimal single-shape stage uses quantized dual lower bound without false violations."""
    run = Run(bind="y", op="Op", named="op0", position=(), operands=(), output="y")
    sched = ScheduleIr(
        family="qb", chips=1, counts=(), tensors=(dm_tensor("y", 1024),), body=(run,)
    )
    visa = VisaIr(
        "qb", 1, work.Graph((work.Hbm("op0", 32 * 1024 * 1024, 256, READ, work.Engine.TDMA),), ())
    )
    stage_idx = 0

    def fake_region(prog: Program, _budget: Duration) -> RegionOutcome:
        nonlocal stage_idx
        stage_idx += 1
        tgt = prog.objective.target_duration(0).microseconds
        period_us = tgt * (4.4998 if stage_idx == 1 else 4.4991)
        shape_t = ShapeTiming(0, Duration(period_us), (Duration.ZERO,), (Duration(period_us),))
        assign = Assignment((), (), (OperationChoice(0, ChoiceId(0), 0),), (), (shape_t,))
        return RegionSolution(assign, dual_lower=4.5, primal_upper=4.5, optimal=True)

    monkeypatch.setattr(analyze.ad, "solve_region", fake_region)
    h_res = hierarchy(sched, visa, Shape(()), Machine(), Duration.parse("1s"))
    assert isinstance(h_res, Ok)
    primal = h_res.value.primal
    assert primal is not None
    for st in h_res.value.stages:
        assert st.upper is not None and st.lower <= st.upper
        assert st.lower <= primal


def test_counterfactual_unknown_gain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown counterfactual solve yields gain=None; bounded returns exact interval."""
    base = FloorStage(FloorLevel.ALLOWED, Duration(100.0), Duration(120.0), False)
    rel_unk = FloorStage(FloorLevel.ALLOWED, Duration(40.0), None, False)
    assert counterfactual_gain(base, rel_unk) is None
    assert counterfactual_gain(rel_unk, base) is None

    rel_bnd = FloorStage(FloorLevel.ALLOWED, Duration(70.0), Duration(85.0), False)
    assert counterfactual_gain(base, rel_bnd) == Interval(Duration(15.0), Duration(50.0))

    base_ov = FloorStage(FloorLevel.ALLOWED, Duration(80.0), Duration(120.0), False)
    rel_ov = FloorStage(FloorLevel.ALLOWED, Duration(70.0), Duration(95.0), False)
    assert counterfactual_gain(base_ov, rel_ov) == Interval(Duration(0.0), Duration(50.0))

    run = Run(bind="y", op="Op", named="op0", position=(), operands=(), output="y")
    sched = ScheduleIr(
        family="cf", chips=1, counts=(), tensors=(dm_tensor("y", 1024),), body=(run,)
    )
    visa = VisaIr(
        "cf", 1, work.Graph((work.Hbm("op0", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),), ())
    )
    real_solve = analyze.ad.solve_region
    seen = 0

    def unk_on_second(prog: Program, budget: Duration) -> RegionOutcome:
        nonlocal seen
        seen += 1
        return Unknown(lower_bound=0.5) if seen == 2 else real_solve(prog, budget)

    monkeypatch.setattr(analyze.ad, "solve_region", unk_on_second)
    cf = relax(sched, visa, partition.pg.Envelope(()), Machine(), RelaxSpec("dm2x", 2.0))
    assert seen == 2 and cf.gain is None and cf.relaxed.upper is None


def test_finite_latency_objective() -> None:
    """Finite-latency objective picks lower total time over smaller steady-state period."""
    common = CspSpec(
        num_ops=2,
        num_shapes=1,
        choice_shift_max=((0, 1), (0,)),
        shape_floors=(100,),
        durations=(
            CspDuration("d0", 0, 0, ((0, 80), (1, 120))),
            CspDuration("d1", 1, 0, ((0, 60),)),
        ),
        precedences=(CspPrecedence("p01", 0, 1, 0, distance=0),),
        budget_seconds=2.0,
        metric=ObjectiveMetric.STEADY_STATE_PERIOD,
        layers=2,
    )
    steady = solve_csp(common)
    finite = solve_csp(replace(common, metric=ObjectiveMetric.FINITE_EXECUTION_LATENCY, layers=2))
    assert isinstance(steady, CspOptimal) and isinstance(finite, CspOptimal)
    assert steady.choices == (1, 0) and steady.shifts == (1, 0)
    assert steady.shapes[0].period == 120
    assert finite.choices == (0, 0) and finite.shifts == (0, 0)
    assert finite.shapes[0].period == 140
    s_pro, s_epi = modulo_bounds(
        steady.shapes[0].period, steady.shapes[0].starts, steady.shapes[0].ends, steady.shifts
    )
    assert 2 * finite.shapes[0].period < s_pro + steady.shapes[0].period + s_epi


def test_circular_modulo_exact_wrap() -> None:
    """Circular modulo wrap admits boundary-crossing lifetime < period in CP-SAT and verify."""
    spec = CspSpec(
        num_ops=4,
        num_shapes=1,
        choice_shift_max=((1,), (0,), (0,), (0,)),
        shape_floors=(100,),
        durations=(
            CspDuration("d0", 0, 0, ((0, 20),)),
            CspDuration("d1", 1, 0, ((0, 20),)),
            CspDuration("d2", 2, 0, ((0, 60),)),
            CspDuration("d3", 3, 0, ((0, 20),)),
        ),
        precedences=(
            CspPrecedence("p01", 0, 1, 0, distance=0),
            CspPrecedence("p12", 1, 2, 0, distance=0),
            CspPrecedence("p20", 2, 0, 0, distance=1),
            CspPrecedence("p23", 2, 3, 0, distance=0),
        ),
        capacities=(
            CspCapacity(
                "dm",
                0,
                10,
                (
                    CspDemand(0, (0, 1), 10, wrap=True, operation=0),
                    CspDemand(2, (2,), 10, wrap=False, operation=2),
                ),
            ),
        ),
        budget_seconds=2.0,
    )
    res = solve_csp(spec)
    assert isinstance(res, CspOptimal)
    assert res.shifts == (1, 0, 0, 0)
    st = res.shapes[0]
    assert st.period == 100 and st.starts[0] == 80 and st.ends[1] == 20

    m, sh = Machine(), Shape(())
    fl = ((sh, Floor(Duration.from_ticks(100), Resource.HBM)),)
    ops = tuple(
        Operation(OperationId(i), f"op{i}", "Op", (), (), TensorId(i), (Tu.MAIN,)) for i in range(4)
    )
    tens = tuple(Tensor(TensorId(i), f"t{i}", OperationId(i), (), (), 16, False) for i in range(4))
    chs = tuple(
        (
            Choice(
                ChoiceId(0),
                Tu.MAIN,
                MemoryContention.UNCONTENDED,
                work.MemorySpace.DM,
                shift_max=int(i == 0),
            ),
        )
        for i in range(4)
    )
    params = Parameters(ops, tens, (Axis("Row", 1),), ("Main",), chs, fl, m)
    iv_ticks = (20, 20, 60, 20)
    laws = (
        *(
            law.Duration(
                f"d{i}", i, 0, ((0, Interval(Duration.from_ticks(t), Duration.from_ticks(t))),)
            )
            for i, t in enumerate(iv_ticks)
        ),
        law.Precedence("p01", 0, 1, 0, distance=0),
        law.Precedence("p12", 1, 2, 0, distance=0),
        law.Precedence("p20", 2, 0, 0, distance=1),
        law.Precedence("p23", 2, 3, 0, distance=0),
        law.Capacity(
            "dm",
            law.ResourceId.DM,
            0,
            10,
            (
                law.Demand(0, (0, 1), 10, wrap=True, operation=0),
                law.Demand(2, (2,), 10, wrap=False, operation=2),
            ),
        ),
    )
    pro, epi = modulo_bounds(st.period, st.starts, st.ends, res.shifts)
    assign = Assignment(
        tiles=(("Row", 1),),
        loop_order=("Row",),
        operations=tuple(OperationChoice(i, ChoiceId(0), res.shifts[i]) for i in range(4)),
        tensors=(),
        shapes=(
            ShapeTiming(
                shape=0,
                period=Duration.from_ticks(st.period),
                starts=tuple(Duration.from_ticks(v) for v in st.starts),
                ends=tuple(Duration.from_ticks(v) for v in st.ends),
                prologue=Duration.from_ticks(pro),
                epilogue=Duration.from_ticks(epi),
            ),
        ),
    )
    prog = Program(params, Variables((("Row", (1,)),)), laws, Objective(fl))
    assert check_assignment(prog, assign) is None


def test_interior_cegis_finds_optimum() -> None:
    """Interior CEGIS discovers an interior tile regime strictly better than both endpoints."""
    el = Pair(left=Symbol(symbol="Row", size=16), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    run = Run(
        bind="x",
        op="Load",
        named="lx",
        position=(Index(var="t"),),
        operands=(Operand(name="inp"),),
        output="x",
        type_args=("Tile{tile}",),
        axes=(("Row", PAR),),
        dma=Dma.TENSOR,
    )
    loop = Each(
        axis="Row", tile=16, count="rows", var="t", carry="inp",
        bind="out", init="inp", result="x", body=(run,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="cegis",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(hbm_in, dm_tensor("x", 1024)),
        body=(loop,),
    )
    visa = VisaIr(
        "cegis", 1, work.Graph((work.Hbm("lx", 1_400_000, 256, READ, work.Engine.TDMA),), ())
    )
    env = partition.pg.Envelope((AxisRange("Row", range(1, 65)),))
    m = Machine()
    out = solve(sched, visa, env, m, Duration.parse("5s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, visa, env, m), Ok)
    tiles = {dict(reg.assignment.tiles)["Row"] for reg in out.certificate.regimes}
    assert {16, 32, 64} <= tiles


def test_physics_floor_soundness() -> None:
    """First-order DPE/HBM/SRAM/Switch laws preserve `floor <= duration` and monotonicity."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED
    d_full = cost.duration(
        work.Dpe("d", 8 * 2048 * 512, Scalar.F8E4M3, work.ComputeUnit.MAIN, rows=8), uncont, m
    )
    d_pad = cost.duration(
        work.Dpe("d", 8 * 2048 * 512, Scalar.F8E4M3, work.ComputeUnit.MAIN, rows=4), uncont, m
    )
    assert d_pad.lower > d_full.lower

    s_16 = cost.duration(work.Sram("s", 4 * 1024 * 1024, 8, True, active_slices=16), uncont, m)
    s_64 = cost.duration(work.Sram("s", 4 * 1024 * 1024, 1, True), uncont, m)
    s_512 = cost.duration(work.Sram("s", 4 * 1024 * 1024, 8, True), uncont, m)
    assert s_16.lower > s_64.lower > s_512.lower
    s_b128 = cost.duration(work.Sram("s", 512 * 1024, 8, False, burst=128), uncont, m)
    s_b256 = cost.duration(work.Sram("s", 512 * 1024, 8, False, burst=256), uncont, m)
    assert s_b128.lower > s_b256.lower

    nbytes = 16 * 1024 * 1024
    h_1cl = cost.duration(work.Hbm("h", nbytes, 256, READ, work.Engine.TDMA, 1, 4, 256), uncont, m)
    h_2cl_4pe = cost.duration(
        work.Hbm("h", nbytes, 256, READ, work.Engine.TDMA, 2, 4, 256), uncont, m
    )
    h_8pe_32sl = cost.duration(
        work.Hbm("h", nbytes, 256, READ, work.Engine.TDMA, 2, 8, 256), uncont, m
    )
    h_full = cost.duration(work.Hbm("h", nbytes, 256, READ, work.Engine.TDMA, 2, 8, 512), uncont, m)
    assert h_1cl.lower > h_2cl_4pe.lower > h_8pe_32sl.lower > h_full.lower

    h_rep8 = cost.duration(work.Hbm("h", 32768, 256, READ, work.Engine.TDMA, replicas=8), uncont, m)
    h_rep64 = cost.duration(
        work.Hbm("h", 32768, 256, READ, work.Engine.TDMA, replicas=64), uncont, m
    )
    assert h_rep64.lower > h_rep8.lower

    h_aln = cost.duration(
        work.Hbm("h", 5 * 1024 * 1024, 256, READ, work.Engine.TDMA, stride=655360), uncont, m
    )
    h_mis = cost.duration(
        work.Hbm("h", 5 * 1024 * 1024, 256, READ, work.Engine.TDMA, stride=665600), uncont, m
    )
    assert h_mis.lower > h_aln.lower

    h_32b = cost.duration(work.Hbm("h", 2048, 32, READ, work.Engine.TDMA), uncont, m)
    h_2kb = cost.duration(work.Hbm("h", 131072, 2048, READ, work.Engine.TDMA), uncont, m)
    assert h_32b.lower > h_2kb.lower

    sw4 = cost.duration(work.Switch("w", 65536, 4, "bcast"), uncont, m)
    sw16 = cost.duration(work.Switch("w", 262144, 16, "bcast"), uncont, m)
    assert sw16.lower > sw4.lower

    run = Run(bind="x", op="Op", named="op", position=(), operands=(), output="x", tu=Tu.MAIN)
    sched = ScheduleIr(
        family="snd", chips=1, counts=(), tensors=(dm_tensor("x", 1024),), body=(run,)
    )
    items: tuple[work.Item, ...] = (
        work.Dpe("op", 8 * 2048 * 512, Scalar.F8E4M3, work.ComputeUnit.MAIN, rows=8),
        work.Hbm("op", nbytes, 32, READ, work.Engine.TDMA, 1, 4, 256, replicas=8, stride=665600),
    )
    for item in items:
        v = VisaIr("snd", 1, work.Graph((item,), ()))
        fl = cost.floor(sched, v, Shape(()), m)
        tl = cost.estimate(sched, Shape(()), m, visa=v)
        assert fl.duration <= tl.total.lower


def test_small_hbm_rw_transfer_bounded() -> None:
    """Single-burst `Hbm(RW)` stays `< 5 us` while multi-burst unaligned writes pay RMW."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED
    rw_4b = cost.duration(
        work.Hbm("slot_1", 4, 4, work.HbmDirection.RW, work.Engine.TDMA), uncont, m
    )
    rw_32b = cost.duration(
        work.Hbm("slot_8", 32, 32, work.HbmDirection.RW, work.Engine.TDMA), uncont, m
    )
    assert rw_4b.upper < Duration(5.0)
    assert rw_32b.upper < Duration(5.0)
    assert rw_4b.lower > Duration.ZERO

    unaligned = cost.duration(
        work.Hbm("bulk_u", 262144, 64, work.HbmDirection.WRITE, work.Engine.TDMA), uncont, m
    )
    aligned = cost.duration(
        work.Hbm("bulk_a", 262144, 256, work.HbmDirection.WRITE, work.Engine.TDMA), uncont, m
    )
    assert unaligned.lower > aligned.upper


def test_dm_port_contention_stretches_overlapped_dpe_sram() -> None:
    """Concurrent `TDMA` HBM->DM traffic stretches `Dpe`/`Sram` via `DM_PORT` capacity."""
    m = Machine()
    uncont, cont = MemoryContention.UNCONTENDED, MemoryContention.CONTENDED
    dpe = work.Dpe("mm", 4 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN)
    sram = work.Sram("sr", 4 * 1024 * 1024, 8, False)
    assert cost.duration(dpe, cont, m).lower > cost.duration(dpe, uncont, m).lower
    assert cost.duration(sram, cont, m).lower > cost.duration(sram, uncont, m).lower

    hbm = work.Hbm("lw", 48 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA)
    solo_v = VisaIr("solo", 1, work.Graph((dpe,), ()))
    both_v = VisaIr("both", 1, work.Graph((hbm, dpe), ()))
    solo_tl = cost.estimate(solo_v, Shape(()), m)
    both_tl = cost.estimate(both_v, Shape(()), m)
    dpe_both = next(sp for sp in both_tl.spans if sp.origin == "mm")
    assert dpe_both.end.midpoint > solo_tl.total.midpoint

    pos = (At(step=0),)
    sched = ScheduleIr(
        family="dm_port",
        chips=1,
        counts=(),
        tensors=(dm_tensor("w", 4096), dm_tensor("y", 4096)),
        body=(
            Run(
                bind="w",
                op="Load",
                named="lw",
                position=pos,
                operands=(),
                output="w",
                dma=Dma.TENSOR,
            ),
            Run(bind="y", op="MM", named="mm", position=pos, operands=(), output="y", tu=Tu.MAIN),
        ),
    )
    prog = partition.pg.build(sched, both_v, partition.pg.Envelope(()), m)
    dm_port_laws = [
        entry
        for entry in prog.laws
        if isinstance(entry, law.Capacity) and entry.resource == law.ResourceId.DM_PORT
    ]
    assert dm_port_laws and dm_port_laws[0].limit == 3
    out = solve(sched, both_v, partition.pg.Envelope(()), m, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, both_v, partition.pg.Envelope(()), m), Ok)


def test_hbm_multicast_hardware_fanout_and_chip_write_rate() -> None:
    """Hardware HBM multicast scales logarithmically in launch and writes at chip-wide TDMA rate."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED
    read = work.HbmDirection.READ
    b512 = cost.duration(
        work.Hbm("b512", 512, 512, read, work.Engine.TDMA, 2, 8, 512, replicas=512), uncont, m
    )
    assert b512.upper < Duration(10.0)
    b1 = cost.duration(
        work.Hbm("b1", 512, 512, read, work.Engine.TDMA, 2, 8, 512, replicas=1), uncont, m
    )
    b8 = cost.duration(
        work.Hbm("b8", 512, 512, read, work.Engine.TDMA, 2, 8, 512, replicas=8), uncont, m
    )
    b64 = cost.duration(
        work.Hbm("b64", 512, 512, read, work.Engine.TDMA, 2, 8, 512, replicas=64), uncont, m
    )
    assert b1.midpoint < b8.midpoint < b64.midpoint < b512.midpoint
    stage16 = cost.duration(
        work.Hbm("s16", 786432, 786432, read, work.Engine.TDMA, 2, 8, 512, replicas=16), uncont, m
    )
    assert Duration(8.0) < stage16.midpoint < Duration(16.0)
