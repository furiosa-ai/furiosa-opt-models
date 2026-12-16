"""Level 2 & 4-axis verification gates: soundness, floors, relative regret, CEGIS, SOTA."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from furiosa_opt_scheduler.cost import Engine, Floor, Resource, Shape, Span, Timeline
from furiosa_opt_scheduler.ir import RlIr, ScheduleIr, VisaIr, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Pair, Scalar, Symbol
from furiosa_opt_scheduler.ir.rl.schema import RlSchema
from furiosa_opt_scheduler.ir.schedule import (
    At,
    Branch,
    CapacityReason,
    Dma,
    Each,
    Index,
    IteratorKind,
    Operand,
    OpRole,
    Run,
    Tu,
)
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, HbmTensor, TrfTensor
from furiosa_opt_scheduler.ir.schedule.lower import merge_regime_tensors
from furiosa_opt_scheduler.machine import (
    Chip,
    Cluster,
    Duration,
    Interval,
    Machine,
    MemoryContention,
    Pe,
    Sram,
)
from furiosa_opt_scheduler.refine import diff, error, fit, measure
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import (
    AxisRange,
    AxisSwap,
    Bounded,
    BuildOptions,
    Certificate,
    Certified,
    Envelope,
    FloorLevel,
    Optimal,
    RegimeProof,
    RegionSolution,
    RegretBound,
    RelaxSpec,
    hierarchy,
    relax,
    solve,
    solve_region,
)
from furiosa_opt_scheduler.search import certify as verify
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
    fission,
    law,
    spacetime,
)
from furiosa_opt_scheduler.search.program.assignment import modulo_bounds
from furiosa_opt_scheduler.search.solver import lower_derivation

ONE, MIB = Broadcast(size=1), 1024 * 1024
READ, WRITE = work.HbmDirection.READ, work.HbmDirection.WRITE
PAR, RED = IteratorKind.PARALLEL, IteratorKind.REDUCTION


def dm(name: str, elems: int, scalar: Scalar = Scalar.BF16, axis: str | None = None) -> DmTensor:
    cl, sl, rem = (
        (Broadcast(size=2), Broadcast(size=256), elems // 512)
        if elems >= 262_144 and elems % 512 == 0
        else (ONE, ONE, elems)
    )
    el = (
        Pair(left=Symbol(symbol=axis, size=1), right=Broadcast(size=rem))
        if axis
        else Broadcast(size=rem)
    )
    return DmTensor(name=name, scalar=scalar, chip=ONE, cluster=cl, slice=sl, element=el)


def trf(name: str, elems: int, scalar: Scalar = Scalar.F8E4M3) -> TrfTensor:
    return TrfTensor(
        name=name,
        scalar=scalar,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        lane=ONE,
        element=Broadcast(size=elems),
    )


def iv(lo: float, hi: float) -> Interval:
    return Interval(Duration(lo), Duration(hi))


def meas(
    device_us: float,
    noise_us: float = 1.0,
    windows: tuple[measure.WindowSample, ...] = (),
) -> measure.Measurement:
    cond = measure.Condition(2.0e9, 1, 3, 20, 1, "sha0")
    return measure.Measurement(
        Shape((("Row", 64),)),
        Duration(device_us),
        Duration(noise_us),
        Duration(0.2),
        Duration(0.1),
        cond,
        windows,
    )


def pick_ops(
    prog: Program,
    pred: Callable[[Operation, Choice], bool],
    shift_of: Callable[[Operation], int] | None = None,
) -> dict[str, tuple[int, int]]:
    """Selects the first choice matching `pred` for every operation in `prog`."""
    return {
        op.named: (
            int(next(c for c in prog.parameters.choices[i] if pred(op, c)).id),
            shift_of(op) if shift_of is not None else 0,
        )
        for i, op in enumerate(prog.parameters.operations)
    }


def make_witness(
    prog: Program,
    picks: dict[str, tuple[int, int]],
    order: tuple[str, ...],
    parallel: tuple[tuple[str, str], ...] = (),
) -> tuple[Assignment, float]:
    """Builds a valid concrete `Assignment` and regret bound for SOTA inclusion proofs."""
    ops = prog.parameters.operations
    by_name = {op.named: i for i, op in enumerate(ops)}
    n = len(ops)
    op_chs = tuple(
        OperationChoice(i, ChoiceId(picks[op.named][0]), picks[op.named][1])
        for i, op in enumerate(ops)
    )
    shifts = tuple(picks[op.named][1] for op in ops)
    durs = {(e.operation, e.shape): dict(e.table) for e in prog.laws if isinstance(e, law.Duration)}
    timings: list[ShapeTiming] = []
    worst = 0.0
    for s in range(len(prog.parameters.shapes)):
        st_ns, en_ns, cur = [0] * n, [0] * n, 0
        for idx, nm in enumerate(order):
            i = by_name[nm]
            d = math.ceil(durs[(i, s)][picks[nm][0]].upper.nanoseconds)
            par = idx > 0 and (order[idx - 1], nm) in parallel
            start = st_ns[by_name[order[idx - 1]]] if par else cur
            st_ns[i], en_ns[i], cur = start, start + d, max(cur, start + d)
        per = max(1, max(en_ns, default=0))
        pro, epi = modulo_bounds(per, st_ns, en_ns, shifts)
        fl = max(1, round(prog.objective.shape_floors[s][1].duration.nanoseconds))
        worst = max(worst, math.ceil(per * 1000 / fl) / 1000.0)
        timings.append(
            ShapeTiming(
                s,
                Duration.from_nanoseconds(per),
                tuple(Duration.from_nanoseconds(v) for v in st_ns),
                tuple(Duration.from_nanoseconds(v) for v in en_ns),
                Duration.from_nanoseconds(pro),
                Duration.from_nanoseconds(epi),
            )
        )
    tiles = tuple((ax, dom[0]) for ax, dom in prog.variables.tile_domains)
    return Assignment(
        tiles, tuple(a.name for a in prog.parameters.axes), op_chs, (), tuple(timings)
    ), worst


def with_regime(out: Optimal | Bounded, reg: RegimeProof) -> Optimal | Bounded:
    """Replaces the first regime proof in `out.certificate` for tampering tests."""
    cert = replace(out.certificate, regimes=(reg, *out.certificate.regimes[1:]))
    return replace(out, certificate=cert)


def assert_admitted(
    out_sched: ScheduleIr,
    base: ScheduleIr,
    visa: VisaIr,
    env: Envelope,
    machine: Machine,
    regimes: tuple[RegimeProof, ...],
    regret: float,
) -> None:
    """Asserts `verify()` admits a hand-constructed schedule and certificate as `Ok(Certified)`."""
    cert = Certificate(regimes, 1.0, regret, True, ())
    res = verify(Bounded(out_sched, RegretBound(1.0, regret), cert), base, visa, env, machine)
    assert isinstance(res, Ok) and isinstance(res.value, Certified)


def test_verify_soundness(fixtures_dir: Path) -> None:
    """`verify` accepts `solve()` output and rejects all 4 law, bound, and cover tamperings."""
    sched = ScheduleIr.model_validate_json((fixtures_dir / "schedule.json").read_text())
    v_res = VisaIr.load(fixtures_dir / "visa.json")
    assert isinstance(v_res, Ok)
    m, env = Machine(), Envelope((AxisRange("Row", range(32, 65)),))
    out = solve(sched, v_res.value, env, m, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_res.value, env, m), Ok)

    reg = out.certificate.regimes[0]
    st0 = reg.assignment.shapes[0]
    # 1. Duration tampering & 2. Precedence tampering
    bad_dur = replace(
        reg,
        assignment=replace(
            reg.assignment,
            shapes=(replace(st0, ends=(st0.starts[0], *st0.ends[1:])), *reg.assignment.shapes[1:]),
        ),
    )
    assert isinstance(verify(with_regime(out, bad_dur), sched, v_res.value, env, m), Err)

    durs = tuple(e - s for s, e in zip(st0.starts, st0.ends, strict=True))
    zero_sts = tuple(Duration(0.0) for _ in st0.starts)
    bad_prec = replace(
        reg,
        assignment=replace(
            reg.assignment,
            shapes=(replace(st0, starts=zero_sts, ends=durs), *reg.assignment.shapes[1:]),
        ),
    )
    assert isinstance(verify(with_regime(out, bad_prec), sched, v_res.value, env, m), Err)

    # 3. Capacity tampering (force both ops onto the same TU choice overlapping at t=0)
    pos = (At(step=0),)
    r_cap = (
        Run(bind="a", op="M", named="a", position=pos, operands=(), output="a", tu=Tu.MAIN),
        Run(bind="b", op="M", named="b", position=pos, operands=(), output="b", tu=Tu.MAIN),
    )
    s_cap = ScheduleIr(
        family="cap", chips=1, counts=(), tensors=(dm("a", 1024), dm("b", 1024)), body=r_cap
    )
    v_cap = VisaIr(
        "cap",
        1,
        work.Graph(
            (
                work.Dpe("a", 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("b", 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    o_cap = solve(s_cap, v_cap, Envelope(()), m, Duration.parse("2s"))
    assert isinstance(o_cap, Optimal)
    rc0 = o_cap.certificate.regimes[0]
    st_c = rc0.assignment.shapes[0]
    same_ops = (
        replace(rc0.assignment.operations[0], choice=rc0.assignment.operations[1].choice),
        rc0.assignment.operations[1],
    )
    d0, d1 = st_c.ends[0] - st_c.starts[0], st_c.ends[1] - st_c.starts[1]
    bad_cap_st = replace(st_c, starts=(Duration(0.0), Duration(0.0)), ends=(d0, d1))
    bad_cap = replace(
        rc0, assignment=replace(rc0.assignment, operations=same_ops, shapes=(bad_cap_st,))
    )
    assert isinstance(verify(with_regime(o_cap, bad_cap), s_cap, v_cap, Envelope(()), m), Err)

    # 4. Allowed tampering, 5. Dual bound tampering, 6. Cover tampering
    env_allow = Envelope((AxisRange("Row", range(32, 33)),))
    out_allow = solve(sched, v_res.value, env_allow, m, Duration.parse("2s"))
    assert isinstance(out_allow, Optimal | Bounded)
    reg_allow = out_allow.certificate.regimes[0]
    prog0 = build(sched, v_res.value, reg_allow.envelope, m)
    allowed_law = next(
        e for e in prog0.laws if isinstance(e, law.Allowed) and len(e.operations) == 2
    )
    o0, o1 = allowed_law.operations[0], allowed_law.operations[1]
    c1 = int(reg_allow.assignment.operations[o1].choice)
    bad_c0 = next(
        int(ch.id)
        for ch in prog0.parameters.choices[o0]
        if (int(ch.id), c1) not in allowed_law.tuples
    )
    bad_ops = tuple(
        replace(dec, choice=ChoiceId(bad_c0)) if dec.operation == o0 else dec
        for dec in reg_allow.assignment.operations
    )
    bad_all = replace(reg_allow, assignment=replace(reg_allow.assignment, operations=bad_ops))
    assert isinstance(
        verify(with_regime(out_allow, bad_all), sched, v_res.value, env_allow, m), Err
    )
    bad_dual = replace(
        out, certificate=replace(out.certificate, dual_lower=out.certificate.primal_upper + 1.0)
    )
    assert isinstance(verify(bad_dual, sched, v_res.value, env, m), Err)
    bad_cov = replace(out, certificate=replace(out.certificate, cover_complete=False))
    assert isinstance(verify(bad_cov, sched, v_res.value, env, m), Err)


def test_floor_hierarchy(fixtures_dir: Path) -> None:
    """`hierarchy` obeys `F0 <= F1 <= F2 <= F3 <= F4 <= primal` and DM relaxation never worsens."""
    sched = ScheduleIr.model_validate_json((fixtures_dir / "schedule.json").read_text())
    v_res = VisaIr.load(fixtures_dir / "visa.json")
    assert isinstance(v_res, Ok)
    m, shape = Machine(), Shape((("Row", 64),))
    env = Envelope((AxisRange("Row", range(64, 65)),))
    h_res = hierarchy(sched, v_res.value, shape, m, Duration.parse("3s"))
    assert isinstance(h_res, Ok)
    h = h_res.value
    assert (
        h.stage(FloorLevel.PHYSICAL).lower
        <= h.stage(FloorLevel.PRECEDENCE).lower
        <= h.stage(FloorLevel.ENGINES).lower
    )
    assert (
        h.stage(FloorLevel.ENGINES).lower
        <= h.stage(FloorLevel.MEMORY).lower
        <= h.stage(FloorLevel.ALLOWED).lower
    )
    assert h.primal is not None and h.stage(FloorLevel.ALLOWED).lower <= h.primal
    spec = RelaxSpec(label="dm2x", dm_scale=2.0, budget=Duration.parse("3s"))
    cf = relax(sched, v_res.value, env, m, spec)
    assert cf.relaxed.lower <= cf.baseline.lower
    assert cf.gain is not None and cf.relaxed.upper is not None and cf.baseline.upper is not None
    assert cf.gain.lower == Duration(
        max(0.0, cf.baseline.lower.microseconds - cf.relaxed.upper.microseconds)
    )


def test_relative_regret() -> None:
    """2x2 counterexample picks choice Y (1.2x relative regret) over X (2.0x) when using `T*(s)`."""
    m = Machine()
    sa, sb = Shape((("Row", 1),)), Shape((("Row", 64),))
    floors = ((sa, Floor(Duration(10.0), Resource.DPE)), (sb, Floor(Duration(100.0), Resource.DPE)))
    op = Operation(OperationId(0), "op0", "Matmul", (), (), TensorId(0), (Tu.MAIN,))
    ten = Tensor(TensorId(0), "y", OperationId(0), (), (), 16, False)
    ch0 = Choice(ChoiceId(0), Tu.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM)
    ch1 = Choice(ChoiceId(1), Tu.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM)
    params = Parameters((op,), (ten,), (Axis("Row", 64),), ("Main",), ((ch0, ch1),), floors, m)
    laws = (
        law.Duration("d0", 0, 0, ((0, iv(50.0, 50.0)), (1, iv(60.0, 60.0)))),
        law.Duration("d1", 0, 1, ((0, iv(200.0, 200.0)), (1, iv(100.0, 100.0)))),
    )
    v_dom, budget = Variables((("Row", (1,)),)), Duration.parse("2s")
    by_fl = solve_region(Program(params, v_dom, laws, Objective(floors)), budget)
    targets = ((sa, Duration(50.0)), (sb, Duration(100.0)))
    by_opt = solve_region(Program(params, v_dom, laws, Objective(floors, targets)), budget)
    assert isinstance(by_fl, RegionSolution)
    assert by_fl.assignment.operations[0].choice == ChoiceId(0)
    assert isinstance(by_opt, RegionSolution)
    assert by_opt.assignment.operations[0].choice == ChoiceId(1)
    assert abs(by_opt.primal_upper - 1.2) < 1e-3


def test_diff_conservation() -> None:
    """`refine.diff` flags extra HBM spills, barriers, transfer downgrades, and PE overflow."""
    m = Machine()
    lim = m.chip.cluster.pe.slices * m.chip.cluster.pe.sram.dm
    upper = VisaIr(
        "step",
        1,
        work.Graph(
            (
                work.Hbm("proj", 4096, 256, READ, Engine.TDMA),
                work.Dpe("norm", 1024, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    lower = RlIr(
        RlSchema.V2,
        "step",
        1,
        work.Graph(
            (
                work.Hbm("proj", 2048, 256, READ, Engine.TDMA),
                work.Hbm("proj", 2048, 256, READ, Engine.TDMA),
                work.Hbm("proj", 1024, 256, WRITE, Engine.PDMA),
                work.Dpe("norm", 1024, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (work.Edge("proj", "norm", "barrier"),),
        ),
        (1024, lim + 64),
        1,
    )
    res = diff.diff(upper, lower, m)
    assert res.extra_hbm == (diff.HbmExcess("proj", 1024),)
    assert res.extra_barriers == (diff.BarrierExcess("norm", "barrier"),)
    assert res.transfer_changes == (diff.TransferChange("proj", "Tdma", "Pdma,Tdma"),)
    assert res.overflow_pes == (diff.CodeOverflow(1, lim + 64, lim),)


def test_fit_respects_ceilings() -> None:
    """`refine.fit` stays below physical peak rates and `refute` catches cancelling windows."""
    m = Machine()
    rlir = RlIr(
        RlSchema.V2,
        "step",
        1,
        work.Graph((work.Hbm("lw", 140_000_000, 256, READ, Engine.TDMA),), ()),
        (1024,),
        1,
    )
    ok_fit = fit.fit(((rlir, meas(140.9, 1.0)),), m)
    assert ok_fit.explained
    assert ok_fit.machine.chip.hbm.sequential.nominal <= m.chip.hbm.peak
    bad_fit = fit.fit(((rlir, meas(10.0, 0.5)),), m)
    assert not bad_fit.explained and "total" in bad_fit.remaining_windows
    assert bad_fit.machine.chip.hbm.sequential.nominal <= m.chip.hbm.peak

    tl: Timeline[RlIr] = Timeline(
        (
            Span("a", Engine.MAIN, iv(0.0, 0.0), iv(50.0, 50.0)),
            Span("b", Engine.TDMA, iv(50.0, 50.0), iv(100.0, 100.0)),
        ),
        iv(100.0, 100.0),
    )
    wins = (measure.WindowSample("a", Duration(70.0)), measure.WindowSample("b", Duration(30.0)))
    ref = error.refute(meas(100.0, 1.0, wins), tl)
    assert isinstance(ref, Err) and {r.site for r in ref.error} == {"window:a", "window:b"}


def test_cegis_partition() -> None:
    """`refine.fit.classify` partitions edits into all 5 CEGIS verdicts including `Ambiguous`."""
    m = Machine()
    run = Run(bind="w", op="Load", named="lw", position=(), operands=(), output="w")
    sched = ScheduleIr(family="unit", chips=1, counts=(), tensors=(), body=(run,))
    v = VisaIr("step", 1, work.Graph((work.Hbm("lw", 124_000_000, 256, READ, Engine.TDMA),), ()))
    cert = Certificate((), 1.0, 1.0, True, ())
    opt, bnd = Optimal(sched, 1.0, cert), Bounded(sched, RegretBound(1.0, 1.5), cert)
    cases = (
        (opt, meas(100.9, 2.0), meas(102.0, 2.0), fit.Classification.WITHIN_NOISE),
        (opt, meas(60.0, 1.0), meas(150.0, 1.0), fit.Classification.MACHINE_ERROR),
        (opt, meas(100.9, 1.0), meas(150.0, 1.0), fit.Classification.COVERAGE_GAP),
        (bnd, meas(100.9, 1.0), meas(150.0, 1.0), fit.Classification.SOLVER_GAP),
    )
    for out, em, bm, expected in cases:
        assert fit.classify(out, fit.EditComparison(sched, v, em, bm), m).classification is expected
    bad_win = (measure.WindowSample("lw", Duration(120.0)),)
    amb = fit.classify(
        bnd, fit.EditComparison(sched, v, meas(100.9, 1.0, bad_win), meas(150.0, 1.0)), m
    )
    assert amb.classification is fit.Classification.AMBIGUOUS
    assert amb.hypotheses and amb.suggested_experiment


def test_sota_inclusion() -> None:
    """All 6 canonical structural patterns are admitted by `verify()` as `Ok(Certified)`."""
    m = Machine()
    # 1. Pipelined & 2. Double-buffered (shift=1 prefetch overlapped with compute)
    pl = (Index(var="l"),)
    r_pipe = (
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
    l_pipe = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="y",
        bind="out",
        init="y",
        result="y",
        body=r_pipe,
    )
    s_pipe = ScheduleIr(
        family="p",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(dm("w", 20 * MIB, Scalar.BF16), dm("y", 4096)),
        body=(l_pipe,),
    )
    v_pipe = VisaIr(
        "p",
        1,
        work.Graph(
            (
                work.Hbm("lw", 40 * MIB, 256, READ, Engine.TDMA),
                work.Dpe("mm", 4 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    p_pipe = build(s_pipe, v_pipe, Envelope(()), m)
    picks_p = pick_ops(
        p_pipe,
        lambda op, c: (
            c.memory is work.MemorySpace.DM
            and c.bus
            == (MemoryContention.CONTENDED if op.named == "mm" else MemoryContention.UNCONTENDED)
        ),
        lambda op: 1 if op.named == "lw" else 0,
    )
    a_pipe, r_p = make_witness(p_pipe, picks_p, ("lw", "mm"), (("lw", "mm"),))
    emitted_pipe, deriv_pipe = lower_derivation(s_pipe, p_pipe, a_pipe)
    assert_admitted(
        emitted_pipe,
        s_pipe,
        v_pipe,
        Envelope(()),
        m,
        (RegimeProof(Envelope(()), a_pipe, derivation=deriv_pipe),),
        r_p,
    )

    # 3. Hoisted (DM-resident layer carry) & 4. Fissioned (single-tensor cut)
    hbm_el = Pair(left=Symbol(symbol="Row", size=256), right=Broadcast(size=1024))
    p2, ar, aw = (Index(var="l"), Index(var="t")), (("Row", PAR),), (("Out", PAR),)
    r_fiss = (
        Run(
            bind="x",
            op="Load",
            named="lx",
            position=p2,
            operands=(Operand(name="inp"),),
            output="x",
            role=OpRole.LOAD,
            axes=ar,
            dma=Dma.TENSOR,
        ),
        Run(
            bind="w1",
            op="Load",
            named="lw1",
            position=p2,
            operands=(),
            output="w1",
            axes=aw,
            dma=Dma.TENSOR,
        ),
        Run(
            bind="mid",
            op="MM",
            named="p1",
            position=p2,
            operands=(Operand(name="w1"), Operand(name="x")),
            output="mid",
            axes=ar,
            tu=Tu.MAIN,
        ),
        Run(
            bind="w2",
            op="Load",
            named="lw2",
            position=p2,
            operands=(),
            output="w2",
            axes=aw,
            dma=Dma.TENSOR,
        ),
        Run(
            bind="p2",
            op="MM",
            named="p2",
            position=p2,
            operands=(Operand(name="w2"), Operand(name="mid")),
            output="p2",
            axes=ar,
            tu=Tu.MAIN,
        ),
        Run(
            bind="oh",
            op="Store",
            named="sy",
            position=p2,
            operands=(Operand(name="p2"), Operand(name="inp")),
            output="oh",
            role=OpRole.STORE,
            axes=ar,
            dma=Dma.TENSOR,
        ),
    )
    row_l = Each(
        axis="Row",
        tile=32,
        count="rows",
        var="t",
        carry="inp",
        bind="ro",
        init="inp",
        result="oh",
        body=r_fiss,
    )
    lay = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="inp",
        bind="lo",
        init="inp",
        result="ro",
        body=(row_l,),
    )
    tens = (
        HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=hbm_el),
        dm("x", 32768),
        dm("w1", 4 * MIB, Scalar.F8E4M3),
        dm("mid", 32768),
        dm("w2", 4 * MIB, Scalar.F8E4M3),
        dm("p2", 32768),
        HbmTensor(name="oh", scalar=Scalar.BF16, chip=ONE, element=hbm_el),
    )
    s_base = ScheduleIr(
        family="f",
        chips=1,
        counts=(("Layer", "layers", 2), ("Row", "rows", 256)),
        tensors=tens,
        body=(lay,),
    )
    v_base = VisaIr(
        "f",
        1,
        work.Graph(
            (
                work.Hbm("lx", 65536, 256, READ, Engine.TDMA),
                work.Hbm("lw1", 4 * MIB, 256, READ, Engine.TDMA),
                work.Dpe("p1", 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("lw2", 4 * MIB, 256, READ, Engine.TDMA),
                work.Dpe("p2", 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("sy", 65536, 256, WRITE, Engine.TDMA),
            ),
            (),
        ),
    )
    env_h = Envelope((AxisRange("Row", range(1, 33)),))
    p_h = build(s_base, v_base, env_h, m)
    picks_h = pick_ops(
        p_h,
        lambda op, c: (
            c.tile == 32
            and c.bus == MemoryContention.UNCONTENDED
            and c.hoisted == (op.named in ("lx", "sy"))
        ),
    )
    a_h, r_h = make_witness(p_h, picks_h, ("lx", "lw1", "p1", "lw2", "p2", "sy"))
    em_h, drv_h = lower_derivation(s_base, p_h, a_h)
    assert_admitted(
        em_h,
        s_base,
        v_base,
        env_h,
        m,
        (RegimeProof(env_h, a_h, derivation=drv_h),),
        r_h,
    )

    s_fiss = fission.apply_fission(s_base, ("mid",))
    assert s_fiss is not None
    env_f = Envelope((AxisRange("Row", range(256, 257)),))
    p_fiss = build(s_fiss, v_base, env_f, m, BuildOptions(floor_schedule=s_base))
    sol_f = solve_region(p_fiss, Duration.parse("3s"))
    assert isinstance(sol_f, RegionSolution)
    em_f, drv_f = lower_derivation(s_fiss, p_fiss, sol_f.assignment)
    assert_admitted(
        em_f,
        s_base,
        v_base,
        env_f,
        m,
        (RegimeProof(env_f, sol_f.assignment, fission=("mid",), derivation=drv_f),),
        sol_f.primal_upper,
    )

    # 5. Interchanged (weight hoisted in TRF)
    pi = (Index(var="r"), Index(var="n"))
    r_ic = (
        Run(
            bind="x",
            op="Load",
            named="lx",
            position=pi,
            operands=(),
            output="x",
            axes=ar,
            dma=Dma.TENSOR,
        ),
        Run(
            bind="w",
            op="Load",
            named="lw",
            position=pi,
            operands=(),
            output="w",
            axes=aw,
            dma=Dma.TENSOR,
        ),
        Run(
            bind="y",
            op="MM",
            named="mm",
            position=pi,
            operands=(Operand(name="w"), Operand(name="x")),
            output="y",
            axes=(("Row", PAR), ("Out", PAR), ("K", RED)),
            tu=Tu.MAIN,
        ),
    )
    e_in = Each(
        axis="Out",
        tile=64,
        count="outs",
        var="n",
        carry="acc",
        bind="i",
        init="acc",
        result="y",
        body=r_ic,
    )
    e_out = Each(
        axis="Row",
        tile=32,
        count="rows",
        var="r",
        carry="acc",
        bind="o",
        init="acc",
        result="i",
        body=(e_in,),
    )
    s_ic = ScheduleIr(
        family="ic",
        chips=1,
        counts=(("Row", "rows", 256), ("Out", "outs", 256)),
        tensors=(dm("x", 32768), trf("w", 32768), dm("y", 32768)),
        body=(e_out,),
    )
    v_ic = VisaIr(
        "ic",
        1,
        work.Graph(
            (
                work.Hbm("lx", 65536, 256, READ, Engine.TDMA),
                work.Hbm("lw", 16 * MIB, 256, READ, Engine.TDMA),
                work.Dpe("mm", 4 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    env_ic = Envelope((AxisRange("Row", range(256, 257)), AxisRange("Out", range(256, 257))))
    swapped = spacetime.apply_interchange(s_ic, (AxisSwap("Row", "Out"),))
    assert swapped is not None
    p_ic = build(swapped, v_ic, env_ic, m, BuildOptions(floor_schedule=s_ic))
    picks_ic = pick_ops(
        p_ic,
        lambda op, c: (
            c.tile == 32
            and c.bus == MemoryContention.UNCONTENDED
            and c.hoisted == (op.named == "lw")
        ),
    )
    a_ic, r_ic_v = make_witness(p_ic, picks_ic, ("lw", "lx", "mm"))
    em_ic, drv_ic = lower_derivation(swapped, p_ic, a_ic)
    assert_admitted(
        em_ic,
        s_ic,
        v_ic,
        env_ic,
        m,
        (RegimeProof(env_ic, a_ic, interchange=(AxisSwap("Row", "Out"),), derivation=drv_ic),),
        r_ic_v,
    )

    # 6. Multi-regime (DM Exclusive low + concurrent HBM Shared high across Branch)
    sm = Machine(
        chip=Chip(clusters=1, cluster=Cluster(pes=1, pe=Pe(slices=1, sram=Sram(512 * 1024))))
    )
    pos0 = (At(step=0),)
    r_br = (
        Run(bind="a", op="A", named="a", position=pos0, operands=(), output="ta"),
        Run(bind="b", op="B", named="b", position=pos0, operands=(), output="tb", tu=Tu.SUB),
    )
    s_br = ScheduleIr(
        family="br",
        chips=1,
        counts=(("Row", "rows", None),),
        tensors=(dm("ta", 2048, Scalar.BF16, "Row"), dm("tb", 2048, Scalar.BF16, "Row")),
        body=r_br,
    )
    v_br = VisaIr(
        "br",
        1,
        work.Graph(
            (
                work.Dpe("a", 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("a", 65536, 256, READ, Engine.TDMA),
                work.Ve("b", 10**8, 1, work.ComputeUnit.SUB),
                work.Hbm("b", 65536, 256, WRITE, Engine.PDMA),
            ),
            (),
        ),
    )
    env_all = Envelope((AxisRange("Row", range(1, 129)),))
    env_lo = Envelope((AxisRange("Row", range(1, 65)),))
    env_hi = Envelope((AxisRange("Row", range(65, 129)),))
    p_lo, p_hi = build(s_br, v_br, env_lo, sm), build(s_br, v_br, env_hi, sm)
    a_lo, r_lo = make_witness(
        p_lo,
        pick_ops(
            p_lo,
            lambda _, c: c.memory is work.MemorySpace.DM and c.bus == MemoryContention.UNCONTENDED,
        ),
        ("a", "b"),
    )
    a_hi, r_hi = make_witness(
        p_hi,
        pick_ops(
            p_hi,
            lambda op, c: (
                c.memory is work.MemorySpace.HBM
                and c.bus == MemoryContention.CONTENDED
                and c.unit == (Tu.MAIN if op.named == "a" else Tu.SUB)
            ),
        ),
        ("a", "b"),
        (("a", "b"),),
    )
    s_lo, d_lo = lower_derivation(s_br, p_lo, a_lo)
    s_hi, d_hi = lower_derivation(s_br, p_hi, a_hi)
    merged_t, (s_lo_m, s_hi_m) = merge_regime_tensors(s_br, (s_lo, s_hi))
    br = Branch(
        axis="Row",
        threshold=64,
        reason=CapacityReason(resource=work.MemorySpace.DM, limit=sm.chip.dm),
        then_body=s_lo_m.body,
        else_body=s_hi_m.body,
    )
    assert_admitted(
        s_br.model_copy(update={"body": (br,), "tensors": merged_t}),
        s_br,
        v_br,
        env_all,
        sm,
        (RegimeProof(env_lo, a_lo, derivation=d_lo), RegimeProof(env_hi, a_hi, derivation=d_hi)),
        max(r_lo, r_hi),
    )
