"""Wave R3-C1 closure tests: Astra R3-B edge cases, P1 timeline, C1/C2/C3, Structural #1."""

from __future__ import annotations

import importlib
import time

import pytest

from furiosa_opt_scheduler.cost import events as ev
from furiosa_opt_scheduler.cost import route as cost_route
from furiosa_opt_scheduler.cost import timeline as cost_timeline
from furiosa_opt_scheduler.cost.floor import floor as eval_floor
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.visa import control as vc
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine, Overhead
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.optimization.csp import benders as benders_mod
from furiosa_opt_scheduler.optimization.csp.benders_sub import Stage2Optimal
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, certify, solve
from furiosa_opt_scheduler.search.certificate import (
    Certificate,
    LeafProof,
    ProvenInfeasible,
    SplitProof,
    Target,
    Unknown,
)
from furiosa_opt_scheduler.search.certify_bind import verify_replayed_route
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program import build as prog_build
from furiosa_opt_scheduler.search.program import model as pm
from furiosa_opt_scheduler.search.program.law import ObjectiveMetric, Precedence, ShiftScope
from furiosa_opt_scheduler.search.program.model import (
    EdgeDomain,
    EdgeId,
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
from furiosa_opt_scheduler.search.program.price import output_memory, output_ppn
from furiosa_opt_scheduler.search.program.records import TransferKind, TransferPlan
from furiosa_opt_scheduler.search.solver import nest as nest_mod
from furiosa_opt_scheduler.search.space import method as method_sp
from furiosa_opt_scheduler.search.space import operand as opd
from furiosa_opt_scheduler.search.space import transfer as xfer_sp
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope

part_mod = importlib.import_module("furiosa_opt_scheduler.search.solver.partition")


def bf16_dm(sym: str, sz: int, cols: int = 16) -> sc.Dm:
    one = mp.Broadcast(size=1)
    return sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=mp.Broadcast(size=2),
        slice=mp.Symbol(symbol="Sl", size=64),
        element=mp.Pair(
            left=mp.Symbol(symbol=sym, size=sz),
            right=mp.Symbol(symbol="Col", size=cols),
        ),
    )


def make_cost(ns: int) -> ShapeCost:
    d = Duration(ns / 1000.0)
    return ShapeCost(Interval(d, d), work.Memory(), work.Memory(), frozenset())


# ---------------------------------------------------------------------------
# (1) Astra R3-B: Packet divisibility on equal element mappings
# ---------------------------------------------------------------------------


def test_equal_elem_packet_divisibility_rejects_p8_p24_allows_p16() -> None:
    """Switch on equal BF16 elem mapping rejects P8 (16 B) & P24 (48 B), allows P16 (32 B)."""
    mach = Machine()
    one = mp.Broadcast(size=1)
    cl2 = mp.Broadcast(size=2)
    out64 = mp.Symbol(symbol="Outer", size=64)
    a2 = mp.Symbol(symbol="A", size=2)
    b2 = mp.Symbol(symbol="B", size=2)
    sl_src = mp.Pair(left=out64, right=mp.Pair(left=a2, right=b2))
    sl_dst = mp.Pair(left=out64, right=mp.Pair(left=b2, right=a2))
    pes = mach.chip.cluster.pes
    cl_sl = pes * mach.chip.cluster.pe.slices
    pkt_el = cost_route.packet_elems(mp.Scalar.BF16, mach)
    assert pkt_el == 16

    for p_size, expect_ok in ((8, False), (24, False), (16, True)):
        el = mp.Symbol(symbol="P", size=p_size)
        s_dm = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=cl2, slice=sl_src, element=el)
        d_dm = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=cl2, slice=sl_dst, element=el)
        eff = {**s_dm.axis_sizes(), **d_dm.axis_sizes()}
        hit = cost_route.switch_route((sl_src, sl_dst), (el, el), eff, (pes, cl_sl), pkt_el)
        assert (hit is not None) is expect_ok, f"P{p_size}: switch_route={hit}"

        sw_op = sc.Op(
            id=sc.OpId(0),
            op=sc.OpName.TRANSFER,
            method=mt.SwitchMethod(
                tu=work.ComputeUnit.MAIN, switch=mt.Transpose(slice1=2, slice0=2)
            ),
            args=(sc.Val(val=sc.ValId(0)),),
            outs=(sc.ValId(1),),
        )
        ir = sc.ScheduleIr(
            family=f"pkt_p{p_size}",
            chips=1,
            inputs=(sc.ValId(0),),
            outputs=(sc.ValId(1),),
            values={sc.ValId(0): s_dm, sc.ValId(1): d_dm},
            body=(sw_op,),
        )
        visa = VisaIr(function=f"pkt_p{p_size}", chips=1, ops={})
        lc = opd.LayoutChoice({sc.ValId(0): s_dm}, d_dm, is_base=True)
        meths = method_sp.legal_methods(sw_op, lc, visa, mach).items
        assert (len(meths) > 0) is expect_ok, f"P{p_size}: legal_methods={meths}"
        vr = verify_replayed_route(sw_op, ir, mach)
        assert (vr is None) is expect_ok, f"P{p_size}: verify_replayed_route={vr}"


# ---------------------------------------------------------------------------
# (2) Astra P0-3: Finite execution latency at layers == 1 forbids outer shifts
# ---------------------------------------------------------------------------


def test_p0_3_finite_layers_1_rejects_outer_shift_and_prices_full_chain() -> None:
    """With FINITE_EXECUTION_LATENCY and layers == 1, chain 3+1+4=8 must return Optimal 8."""
    dm = bf16_dm("RowTile", 64)
    lc0 = opd.LayoutChoice({sc.ValId(0): dm}, dm, is_base=True)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sh = ev.Shape((("Row", 64),))
    a, b = sc.OpId(0), sc.OpId(1)
    ed_ext = EdgeDomain(
        id=EdgeId(0),
        producer=None,
        consumer=a,
        val=sc.ValId(0),
        plans={(0, 0): (TransferPlan(TransferKind.DMA_COPY, None, ()),)},
        distance=0,
        scope=ShiftScope.NONE,
    )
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
            ObjectiveMetric.FINITE_EXECUTION_LATENCY, (Duration(1e-3),), layers=1, scale=1000
        ),
    )
    res = csp.solve_program(
        prog, budget=2.0, validator=lambda s: isinstance(check_solution(prog, s), Ok)
    )
    assert isinstance(res, csp.Optimal), f"expected Optimal(8), got {res!r}"
    assert res.primal == pytest.approx(8.0, abs=1e-4)
    assert res.solution.sequence.shifts[0] == 0


# ---------------------------------------------------------------------------
# (3) Astra P0-4: Losing tied unproved primary-optimal node -> Bounded
# ---------------------------------------------------------------------------


def test_p0_4_losing_tied_unproved_primary_node_returns_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When layout 0 ties primary z* with ties_optimal=False and loses tie-key, return Bounded."""
    dm = bf16_dm("RowTile", 64)
    lc0 = opd.LayoutChoice({sc.ValId(0): dm}, dm, is_base=True)
    lc1 = opd.LayoutChoice({sc.ValId(0): dm}, dm, is_base=False)
    m0 = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sh = ev.Shape((("Row", 64),))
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
            horizons=(12,),
            resource_limits={},
        ),
        constraints=(Precedence(producer=0, consumer=1, distance=0, scope=ShiftScope.NONE),),
        objective=Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration(1e-3),), scale=1000),
    )
    orig_sft = benders_mod.solve_fixed_timing

    def losing_tie_sft(
        program: Program, choice: object, budget: float, *, deadline: float | None = None
    ) -> object:
        res = orig_sft(program, choice, budget, deadline=deadline)
        if getattr(choice, "layouts", {}).get(0) == 0 and isinstance(res, Stage2Optimal):
            return Stage2Optimal(res.solution, res.z_val, ties_optimal=False, tie_key=(0, 99))
        return res

    monkeypatch.setattr(benders_mod, "solve_fixed_timing", losing_tie_sft)
    out = csp.solve_program(
        prog, budget=2.0, validator=lambda s: isinstance(check_solution(prog, s), Ok)
    )
    assert isinstance(out, csp.Bounded), f"expected Bounded on losing unproved tie, got {out!r}"


# ---------------------------------------------------------------------------
# (4) Astra P0-6a: Corner-masked default Launch + Optimal rejected on multi-point leaf
# ---------------------------------------------------------------------------


def make_launch_fixture() -> tuple[sc.ScheduleIr, VisaIr, vc.Launch, vc.Launch]:
    one = mp.Broadcast(size=1)
    hbm = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=one,
        element=mp.Pair(
            left=mp.Symbol(symbol="RowCap", size=128),
            right=mp.Symbol(symbol="Head", size=128),
        ),
    )
    op0 = sc.Op(
        id=sc.OpId(0),
        op="PagedAttend",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir = sc.ScheduleIr(
        family="masked_default",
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
        function="masked_default",
        chips=1,
        digest="mask_d",
        ops={sc.OpId(0): OpWork(items=(leaf,), control=ctrl)},
    )
    ln_small = vc.Launch(digest="mask_d", inputs=(vc.Input(10, (2,)),))
    ln_large = vc.Launch(digest="mask_d", inputs=(vc.Input(10, (16,)),))
    return ir, visa, ln_small, ln_large


def test_p0_6a_corner_masked_default_launch_detected_and_certified() -> None:
    """Default `()` launch hidden behind 4 corner overrides must NEVER certify with small U."""
    mach, comp = Machine(), Compiler.rngd()
    ir, visa, ln_small, ln_large = make_launch_fixture()
    env = Envelope(
        (AxisRange("Row", range(1, 4)), AxisRange("Context", range(1, 4))),
        launches=(
            ((("Row", 1), ("Context", 1)), ln_small),
            ((("Row", 1), ("Context", 3)), ln_small),
            ((("Row", 3), ("Context", 1)), ln_small),
            ((("Row", 3), ("Context", 3)), ln_small),
            ((), ln_large),
        ),
    )
    pt_mid = Envelope(
        (AxisRange("Row", range(2, 3)), AxisRange("Context", range(2, 3))),
        launches=env.launches,
    )
    res_mid = solve(ir, visa, pt_mid, Target(mach, comp), Duration(1_000_000))
    assert isinstance(res_mid, Optimal | Bounded)
    mid_u = res_mid.certificate.primal_upper

    res = solve(ir, visa, env, Target(mach, comp), Duration(120_000))
    if isinstance(res, Optimal | Bounded):
        assert res.certificate.primal_upper >= mid_u - 1e-3, (
            f"masked default launch missed: U={res.certificate.primal_upper} < mid={mid_u}"
        )
        assert isinstance(certify(res, ir, visa, env, Target(mach, comp)), Ok)
    else:
        assert isinstance(res, Unknown), f"unexpected outcome: {res!r}"


def test_p0_6a_certify_rejects_optimal_on_multipoint_leaf() -> None:
    """`certify` must reject an `Optimal` label wrapped around an unproved multi-point leaf."""
    mach, comp = Machine(), Compiler.ideal()
    ir, visa, ln_small, _ = make_launch_fixture()
    env = Envelope(
        (AxisRange("Row", range(1, 4)), AxisRange("Context", range(1, 4))),
        launches=(((), ln_small),),
    )
    res = solve(ir, visa, env, Target(mach, comp), Duration(500_000))
    assert isinstance(res, Bounded)
    u = res.certificate.primal_upper
    forged = Optimal(
        res.schedule,
        u,
        Certificate(res.certificate.proof, u, u, res.certificate.pruned),
    )
    assert isinstance(certify(forged, ir, visa, env, Target(mach, comp)), Err)


# ---------------------------------------------------------------------------
# (5) Astra P0-6b: Split path `branch_dispatch` pricing in partition & certify
# ---------------------------------------------------------------------------


def test_p0_6b_split_path_prices_branch_dispatch_in_solver_and_certify() -> None:
    """Split path with 100 us/branch dispatch adds exact dispatch regret in solver & certify."""
    mach = Machine()
    comp_zero = Compiler(rev="zero", branch_dispatch=Overhead(Duration.ZERO, Duration.ZERO))
    comp_100 = Compiler(rev="disp100", branch_dispatch=Overhead(Duration(100.0), Duration.ZERO))
    ir, visa, ln_small, ln_large = make_launch_fixture()
    env = Envelope(
        (AxisRange("Row", range(1, 4)), AxisRange("Context", range(1, 2))),
        launches=(((("Row", 2), ("Context", 1)), ln_large), ((), ln_small)),
    )
    res0 = solve(ir, visa, env, Target(mach, comp_zero), Duration(2_000_000))
    res1 = solve(ir, visa, env, Target(mach, comp_100), Duration(2_000_000))
    assert isinstance(res0, Optimal | Bounded) and isinstance(res1, Optimal | Bounded)
    assert isinstance(res1.certificate.proof, SplitProof)
    assert isinstance(certify(res0, ir, visa, env, Target(mach, comp_zero)), Ok)
    assert isinstance(certify(res1, ir, visa, env, Target(mach, comp_100)), Ok)
    # 100 us = 100_000 ns per branch; floor at Row=2 is tiny (~few ns), so U must increase sharply!
    assert res1.certificate.primal_upper > res0.certificate.primal_upper + 100.0
    # Cross-certifying res0's zero-dispatch U under comp_100 must FAIL certify!
    assert isinstance(certify(res0, ir, visa, env, Target(mach, comp_100)), Err)


# ---------------------------------------------------------------------------
# (6) Astra P0-6c: Unsplit failure never exported as global LB or ProvenInfeasible
# ---------------------------------------------------------------------------


def test_p0_6c_unsplit_unknown_and_infeasible_never_exported_on_multipoint_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsplit Unknown(10) or ProvenInfeasible on multi-point env must return Unknown(0.0)."""
    mach, comp = Machine(), Compiler.ideal()
    ir, visa, _, _ = make_launch_fixture()
    env = Envelope((AxisRange("Row", range(1, 3)),))

    # Case A: Unknown(10) on shared rect, Unknown(1) on singletons -> must NOT return Unknown(10)!
    def fake_unknown(_src: object, _v: object, q: nest_mod.NestQuery) -> object:
        is_pt = all(len(a.span) <= 1 for a in q.envelope.axes)
        return Unknown(1.0 if is_pt else 10.0)

    monkeypatch.setattr(part_mod, "solve_nests", fake_unknown)
    out_a = part_mod.partition(ir, visa, env, Target(mach, comp), Duration(40_000))
    assert isinstance(out_a, Unknown)
    assert out_a.lower_bound == 0.0, f"exported unsplit LB {out_a.lower_bound}"

    # Case B: ProvenInfeasible on shared rect, Unknown(1) on singletons -> NEVER ProvenInfeasible!
    def fake_infeas(_src: object, _v: object, q: nest_mod.NestQuery) -> object:
        is_pt = all(len(a.span) <= 1 for a in q.envelope.axes)
        return Unknown(1.0) if is_pt else ProvenInfeasible(("no_common_layout",))

    monkeypatch.setattr(part_mod, "solve_nests", fake_infeas)
    out_b = part_mod.partition(ir, visa, env, Target(mach, comp), Duration(40_000))
    assert isinstance(out_b, Unknown)
    assert out_b.lower_bound == 0.0


def test_p0_6c_root_budget_cap_holds_below_50ms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Root budget cap <= 25% must hold uniformly even for budgets < 50 ms (e.g. 49 ms)."""
    mach, comp = Machine(), Compiler.ideal()
    ir, visa, _, _ = make_launch_fixture()
    env = Envelope((AxisRange("Row", range(1, 98)),))
    seen_ms: list[float] = []

    def spy_nests(_src: object, _v: object, q: nest_mod.NestQuery) -> object:
        seen_ms.append(q.budget.microseconds / 1000.0)
        return Unknown(0.0)

    monkeypatch.setattr(part_mod, "solve_nests", spy_nests)
    part_mod.partition(ir, visa, env, Target(mach, comp), Duration(49_000))
    assert seen_ms, "expected root solve_nests call"
    assert seen_ms[0] <= 49.0 * 0.25 + 1.0, f"root got {seen_ms[0]:.2f} ms > 25% of 49 ms"


# ---------------------------------------------------------------------------
# (7) Astra P1: True O(N log N) timeline contention on identical same-engine windows
# ---------------------------------------------------------------------------


def test_p1_timeline_identical_same_engine_windows_linear_scaling() -> None:
    """N identical same-engine HBM windows must scale near-linearly (O(N log N)), not O(N^2)."""
    mach = Machine()

    def build_graph(n: int) -> ev.EventGraph:
        it = work.Hbm("r", 65536, 256, work.HbmDirection.READ, work.Engine.TDMA)
        evs = tuple(ev.Event(sc.OpId(i), (), it) for i in range(n))
        return ev.EventGraph(events=evs, edges=(), memory=work.Memory())

    t0 = time.monotonic()
    cost_timeline.simulate(build_graph(512), mach, Interval.ZERO)
    t_512 = max(1e-6, time.monotonic() - t0)

    t1 = time.monotonic()
    cost_timeline.simulate(build_graph(2048), mach, Interval.ZERO)
    t_2048 = max(1e-6, time.monotonic() - t1)

    assert t_2048 < 0.25 and t_2048 < t_512 * 8.0, (
        f"quadratic blowup: t512={t_512:.4f}s t2048={t_2048:.4f}s"
    )


# ---------------------------------------------------------------------------
# (8) Bug C1: Reject illegal HBM -> Trf / Vrf (Tdma) everywhere
# ---------------------------------------------------------------------------


def test_bug_c1_rejects_hbm_to_rf_tdma_in_space_and_certify() -> None:
    """`Hbm -> Scaled<Trf, Vrf>` via `Tdma` must be rejected by space, method, and certify_bind."""
    mach = Machine()
    one = mp.Broadcast(size=1)
    cl2 = mp.Broadcast(size=2)
    sl = mp.Symbol(symbol="Out", size=64)
    el_d = mp.Symbol(symbol="K", size=64)
    el_s = mp.Symbol(symbol="K", size=16)

    hbm_d = sc.Hbm(scalar=mp.Scalar.F8E4M3, chip=one, element=mp.Pair(left=sl, right=el_d))
    hbm_s = sc.Hbm(scalar=mp.Scalar.F32, chip=one, element=mp.Pair(left=sl, right=el_s))
    hbm_sc = sc.Scaled(data=hbm_d, scale=hbm_s, format=sc.ScaleFormat.FP8_BLOCK)

    dm_d = sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=sl, element=el_d)
    dm_s = sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=sl, element=el_s)
    dm_sc = sc.Scaled(data=dm_d, scale=dm_s, format=sc.ScaleFormat.FP8_BLOCK)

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
    assert xfer_sp.transfer_alternatives(hbm_d, trf_d, sh, mach).items == ()
    assert xfer_sp.transfer_alternatives(hbm_sc, rf_sc, sh, mach).items == ()

    # Build a 2-op IR: op:0 Hbm->Dm (with Idx arg like weights[l]), op:1 Contract needing RF
    op0 = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="l", off=0))),
        outs=(sc.ValId(1),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(1)),),
        outs=(sc.ValId(2),),
    )
    ir_bad = sc.ScheduleIr(
        family="c1_test",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): hbm_sc, sc.ValId(1): rf_sc, sc.ValId(2): rf_sc},
        body=(op0, op1),
    )
    ir_ok = sc.ScheduleIr(
        family="c1_ok",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): hbm_sc, sc.ValId(1): dm_sc, sc.ValId(2): rf_sc},
        body=(op0, op1),
    )
    visa = VisaIr(function="c1_test", chips=1, ops={})
    ctx = opd.SpaceCtx(ir_ok, visa, sh, mach)
    cons_lc = opd.LayoutChoice({sc.ValId(1): rf_sc}, rf_sc)
    ep_choices = xfer_sp.hbm_endpoint_choices(
        op0, ctx, {sc.ValId(1): [op1]}, {sc.ValId(1): op0}, lambda _o: (cons_lc,)
    )
    assert all(not opd.is_rf_vt(c.out_layout) for c in ep_choices), (
        f"hbm_endpoint_choices proposed RF output: {ep_choices}"
    )
    bad_lc = opd.LayoutChoice({sc.ValId(0): hbm_sc}, rf_sc)
    assert method_sp.legal_methods(op0, bad_lc, visa, mach).items == ()
    assert verify_replayed_route(op0, ir_bad, mach) is not None


# ---------------------------------------------------------------------------
# (9) Bug C2: Enforce SRAM/DM loop-carry WAR order in CSP & check_solution
# ---------------------------------------------------------------------------


def test_bug_c2_dm_loop_carry_war_enforced_in_csp_and_checker() -> None:
    """Single-buffered SRAM/DM loop carry must order consumer before carry-out producer."""
    mach, comp = Machine(), Compiler.ideal()
    dm = bf16_dm("RowTile", 64)
    op_cons = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(3),),
    )
    op_prod = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(4),),
    )
    fold = sc.Fold(
        var="t",
        axis="Row",
        tile=64,
        start=sc.Start(axis="Row", off=0),
        end=sc.End(axis="Row", off=0),
        carries=(
            sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(4), out=sc.ValId(5)),
        ),
        body=(op_cons, op_prod),
    )
    ir = sc.ScheduleIr(
        family="c2_dm_war",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(5),),
        values={sc.ValId(i): dm for i in range(6)},
        body=(fold,),
    )
    visa = VisaIr(
        function="c2_dm_war",
        chips=1,
        ops={
            sc.OpId(0): OpWork(items=(work.Ve("op:0", 1024, 2, work.ComputeUnit.MAIN),)),
            sc.OpId(1): OpWork(items=(work.Sram("op:1", 65536, 8, False),)),
        },
    )
    env = Envelope((AxisRange("Row", range(256, 257)),))
    prog = prog_build.build_program(ir, visa, env, mach, pm.BuildConfig(compiler=comp))
    carry_precs = [
        c
        for c in prog.constraints
        if isinstance(c, Precedence) and c.producer == 1 and c.consumer == 0
    ]
    assert carry_precs, "expected carry precedence 1 -> 0"
    assert carry_precs[0].dm_war is True, "DM loop-carry precedence must enforce rank WAR order"

    res = csp.solve_program(
        prog, budget=2.0, validator=lambda s: isinstance(check_solution(prog, s), Ok)
    )
    assert isinstance(res, csp.Optimal | csp.Bounded)
    fold_rank = res.solution.sequence.ranks[((0, 0),)]
    assert fold_rank.index(0) < fold_rank.index(1), f"DM carry rank WAR violated: {fold_rank}"
    bad_ranks = dict(res.solution.sequence.ranks)
    bad_ranks[((0, 0),)] = (1, 0)
    bad_sol = pm.Solution(
        sequence=pm.SequenceSol(
            tiles=res.solution.sequence.tiles,
            hoists=res.solution.sequence.hoists,
            shifts=res.solution.sequence.shifts,
            timings=res.solution.sequence.timings,
            ranks=bad_ranks,
            edge_ranks=res.solution.sequence.edge_ranks,
            edge_shifts=res.solution.sequence.edge_shifts,
        ),
        tensor=res.solution.tensor,
        method=res.solution.method,
    )
    assert isinstance(check_solution(prog, bad_sol), Err)


# ---------------------------------------------------------------------------
# (10) Bug C3: `rewire_transfer_args` drops `Idx` when rewiring to inside-fold sliced source
# ---------------------------------------------------------------------------


def test_bug_c3_rewire_drops_tiled_loop_idx_for_inside_fold_source() -> None:
    """Rewiring scale transfer to an inside-fold tiled operand drops the stale Loop Idx."""
    one = mp.Broadcast(size=1)
    cl2 = mp.Broadcast(size=2)
    sl = mp.Symbol(symbol="Out", size=64)
    full_k = mp.Symbol(symbol="Inner", size=12288)
    tile_k = mp.Symbol(symbol="Inner", size=4096)

    w_full = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=sl, element=full_k),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=sl, element=full_k),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    x_tile = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=sl, element=tile_k),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=sl, element=tile_k),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    s_vrf = sc.Vrf(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=sl, element=tile_k)

    op_x = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="k", off=0))),
        outs=(sc.ValId(2),),
    )
    op_sc = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(1)), sc.Idx(index=sc.Loop(var="k", off=0))),
        outs=(sc.ValId(3),),
    )
    op_c = sc.Op(
        id=sc.OpId(2),
        op=sc.OpName.CONTRACT,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(3))),
        outs=(sc.ValId(4),),
    )
    fold = sc.Fold(
        var="k",
        axis="Inner",
        tile=4096,
        start=sc.Start(axis="Inner", off=0),
        end=sc.End(axis="Inner", off=0),
        body=(op_x, op_sc, op_c),
    )
    ir = sc.ScheduleIr(
        family="c3_scale",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(4),),
        values={
            sc.ValId(0): w_full,
            sc.ValId(1): w_full,
            sc.ValId(2): x_tile,
            sc.ValId(3): s_vrf,
            sc.ValId(4): s_vrf,
        },
        body=(fold,),
    )
    rep = rw.apply(ir, rw.Relayout(sc.ValId(3), s_vrf, source=sc.ValId(2)))
    assert isinstance(rep, Ok), f"Relayout failed: {rep}"
    assert isinstance(rep.value.body[0], sc.Fold)
    rewired_sc = next(
        o for o in rep.value.body[0].body if isinstance(o, sc.Op) and o.id == sc.OpId(1)
    )
    assert rewired_sc.args == (sc.Val(val=sc.ValId(2)),), (
        f"stale Loop Idx kept on rewired transfer: {rewired_sc.args}"
    )


def test_bug_c3_outer_shift_across_nested_fold_certifies_cleanly() -> None:
    """Shifting an outer op across a nested Fold keeps Solution.ranks aligned with CertifyBind."""
    mach, comp = Machine(), Compiler.ideal()
    dm = bf16_dm("RowTile", 64)
    hbm = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        element=mp.Pair(
            left=mp.Symbol(symbol="RowTile", size=64),
            right=mp.Symbol(symbol="Col", size=16),
        ),
    )
    op_w0 = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="l", off=0))),
        outs=(sc.ValId(1),),
    )
    op_in = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(4))),
        outs=(sc.ValId(2),),
    )
    inner = sc.Fold(
        var="t",
        axis="Row",
        tile=64,
        start=sc.Start(axis="Row", off=0),
        end=sc.End(axis="Row", off=0),
        carries=(
            sc.Carry(init=sc.ValId(8), param=sc.ValId(4), result=sc.ValId(2), out=sc.ValId(5)),
        ),
        body=(op_in,),
    )
    op_post = sc.Op(
        id=sc.OpId(2),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(6)), sc.Val(val=sc.ValId(8))),
        outs=(sc.ValId(3),),
    )
    outer = sc.Fold(
        var="l",
        axis="Layer",
        tile=None,
        start=sc.Start(axis="Layer", off=0),
        end=sc.End(axis="Layer", off=0),
        carries=(
            sc.Carry(init=sc.ValId(8), param=sc.ValId(6), result=sc.ValId(3), out=sc.ValId(7)),
        ),
        body=(op_w0, inner, op_post),
    )
    ir = sc.ScheduleIr(
        family="c3_outer_shift",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(8)),
        outputs=(sc.ValId(7),),
        values={sc.ValId(0): hbm, **{sc.ValId(i): dm for i in range(1, 9)}},
        body=(outer,),
    )
    visa = VisaIr(
        function="c3_outer_shift",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                items=(work.Hbm("op:0", 1_048_576, 256, work.HbmDirection.READ, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork(items=(work.Ve("op:1", 2_000_000, 2, work.ComputeUnit.MAIN),)),
            sc.OpId(2): OpWork(items=(work.Ve("op:2", 2_000_000, 2, work.ComputeUnit.MAIN),)),
        },
    )
    env = Envelope((AxisRange("Layer", range(4, 5)), AxisRange("Row", range(256, 257))))
    res = solve(ir, visa, env, Target(mach, comp), Duration(2_000_000))
    assert isinstance(res, Optimal | Bounded)
    assert isinstance(res.certificate.proof, LeafProof)
    shs = res.certificate.proof.solution.sequence.shifts
    assert shs[0] == 1, f"expected op:0 shifted to overlap Main, got shifts={shs}"
    assert isinstance(certify(res, ir, visa, env, Target(mach, comp)), Ok)


# ---------------------------------------------------------------------------
# (13) Structural #1: Context-accurate Cache KV-read floor
# ---------------------------------------------------------------------------


def test_structural_1_context_scales_paged_cache_kv_floor() -> None:
    """Non-tiled Cache KV-read HBM items must scale with Row * Context in decode (Context > Row)."""
    mach = Machine()
    one = mp.Broadcast(size=1)
    hbm = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=one,
        element=mp.Pair(
            left=mp.Symbol(symbol="Reach", size=1280),
            right=mp.Symbol(symbol="Head", size=128),
        ),
    )
    op0 = sc.Op(
        id=sc.OpId(0),
        op="PagedAttend",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir = sc.ScheduleIr(
        family="ctx_floor",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): hbm, sc.ValId(1): hbm},
        body=(op0,),
    )
    kv_item = work.Hbm(
        "op:0",
        4_194_304,
        256,
        work.HbmDirection.READ,
        work.Engine.TDMA,
        axes=("Cache", "Head", "Heads"),
    )
    visa = VisaIr(
        function="ctx_floor",
        chips=1,
        ops={sc.OpId(0): OpWork(items=(kv_item,), axes={"Cache": 128, "Keys1024": 1024})},
    )
    fl_d1 = eval_floor(
        ir, visa, ev.Shape((("Row", 1), ("Context", 1024))), mach, single_period=True
    ).duration.microseconds
    fl_d32 = eval_floor(
        ir, visa, ev.Shape((("Row", 32), ("Context", 4096))), mach, single_period=True
    ).duration.microseconds
    fl_p128 = eval_floor(
        ir, visa, ev.Shape((("Row", 128), ("Context", 128))), mach, single_period=True
    ).duration.microseconds

    assert fl_d32 > fl_d1 * 80.0, (
        f"D32@4K floor {fl_d32:.2f}us did not scale with Context (D1={fl_d1:.2f}us)"
    )
    assert fl_p128 < fl_d1 * 0.5, (
        f"P128 prefill floor {fl_p128:.2f}us over-scaled vs D1={fl_d1:.2f}us"
    )


def test_slice_padded_dm_prices_full_per_slice_sram_and_ppn() -> None:
    """Slice-padded `Dm` tensors allocate full `slice_size * chip.slices` SRAM and PPN pages."""
    mach, comp = Machine(), Compiler.rngd()
    one = mp.Broadcast(size=1)
    pad_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=mp.Broadcast(size=2),
        slice=mp.Pair(
            left=mp.Symbol(symbol="G", size=16),
            right=mp.Pair(
                left=mp.Padding(inner=one, padding=2),
                right=mp.Padding(inner=one, padding=8),
            ),
        ),
        element=mp.Pair(
            left=mp.Symbol(symbol="RowTile", size=256),
            right=mp.Symbol(symbol="Col", size=384),
        ),
    )
    ax = pad_dm.axis_sizes()
    mem = output_memory(pad_dm, ax, mach.chip.slices)
    ppn = output_ppn(
        pad_dm, ax, comp.ppn_bytes(mach), comp.dm_ppn_subunits, mach.chip.cluster.pe.sram.page
    )
    assert mem.slice_dm == 196_608
    assert mem.dm == 196_608 * mach.chip.slices
    assert ppn == 12
