"""RED-to-GREEN Wave R3 proof & edge tests for Logic-Based Benders and memoized 2D partition."""

from __future__ import annotations

import importlib
import itertools
import math
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.visa import control as vc
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine
from furiosa_opt_scheduler.machine.compiler import CODE_REGION_BYTES
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import certify, solve
from furiosa_opt_scheduler.search import solver as solver_pkg
from furiosa_opt_scheduler.search.certificate import (
    Bounded,
    LeafProof,
    ModelInvalid,
    Optimal,
    PartitionSolved,
    RegretBound,
    Target,
    resolve_target,
)
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program import (
    BuildConfig,
    Capacity,
    Demand,
    EdgeDomain,
    EdgeId,
    Guard,
    MethodVars,
    Objective,
    ObjectiveMetric,
    Parameters,
    Precedence,
    Program,
    ResourceId,
    SegmentSpec,
    SequenceVars,
    ShapeCost,
    ShiftScope,
    Span,
    TensorVars,
    Variables,
    build_program,
)
from furiosa_opt_scheduler.search.program.records import (
    DomainPage,
    FrontierStats,
    TransferKind,
    TransferPlan,
)
from furiosa_opt_scheduler.search.solver import cegis as cegis_mod
from furiosa_opt_scheduler.search.solver import nest as nest_mod
from furiosa_opt_scheduler.search.solver.cegis import EvalCtx, eval_schedule_at
from furiosa_opt_scheduler.search.solver.nest import NestQuery, solve_nests
from furiosa_opt_scheduler.search.solver.partition import partition
from furiosa_opt_scheduler.search.space.operand import LayoutChoice
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.sequence import loop_nests


def make_bf16_hbm(row_sym: str, rows: int, cols: int) -> sc.Hbm:
    return sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        element=mp.Pair(
            left=mp.Symbol(symbol=row_sym, size=rows),
            right=mp.Symbol(symbol="Hidden", size=cols),
        ),
    )


def make_bf16_dm(row_sym: str, rows: int, cols: int) -> sc.Dm:
    col = mp.Symbol(symbol="Hidden", size=cols)
    return sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Stride(inner=col, stride=16),
        element=mp.Pair(
            left=mp.Symbol(symbol=row_sym, size=rows),
            right=mp.Modulo(inner=col, modulo=16),
        ),
    )


def test_polish_deleted_and_pinned_in_legacy_paths() -> None:
    """`search/solver/polish.py` is deleted and listed in `test_architecture.LEGACY_PATHS`."""
    root = Path(__file__).resolve().parents[2]
    polish = root / "furiosa_opt_scheduler" / "search" / "solver" / "polish.py"
    assert not polish.exists(), "polish.py must be completely deleted"
    arch_src = (root / "tests" / "cpu" / "test_architecture.py").read_text(encoding="utf-8")
    assert "furiosa_opt_scheduler/search/solver/polish.py" in arch_src


def test_fission_only_feasible_certifies_optimal() -> None:
    """When identity overflows VRF/DM on fused body, Fission finds a certified `Optimal`."""
    mach = Machine()
    comp = Compiler(rev="tight_vrf", enforce_ppn=True)
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    hbm = make_bf16_hbm("RowCap", 128, 128)
    dm = make_bf16_dm("RowTile", 64, 128)
    dm_in = make_bf16_dm("InRow", 16, 128)
    vrf_big = sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=mp.Broadcast(size=32),
        element=mp.Symbol(symbol="V", size=1280),
    )
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    c1 = sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(6), out=sc.ValId(7))
    c2 = sc.Carry(init=sc.ValId(8), param=sc.ValId(9), result=sc.ValId(13), out=sc.ValId(14))
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(c1, c2),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                params=(sc.TensorParam(tensor=vrf_big),),
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Add",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(3)), sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(5),),
            ),
            sc.Op(
                id=sc.OpId(2),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(2)), loop_t, sc.Val(val=sc.ValId(5))),
                outs=(sc.ValId(6),),
                aliases=((0, 0),),
            ),
            sc.Op(
                id=sc.OpId(3),
                op="Transfer",
                params=(sc.TensorParam(tensor=vrf_big),),
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(10),),
            ),
            sc.Op(
                id=sc.OpId(4),
                op="Add",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(10)), sc.Val(val=sc.ValId(10))),
                outs=(sc.ValId(12),),
            ),
            sc.Op(
                id=sc.OpId(5),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(9)), loop_t, sc.Val(val=sc.ValId(12))),
                outs=(sc.ValId(13),),
                aliases=((0, 0),),
            ),
        ),
    )
    ir = sc.ScheduleIr(
        family="fission_only",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(7), sc.ValId(14)),
        values={
            sc.ValId(0): dm_in,
            sc.ValId(1): hbm,
            sc.ValId(2): hbm,
            sc.ValId(3): vrf_big,
            sc.ValId(5): dm,
            sc.ValId(6): hbm,
            sc.ValId(7): hbm,
            sc.ValId(8): hbm,
            sc.ValId(9): hbm,
            sc.ValId(10): vrf_big,
            sc.ValId(12): dm,
            sc.ValId(13): hbm,
            sc.ValId(14): hbm,
        },
        body=(sc.Empty(out=sc.ValId(1)), sc.Empty(out=sc.ValId(8)), fold),
    )
    ve = work.Ve("op:1", 64 * 128, 1, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=256)
    sram_rd = work.Sram("op:0", 5120, 4, False, 32, slice_bytes=160, unit=work.ComputeUnit.MAIN)
    hbm_wr = work.Hbm("op:2", 64 * 128 * 2, 256, work.HbmDirection.WRITE, work.Engine.TDMA)
    visa = VisaIr(
        function="fission_only",
        chips=1,
        ops={
            sc.OpId(0): OpWork(items=(sram_rd,)),
            sc.OpId(1): OpWork(items=(ve,)),
            sc.OpId(2): OpWork(items=(hbm_wr,)),
            sc.OpId(3): OpWork(items=(sram_rd,)),
            sc.OpId(4): OpWork(items=(ve,)),
            sc.OpId(5): OpWork(items=(hbm_wr,)),
        },
    )
    env = Envelope((AxisRange("Row", range(128, 129)),))
    tgt = Target(mach, comp)
    id_prog = build_program(ir, visa, env, mach, BuildConfig(compiler=comp))
    assert isinstance(csp.solve_program(id_prog, budget=2.0), csp.ProvenInfeasible)

    out = solve(ir, visa, env, tgt, Duration(5_000_000))
    assert isinstance(out, Optimal), f"expected Optimal via Fission, got {type(out).__name__}"
    assert isinstance(out.certificate.proof, LeafProof)
    assert any(isinstance(st, rw.Fission) for st in out.certificate.proof.derivation)
    assert isinstance(certify(out, ir, visa, env, tgt), Ok)


def test_equal_length_spans_in_different_branches_stay_distinct() -> None:
    """`loop_nests` distinguishes equal-length fold rewrites occurring in different branches."""
    mach = Machine()
    hbm = make_bf16_hbm("RowCap", 128, 128)
    dm = make_bf16_dm("RowTile", 64, 128)
    loop_t = sc.Idx(index=sc.Loop(var="t"))

    def branch_fold(
        oid0: int,
        oid1: int,
        v_in: int,
        v_mid: int,
        v_out: int,
        c_init: int,
        c_par: int,
        c_res: int,
    ) -> sc.Fold:
        return sc.Fold(
            axis="Row",
            tile=64,
            var="t",
            start=sc.Start(axis="Row"),
            end=sc.End(axis="Row"),
            carries=(
                sc.Carry(
                    init=sc.ValId(c_init),
                    param=sc.ValId(c_par),
                    result=sc.ValId(c_res),
                    out=sc.ValId(v_out),
                ),
            ),
            body=(
                sc.Op(
                    id=sc.OpId(oid0),
                    op="Transfer",
                    params=(sc.TensorParam(tensor=dm),),
                    method=mt.TdmaMethod(),
                    args=(sc.Val(val=sc.ValId(v_in)), loop_t),
                    outs=(sc.ValId(v_mid),),
                ),
                sc.Op(
                    id=sc.OpId(oid1),
                    op="Transfer",
                    params=(sc.TensorParam(tensor=hbm),),
                    method=mt.TdmaMethod(),
                    args=(sc.Val(val=sc.ValId(c_par)), loop_t, sc.Val(val=sc.ValId(v_in))),
                    outs=(sc.ValId(c_res),),
                    aliases=((0, 0),),
                ),
            ),
        )

    then_f = branch_fold(0, 1, 0, 3, 6, 1, 2, 5)
    else_f = branch_fold(2, 3, 0, 9, 12, 7, 8, 11)
    br = sc.Branch(
        axis="Row",
        threshold=64,
        inputs=(),
        merges=(sc.Merge(then_val=sc.ValId(6), else_val=sc.ValId(12), out=sc.ValId(13)),),
        then_body=(sc.Empty(out=sc.ValId(1)), then_f),
        else_body=(sc.Empty(out=sc.ValId(7)), else_f),
    )
    ir = sc.ScheduleIr(
        family="branch_equal_len",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(13),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): hbm,
            sc.ValId(3): dm,
            sc.ValId(5): hbm,
            sc.ValId(6): hbm,
            sc.ValId(7): hbm,
            sc.ValId(8): hbm,
            sc.ValId(9): dm,
            sc.ValId(11): hbm,
            sc.ValId(12): hbm,
            sc.ValId(13): hbm,
        },
        body=(br,),
    )
    assert isinstance(ir.check(), Ok)
    visa = VisaIr(function="branch_equal_len", chips=1, ops={})
    nests = loop_nests(ir, visa, mach).items
    fission_nests = [n for n in nests if any(isinstance(s, rw.Fission) for s in n.steps)]
    assert len(fission_nests) >= 2, (
        f"expected distinct fission topologies in then vs else branch, got {len(fission_nests)}"
    )


def test_deferred_seventh_layout_wins_over_initial_active_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When layout #7 (in residual page) is strictly faster than layouts 0..3, solver finds it."""
    mach = Machine()
    dm = make_bf16_dm("RowTile", 64, 128)
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Add",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(1),),
    )
    ir = sc.ScheduleIr(
        family="deferred_7th",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): dm, sc.ValId(1): dm},
        body=(op0,),
    )
    ve = work.Ve("op:0", 64 * 128, 1, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=256)
    visa = VisaIr(function="deferred_7th", chips=1, ops={sc.OpId(0): OpWork(items=(ve,))})
    env = Envelope((AxisRange("Row", range(64, 65)),))

    base_lc = LayoutChoice(MappingProxyType({sc.ValId(0): dm}), dm, is_base=True)
    # 7 distinct layouts; layout 6 (7th) has lowest duration (100 ticks vs 1000..1500).
    alt_choices = tuple(
        LayoutChoice(
            MappingProxyType({sc.ValId(0): dm}),
            dm,
            is_base=(i == 0),
            work=(
                work.Ve(
                    f"op:0:alt{i}",
                    1024 * (10 - i if i < 6 else 1),
                    1,
                    work.ComputeUnit.MAIN,
                    dtype=mp.Scalar.BF16,
                    slice_ops=max(1, 64 * (10 - i if i < 6 else 1)),
                ),
            ),
        )
        for i in range(7)
    )
    orig_build = nest_mod.build_program

    def paged_build(
        sched: sc.ScheduleIr,
        v: VisaIr,
        e: Envelope,
        m: Machine,
        cfg: BuildConfig | None = None,
    ) -> Program:
        p = orig_build(sched, v, e, m, cfg)
        cap = cfg.page_budget if cfg is not None and cfg.page_budget else len(alt_choices)
        chosen = (
            cfg.layout_overrides[sc.OpId(0)]
            if cfg is not None and cfg.layout_overrides is not None
            else (alt_choices[:cap] if (cfg and cfg.page_budget) else alt_choices)
        )
        res_choices = (
            alt_choices[cap:]
            if (cfg is not None and cfg.page_budget and cfg.layout_overrides is None)
            else ()
        )
        op_costs = {
            sc.OpId(0): {
                (0, lu, 0, False): (
                    ShapeCost(
                        Interval(
                            Duration.from_ticks(100 if lc == alt_choices[6] else 1000 + lu * 50),
                            Duration.from_ticks(100 if lc == alt_choices[6] else 1000 + lu * 50),
                        ),
                        work.Memory(),
                        work.Memory(),
                        frozenset({ResourceId.MAIN}),
                    ),
                )
                for lu, lc in enumerate(chosen)
            }
        }
        fp = (
            {
                sc.OpId(0): DomainPage(
                    active=chosen,
                    residual=res_choices,
                    stats=FrontierStats(
                        raw=7, canonical=7, active=len(chosen), deferred=len(res_choices)
                    ),
                    bound=0.0,
                )
            }
            if res_choices
            else {}
        )
        return replace(
            p,
            variables=replace(
                p.variables,
                tensor=TensorVars({sc.OpId(0): chosen}, ()),
                method=MethodVars({sc.OpId(0): (op0.method,)}),
            ),
            parameters=replace(
                p.parameters,
                op_costs=op_costs,
                horizons=(5000,),
            ),
            objective=Objective(
                ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(100),), 1, 1000
            ),
            frontier_pages=fp,
        )

    assert base_lc.is_base
    monkeypatch.setattr(nest_mod, "build_program", paged_build)
    res = solve_nests(
        ir, visa, NestQuery(env, resolve_target(mach), Duration(5_000_000), page_budget=4)
    )
    assert isinstance(res, nest_mod.RegionSolved)
    assert res.optimal
    assert res.solution.sequence.timings[0].period == 100
    assert abs(res.primal_upper - 1.0) <= 1e-4


def test_timed_out_cheapest_nest_preserves_safe_lb_without_bogus_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timed-out cheapest nest keeps its safe LB in global `L` and prevents false `Optimal`."""
    mach = Machine()
    hbm = make_bf16_hbm("RowCap", 128, 128)
    dm = make_bf16_dm("RowTile", 64, 128)
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    c1 = sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(5), out=sc.ValId(6))
    c2 = sc.Carry(init=sc.ValId(7), param=sc.ValId(8), result=sc.ValId(11), out=sc.ValId(12))
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(c1, c2),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                params=(sc.TensorParam(tensor=dm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), loop_t),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(2)), loop_t, sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(5),),
                aliases=((0, 0),),
            ),
            sc.Op(
                id=sc.OpId(2),
                op="Transfer",
                params=(sc.TensorParam(tensor=dm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), loop_t),
                outs=(sc.ValId(9),),
            ),
            sc.Op(
                id=sc.OpId(3),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(8)), loop_t, sc.Val(val=sc.ValId(9))),
                outs=(sc.ValId(11),),
                aliases=((0, 0),),
            ),
        ),
    )
    ir = sc.ScheduleIr(
        family="timeout_lb",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(6), sc.ValId(12)),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): hbm,
            sc.ValId(3): dm,
            sc.ValId(5): hbm,
            sc.ValId(6): hbm,
            sc.ValId(7): hbm,
            sc.ValId(8): hbm,
            sc.ValId(9): dm,
            sc.ValId(11): hbm,
            sc.ValId(12): hbm,
        },
        body=(sc.Empty(out=sc.ValId(1)), sc.Empty(out=sc.ValId(7)), fold),
    )
    rd = work.Hbm("op:0", 64 * 128 * 2, 256, work.HbmDirection.READ, work.Engine.TDMA)
    wr = work.Hbm("op:1", 64 * 128 * 2, 256, work.HbmDirection.WRITE, work.Engine.TDMA)
    visa = VisaIr(
        function="timeout_lb",
        chips=1,
        ops={
            sc.OpId(0): OpWork(items=(rd,)),
            sc.OpId(1): OpWork(items=(wr,)),
            sc.OpId(2): OpWork(items=(rd,)),
            sc.OpId(3): OpWork(items=(wr,)),
        },
    )
    env = Envelope((AxisRange("Row", range(128, 129)),))

    call_n = 0
    orig_solve = csp.solve_program

    def timeout_first(prog: Program, budget: float = 5.0, **kwargs: object) -> object:
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return csp.Unknown(dual=0.75)
        return orig_solve(prog, budget=budget)

    monkeypatch.setattr(csp, "solve_program", timeout_first)
    res = solve_nests(ir, visa, NestQuery(env, resolve_target(mach), Duration(5_000_000)))
    assert isinstance(res, nest_mod.RegionSolved)
    assert not res.optimal, "timed-out cheapest nest must NOT allow Optimal claim"
    assert res.dual_lower <= 0.75 + 1e-6, (
        f"global L={res.dual_lower} dropped timed-out nest's safe LB 0.75"
    )


def test_bound_inversion_rejected_never_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    """`L > U` is rejected as `ModelInvalid` / `Err` everywhere, NEVER silently clamped."""
    mach = Machine()
    dm = make_bf16_dm("RowTile", 64, 128)
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Add",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(1),),
    )
    ir = sc.ScheduleIr(
        family="bound_inv",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): dm, sc.ValId(1): dm},
        body=(op0,),
    )
    ve = work.Ve("op:0", 64 * 128, 1, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=256)
    visa = VisaIr(function="bound_inv", chips=1, ops={sc.OpId(0): OpWork(items=(ve,))})
    env = Envelope((AxisRange("Row", range(64, 65)),))

    out = solve(ir, visa, env, mach, Duration(2_000_000))
    assert isinstance(out, Optimal | Bounded)
    inv_cert = replace(
        out.certificate,
        dual_lower=out.certificate.primal_upper + 0.25,
    )
    inv_out = Bounded(
        schedule=out.schedule,
        objective=RegretBound(out.certificate.dual_lower, out.certificate.primal_upper),
        certificate=inv_cert,
    )
    assert isinstance(certify(inv_out, ir, visa, env, mach), Err)

    # Also verify solve() rejects inverted PartitionSolved instead of clamping min(dual, primal).
    bad_ps = PartitionSolved(
        schedule=out.schedule,
        proof=out.certificate.proof,
        dual_lower=out.certificate.primal_upper + 0.25,
        primal_upper=out.certificate.primal_upper,
        optimal=False,
    )

    def inverted(*args: object, **kwargs: object) -> PartitionSolved:
        return bad_ps

    monkeypatch.setattr(solver_pkg, "partition", inverted)
    res_inv = solve(ir, visa, env, mach, Duration(2_000_000))
    assert isinstance(res_inv, ModelInvalid), f"expected ModelInvalid on L > U, got {res_inv!r}"


def test_same_row_different_context_and_launch_never_collide_in_memo() -> None:
    """Point and rectangle memos key on FULL coordinates + launch digest, never Row alone."""
    mach, comp = Machine(), Compiler.rngd()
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
        family="memo_key",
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
        function="memo_key",
        chips=1,
        digest="memo_d",
        ops={sc.OpId(0): OpWork(items=(leaf,), control=ctrl)},
    )
    ln_small = vc.Launch(digest="memo_d", inputs=(vc.Input(10, (2,)),))
    ln_large = vc.Launch(digest="memo_d", inputs=(vc.Input(10, (16,)),))
    env_ctx1 = Envelope(
        (AxisRange("Row", range(64, 65)), AxisRange("Context", range(128, 129))),
        launches=(((("Row", 64), ("Context", 128)), ln_small),),
    )
    env_ctx2 = Envelope(
        (AxisRange("Row", range(64, 65)), AxisRange("Context", range(4096, 4097))),
        launches=(((("Row", 64), ("Context", 4096)), ln_large),),
    )
    env_same_ctx_diff_ln = Envelope(
        (AxisRange("Row", range(64, 65)), AxisRange("Context", range(128, 129))),
        launches=(((("Row", 64), ("Context", 128)), ln_large),),
    )
    ctx = EvalCtx(ir, visa, Target(mach, comp), tolerance=0.01, deadline=1e12)
    c1 = eval_schedule_at(ir, ctx, env_ctx1, 0, 64)
    c2 = eval_schedule_at(ir, ctx, env_ctx2, 0, 64)
    c3 = eval_schedule_at(ir, ctx, env_same_ctx_diff_ln, 0, 64)
    assert math.isfinite(c1) and math.isfinite(c2) and math.isfinite(c3)
    assert c2 > c1 * 3.0, f"same Row different Context collided in memo: c1={c1}, c2={c2}"
    assert c3 > c1 * 3.0, f"same Row/Context different Launch collided in memo: c1={c1}, c3={c3}"


def test_nonmonotone_2d_interior_overflow_caught_when_corners_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2D interior overflow at `(row=tile+1, context=page+1)` is caught even when corners fit."""
    mach = Machine()
    hbm = make_bf16_hbm("RowCap", 128, 128)
    dm = make_bf16_dm("RowTile", 64, 128)
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    c = sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(5), out=sc.ValId(6))
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(c,),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                params=(sc.TensorParam(tensor=dm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), loop_t),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Add",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(3)), sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(4),),
            ),
            sc.Op(
                id=sc.OpId(2),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(2)), loop_t, sc.Val(val=sc.ValId(4))),
                outs=(sc.ValId(5),),
                aliases=((0, 0),),
            ),
        ),
    )
    ir = sc.ScheduleIr(
        family="nonmono_2d",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(6),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): hbm,
            sc.ValId(3): dm,
            sc.ValId(4): dm,
            sc.ValId(5): hbm,
            sc.ValId(6): hbm,
        },
        body=(sc.Empty(out=sc.ValId(1)), fold),
    )
    ve = work.Ve("op:1", 64 * 128, 1, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=256)
    visa = VisaIr(function="nonmono_2d", chips=1, ops={sc.OpId(1): OpWork(items=(ve,))})
    env = Envelope((AxisRange("Row", range(1, 129)), AxisRange("Context", range(1, 129))))

    orig_eval = cegis_mod.eval_schedule_point
    visited_2d: set[tuple[int, int]] = set()

    def trap_interior(sched: sc.ScheduleIr, ctx: EvalCtx, pt_env: Envelope) -> float:
        ax_m = {a.axis: a.span.start for a in pt_env.axes}
        r_v, c_v = ax_m["Row"], ax_m["Context"]
        visited_2d.add((r_v, c_v))
        if r_v == 65 and c_v == 65:
            return math.inf
        return orig_eval(sched, ctx, pt_env)

    part_module = importlib.import_module("furiosa_opt_scheduler.search.solver.partition")
    monkeypatch.setattr(cegis_mod, "eval_schedule_point", trap_interior)
    monkeypatch.setattr(part_module, "eval_schedule_point", trap_interior)
    res = partition(ir, visa, env, Target(mach, Compiler.ideal()), Duration(4_000_000))
    assert (65, 65) in visited_2d, "2D interior point (row=tile+1, context=page+1) was never probed"
    is_opt_leaf = (
        isinstance(res, PartitionSolved) and isinstance(res.proof, LeafProof) and res.optimal
    )
    assert not is_opt_leaf


def test_two_separately_fitting_arms_exceeding_code_region_rejected_for_single_task() -> None:
    """Two arms each <= 2,621,440 B whose union > 2,621,440 B are rejected for single-task split."""
    mach = Machine()
    hbm_w = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="Hidden", size=4096),
    )
    hbm_out = make_bf16_hbm("RowCap", 192, 4096)
    dm_w = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Stride(inner=mp.Symbol(symbol="Hidden", size=4096), stride=16),
        element=mp.Modulo(inner=mp.Symbol(symbol="Hidden", size=4096), modulo=16),
    )
    dm_x = make_bf16_dm("RowTile", 64, 4096)
    sched = sc.ScheduleIr(
        family="code_region_union",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(6),),
        values={
            sc.ValId(0): hbm_w,
            sc.ValId(1): dm_w,
            sc.ValId(2): hbm_out,
            sc.ValId(3): hbm_out,
            sc.ValId(4): dm_x,
            sc.ValId(5): hbm_out,
            sc.ValId(6): hbm_out,
        },
        body=(
            sc.Empty(out=sc.ValId(2)),
            sc.Fold(
                axis="Row",
                tile=64,
                start=sc.Start(axis="Row"),
                end=sc.End(axis="Row"),
                var="t",
                carries=(
                    sc.Carry(
                        init=sc.ValId(2), param=sc.ValId(3), result=sc.ValId(5), out=sc.ValId(6)
                    ),
                ),
                body=(
                    sc.Op(
                        id=sc.OpId(0),
                        op="Transfer",
                        method=mt.TdmaMethod(),
                        args=(sc.Val(val=sc.ValId(0)),),
                        outs=(sc.ValId(1),),
                    ),
                    sc.Op(
                        id=sc.OpId(1),
                        op="Contract",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(1)), sc.Idx(index=sc.Loop(var="t"))),
                        outs=(sc.ValId(4),),
                    ),
                    sc.Op(
                        id=sc.OpId(2),
                        op="Transfer",
                        method=mt.TdmaMethod(),
                        args=(
                            sc.Val(val=sc.ValId(4)),
                            sc.Val(val=sc.ValId(3)),
                            sc.Idx(index=sc.Loop(var="t")),
                        ),
                        outs=(sc.ValId(5),),
                        aliases=((1, 0),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="code_region_union",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                (work.Hbm("op:0", 200_000_000, 256, work.HbmDirection.READ, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork(
                (
                    work.Dpe(
                        "op:1",
                        2_000_000_000,
                        mp.Scalar.F8E4M3,
                        work.ComputeUnit.MAIN,
                        axes=("RowTile",),
                    ),
                ),
                axes={"RowTile": 64},
            ),
            sc.OpId(2): OpWork(
                (
                    work.Hbm(
                        "op:2",
                        524_288,
                        256,
                        work.HbmDirection.WRITE,
                        work.Engine.TDMA,
                        axes=("RowTile",),
                    ),
                ),
                axes={"RowTile": 64},
            ),
        },
    )
    # 3 ops * 500_000 B = 1_500_000 B <= 2_621_440 B (each arm fits alone),
    # but two arms = 3_000_000 B + branch > 2_621_440 B (union exceeds single code region!).
    comp = Compiler(
        rev="region_union",
        code_region_bytes=CODE_REGION_BYTES,
        code_op_bytes=500_000,
    )
    env = Envelope((AxisRange("Row", range(96, 193)),))
    res = partition(sched, visa, env, Target(mach, comp, tolerance=0.01), Duration(4_000_000))
    assert isinstance(res, PartitionSolved)
    assert isinstance(res.proof, LeafProof), "union exceeding 2,621,440 B must not emit a split"
    assert comp.estimate_code_bytes(len(collect_ops(res.schedule.body))) <= CODE_REGION_BYTES


def test_benders_matches_brute_force_global_dual_across_small_trees() -> None:
    """Benders `solve_benders` matches brute-force global OPT (`L == OPT == U`) on <= 6-op trees."""
    mach = Machine()
    dm = make_bf16_dm("RowTile", 64, 128)
    lc0 = LayoutChoice(MappingProxyType({}), dm, is_base=True)
    lc1 = LayoutChoice(MappingProxyType({}), dm, is_base=False)
    m_main = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    m_sub = mt.DirectMethod(tu=work.ComputeUnit.SUB)
    sh = Shape((("Row", 64),))

    # 3-op diamond: op0 -> op1, op0 -> op2, each with 2 layouts, 2 methods, and edge transfer cost.
    op_ids = (sc.OpId(0), sc.OpId(1), sc.OpId(2))
    durs_op = {
        (0, 0, 0): 40,
        (0, 0, 1): 55,
        (0, 1, 0): 35,
        (0, 1, 1): 50,
        (1, 0, 0): 60,
        (1, 0, 1): 45,
        (1, 1, 0): 50,
        (1, 1, 1): 30,
        (2, 0, 0): 50,
        (2, 0, 1): 35,
        (2, 1, 0): 70,
        (2, 1, 1): 40,
    }
    eng_of_m = {0: ResourceId.MAIN, 1: ResourceId.SUB}
    dm_of_l = {0: 400, 1: 700}
    dm_lim = 1500

    op_costs = {
        oid: {
            (0, lu, mu, False): (
                ShapeCost(
                    Interval(
                        Duration.from_ticks(durs_op[(int(oid), lu, mu)]),
                        Duration.from_ticks(durs_op[(int(oid), lu, mu)]),
                    ),
                    work.Memory(dm=dm_of_l[lu]),
                    work.Memory(),
                    frozenset({eng_of_m[mu]}),
                ),
            )
            for lu in (0, 1)
            for mu in (0, 1)
        }
        for oid in op_ids
    }
    plan_fast = TransferPlan(
        TransferKind.DIRECT, None, (work.Sram("e", 1024, 1, False, 32),), work.ComputeUnit.SUB
    )
    ed01 = EdgeDomain(
        EdgeId(0),
        sc.OpId(0),
        sc.OpId(1),
        sc.ValId(10),
        plans={(0, 1): (plan_fast,), (1, 0): (plan_fast,)},
        distance=0,
        scope=ShiftScope.NONE,
    )
    ed02 = EdgeDomain(
        EdgeId(1),
        sc.OpId(0),
        sc.OpId(2),
        sc.ValId(10),
        plans={(0, 1): (plan_fast,), (1, 0): (plan_fast,)},
        distance=0,
        scope=ShiftScope.NONE,
    )
    edge_costs = {
        EdgeId(0): {
            (0, 0, 1, 0): (
                ShapeCost(
                    Interval(Duration.from_ticks(15), Duration.from_ticks(15)),
                    work.Memory(dm=100),
                    work.Memory(),
                    frozenset({ResourceId.SUB}),
                ),
            ),
            (0, 1, 0, 0): (
                ShapeCost(
                    Interval(Duration.from_ticks(20), Duration.from_ticks(20)),
                    work.Memory(dm=100),
                    work.Memory(),
                    frozenset({ResourceId.SUB}),
                ),
            ),
        },
        EdgeId(1): {
            (0, 0, 1, 0): (
                ShapeCost(
                    Interval(Duration.from_ticks(18), Duration.from_ticks(18)),
                    work.Memory(dm=100),
                    work.Memory(),
                    frozenset({ResourceId.SUB}),
                ),
            ),
            (0, 1, 0, 0): (
                ShapeCost(
                    Interval(Duration.from_ticks(25), Duration.from_ticks(25)),
                    work.Memory(dm=100),
                    work.Memory(),
                    frozenset({ResourceId.SUB}),
                ),
            ),
        },
    }
    precs = (
        Precedence(0, 1, distance=0, scope=ShiftScope.NONE),
        Precedence(0, 2, distance=0, scope=ShiftScope.NONE),
    )
    main_dems = tuple(Demand(int(o), Span(int(o), (int(o),)), 1, Guard(method=0)) for o in op_ids)
    sub_dems = tuple(Demand(int(o), Span(int(o), (int(o),)), 1, Guard(method=1)) for o in op_ids)
    dm_dems = (
        Demand(0, Span(0, (0, 1, 2)), dm_of_l[0], Guard(layout=0)),
        Demand(0, Span(0, (0, 1, 2)), dm_of_l[1], Guard(layout=1)),
        Demand(1, Span(1, (1,)), dm_of_l[0], Guard(layout=0)),
        Demand(1, Span(1, (1,)), dm_of_l[1], Guard(layout=1)),
        Demand(2, Span(2, (2,)), dm_of_l[0], Guard(layout=0)),
        Demand(2, Span(2, (2,)), dm_of_l[1], Guard(layout=1)),
    )
    caps = (
        Capacity(int(ResourceId.MAIN), 0, 1, main_dems, enforce_zero_duration=False),
        Capacity(int(ResourceId.SUB), 0, 1, sub_dems, enforce_zero_duration=False),
        Capacity(int(ResourceId.DM), 0, dm_lim, dm_dems, enforce_zero_duration=True),
    )
    seq_v = SequenceVars(
        folds={},
        hoistable=frozenset(),
        shift_max={o: 0 for o in op_ids},
        fold_of={o: None for o in op_ids},
        segments=(SegmentSpec((), "", (0, 1, 2), None),),
    )
    prog = Program(
        Variables(
            op_ids,
            seq_v,
            TensorVars({o: (lc0, lc1) for o in op_ids}, (ed01, ed02)),
            MethodVars({o: (m_main, m_sub) for o in op_ids}),
        ),
        Parameters(
            (sh,),
            op_costs,
            edge_costs,
            (500,),
            {int(ResourceId.MAIN): 1, int(ResourceId.SUB): 1, int(ResourceId.DM): dm_lim},
        ),
        (*precs, *caps),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(100),), 1, 1000),
    )

    # Brute-force over all 2^3 layouts x 2^3 methods = 64 structural points.
    bf_best = math.inf
    for l0, l1, l2 in itertools.product((0, 1), repeat=3):
        for m0, m1, m2 in itertools.product((0, 1), repeat=3):
            fixed_oc = {
                sc.OpId(i): {(0, li, mi, False): op_costs[sc.OpId(i)][(0, li, mi, False)]}
                for i, (li, mi) in enumerate(((l0, m0), (l1, m1), (l2, m2)))
            }
            sub_p = replace(
                prog,
                parameters=replace(prog.parameters, op_costs=fixed_oc),
            )
            r_sub = csp.solve_program(sub_p, budget=1.0)
            if isinstance(r_sub, csp.Optimal):
                assert isinstance(check_solution(prog, r_sub.solution), Ok)
                bf_best = min(bf_best, r_sub.primal)

    res = csp.solve_benders(prog, budget=5.0)
    assert isinstance(res, csp.Optimal), f"expected Optimal from Benders, got {res!r}"
    assert isinstance(check_solution(prog, res.solution), Ok)
    assert res.dual <= bf_best + 1e-6
    assert abs(res.primal - bf_best) <= 1e-4
    assert abs(res.dual - res.primal) <= 1e-4
    assert mach.chip.slices > 0
