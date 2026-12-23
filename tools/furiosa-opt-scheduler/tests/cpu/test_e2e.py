"""End-to-end TDD suite for `solver`, inductive `certify`, `analyze`, and `cli`."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from furiosa_opt_scheduler.cli import (
    AnalyzeReport,
    CertifyReport,
    CompareReport,
    DiffReport,
    ExitCode,
    run_cli,
)
from furiosa_opt_scheduler.cost.events import Shape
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
    Branch,
    Carry,
    Dm,
    Empty,
    End,
    Fold,
    Hbm,
    Idx,
    Loop,
    Op,
    OpId,
    Scaled,
    ScaleFormat,
    ScheduleIr,
    Start,
    Trf,
    Val,
    ValId,
    ValueType,
)
from furiosa_opt_scheduler.ir.schedule.method import (
    Broadcast1,
    DirectMethod,
    SwitchMethod,
    TdmaMethod,
    TransposedBroadcast1,
)
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import (
    AxisRange,
    Bounded,
    Certificate,
    Envelope,
    FloorLevel,
    LeafProof,
    Optimal,
    RegretBound,
    SplitProof,
    analyze,
    certify,
    compose_branch,
    hierarchy,
    lower_derivation,
    relax,
    solve,
)
from furiosa_opt_scheduler.search.program import (
    BuildConfig,
    EdgeDomain,
    EdgeId,
    MethodSol,
    SequenceSol,
    ShapeTiming,
    ShiftScope,
    Solution,
    TensorSol,
    TransferKind,
    TransferPlan,
    build_program,
)
from furiosa_opt_scheduler.search.solver.partition import proof_primal_upper
from furiosa_opt_scheduler.search.space import LayoutChoice


def make_hbm(rows: int, cols: int) -> Hbm:
    return Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Pair(
            left=Symbol(symbol="RowCap", size=rows), right=Symbol(symbol="Hidden", size=cols)
        ),
    )


def make_dm(row_tile: int, cols: int, stride: int = 16) -> Dm:
    col = Symbol(symbol="Hidden", size=cols)
    row = Symbol(symbol="RowTile", size=row_tile)
    return Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=col, stride=stride),
        element=Pair(left=row, right=Modulo(inner=col, modulo=stride)),
    )


def make_trf(row_tile: int, cols: int) -> Trf:
    col = Symbol(symbol="Hidden", size=cols)
    row = Symbol(symbol="RowTile", size=row_tile)
    return Trf(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=col, stride=16),
        lane=Broadcast(size=1),
        element=Pair(left=row, right=Modulo(inner=col, modulo=16)),
    )


def make_tiled_block(row_tile: int = 64, cols: int = 4096) -> tuple[ScheduleIr, VisaIr]:
    """Builds a minimal tiled HBM -> DM -> VE -> DM -> HBM `ScheduleIr` + matching `VisaIr`."""
    hbm = make_hbm(1024, cols)
    dm = make_dm(row_tile, cols)
    values: dict[ValId, ValueType] = {
        ValId(0): hbm,
        ValId(1): hbm,
        ValId(2): hbm,
        ValId(3): dm,
        ValId(4): dm,
        ValId(5): hbm,
        ValId(6): hbm,
    }
    body = (
        Empty(out=ValId(1)),
        Fold(
            axis="Row",
            tile=row_tile,
            start=Start(axis="Row"),
            end=End(axis="Row"),
            var="t",
            carries=(Carry(init=ValId(1), param=ValId(2), result=ValId(5), out=ValId(6)),),
            body=(
                Op(
                    id=OpId(0),
                    op="Transfer",
                    method=TdmaMethod(),
                    args=(Val(val=ValId(0)), Idx(index=Loop(var="t"))),
                    outs=(ValId(3),),
                ),
                Op(
                    id=OpId(1),
                    op="Normalize",
                    method=DirectMethod(tu=ComputeUnit.MAIN),
                    args=(Val(val=ValId(3)),),
                    outs=(ValId(4),),
                ),
                Op(
                    id=OpId(2),
                    op="Transfer",
                    method=TdmaMethod(),
                    args=(Val(val=ValId(2)), Val(val=ValId(4)), Idx(index=Loop(var="t"))),
                    outs=(ValId(5),),
                    aliases=((0, 0),),
                ),
            ),
        ),
    )
    sched = ScheduleIr(
        family="test::tiled",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(6),),
        values=values,
        body=body,
    )
    visa = VisaIr(
        function="forward",
        chips=1,
        ops={
            OpId(0): OpWork(
                items=(work.Hbm("op:0", row_tile * cols * 2, 256, HbmDirection.READ, Engine.TDMA),)
            ),
            OpId(1): OpWork(
                items=(
                    work.Ve("op:1", row_tile * cols * 4, 4, ComputeUnit.MAIN, dtype=Scalar.BF16),
                )
            ),
            OpId(2): OpWork(
                items=(work.Hbm("op:2", row_tile * cols * 2, 256, HbmDirection.WRITE, Engine.TDMA),)
            ),
        },
    )
    return sched, visa


def test_certify_has_zero_solver_or_ortools_imports() -> None:
    """TCB isolation: `certify/check/certificate/branch` never import solver or ortools."""
    base = Path(__file__).resolve().parents[2] / "furiosa_opt_scheduler" / "search"
    for name in ("certify.py", "check.py", "certificate.py", "branch.py"):
        tree = ast.parse((base / name).read_text(encoding="utf-8"), filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "ortools" not in alias.name
                    assert "solver" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "ortools" not in mod
                assert "solver" not in mod
                assert all(a.name != "solver" for a in node.names)


def test_single_regime_solve_certify_emit_rust() -> None:
    """Single-regime `solve -> certify == Ok -> emit_rust` produces valid SSA and Rust."""
    sched, visa = make_tiled_block()
    env = Envelope((AxisRange("Row", range(64, 257)),))
    machine = Machine()
    outcome = solve(sched, visa, env, machine, Duration(3_000_000.0))
    assert isinstance(outcome, Optimal | Bounded)
    cert_res = certify(outcome, sched, visa, env, machine)
    assert isinstance(cert_res, Ok), f"certify failed: {cert_res}"
    certified = cert_res.value
    assert certified.floor_ratio >= 1.0 - 1e-6
    rust = emit_rust(certified.schedule, imports=("crate::demo::*",))
    assert "pub fn forward<S: Sequencer, I0>(" in rust
    assert "use crate::ops::prelude::*;" in rust
    assert "use crate::schedule::prelude::*;" in rust
    assert "use furiosa_opt_std::prelude::*;" in rust
    assert "use crate::demo::*;" in rust
    assert "I0: TensorDesc," in rust
    assert "for<'a> Op<(&'a I0, usize), Output = mapping::" in rust
    assert "pub mod mapping" in rust
    assert isinstance(certified.schedule.check(), Ok)


def test_multi_regime_split_proof_and_tamper_rejection() -> None:
    """Inductive `SplitProof` composes `Branch`, certifies cleanly, and rejects tampering."""
    sched, visa = make_tiled_block()
    machine = Machine()
    env_full = Envelope((AxisRange("Row", range(16, 257)),))
    env_lo = Envelope((AxisRange("Row", range(16, 65)),))
    env_hi = Envelope((AxisRange("Row", range(65, 257)),))

    out_lo = solve(sched, visa, env_lo, machine, Duration(2_000_000.0))
    out_hi = solve(sched, visa, env_hi, machine, Duration(2_000_000.0))
    assert isinstance(out_lo, Optimal | Bounded)
    assert isinstance(out_hi, Optimal | Bounded)

    comp = compose_branch("Row", 64, out_lo.schedule, out_hi.schedule)
    assert isinstance(comp, Ok)
    assert isinstance(comp.value.body[0], Branch)

    split_proof = SplitProof("Row", 64, out_lo.certificate.proof, out_hi.certificate.proof)
    dual = min(out_lo.certificate.dual_lower, out_hi.certificate.dual_lower)
    primal = proof_primal_upper(split_proof, Compiler())
    combined = Bounded(
        schedule=comp.value,
        objective=RegretBound(min(dual, primal), primal),
        certificate=Certificate(split_proof, dual, primal),
    )
    ok_res = certify(combined, sched, visa, env_full, machine)
    assert isinstance(ok_res, Ok), f"split certify failed: {ok_res}"
    rust = emit_rust(ok_res.value.schedule)
    assert "s.branch(" in rust

    # Tamper 1: wrong threshold in SplitProof
    bad_th = replace(
        combined,
        certificate=replace(
            combined.certificate,
            proof=SplitProof("Row", 32, out_lo.certificate.proof, out_hi.certificate.proof),
        ),
    )
    assert isinstance(certify(bad_th, sched, visa, env_full, machine), Err)

    # Tamper 2: tampered emitted schedule
    bad_sched = replace(combined, schedule=out_lo.schedule)
    assert isinstance(certify(bad_sched, sched, visa, env_full, machine), Err)

    # Tamper 3: impossible primal bound
    bad_bound = replace(
        combined,
        certificate=replace(combined.certificate, primal_upper=0.01, dual_lower=0.01),
    )
    assert isinstance(certify(bad_bound, sched, visa, env_full, machine), Err)


def test_loop_nest_fuse_fission_and_bnb_bounds() -> None:
    """Two adjacent parallel `Fold(Row)` loops trigger `Fuse` in `loop_nests` with sound bounds."""
    hbm = make_hbm(256, 2048)
    dm = make_dm(64, 2048)
    values: dict[ValId, ValueType] = {
        ValId(0): hbm,
        ValId(1): hbm,
        ValId(2): hbm,
        ValId(3): dm,
        ValId(4): hbm,
        ValId(5): hbm,
        ValId(6): hbm,
        ValId(7): hbm,
        ValId(8): dm,
        ValId(9): hbm,
        ValId(10): hbm,
    }
    body = (
        Empty(out=ValId(1)),
        Fold(
            axis="Row",
            tile=64,
            start=Start(axis="Row"),
            end=End(axis="Row"),
            var="t0",
            carries=(Carry(init=ValId(1), param=ValId(2), result=ValId(4), out=ValId(5)),),
            body=(
                Op(
                    id=OpId(0),
                    op="Transfer",
                    method=TdmaMethod(),
                    args=(Val(val=ValId(0)), Idx(index=Loop(var="t0"))),
                    outs=(ValId(3),),
                ),
                Op(
                    id=OpId(1),
                    op="Transfer",
                    method=TdmaMethod(),
                    args=(Val(val=ValId(2)), Val(val=ValId(3)), Idx(index=Loop(var="t0"))),
                    outs=(ValId(4),),
                    aliases=((0, 0),),
                ),
            ),
        ),
        Empty(out=ValId(6)),
        Fold(
            axis="Row",
            tile=64,
            start=Start(axis="Row"),
            end=End(axis="Row"),
            var="t1",
            carries=(Carry(init=ValId(6), param=ValId(7), result=ValId(9), out=ValId(10)),),
            body=(
                Op(
                    id=OpId(2),
                    op="Transfer",
                    method=TdmaMethod(),
                    args=(Val(val=ValId(0)), Idx(index=Loop(var="t1"))),
                    outs=(ValId(8),),
                ),
                Op(
                    id=OpId(3),
                    op="Transfer",
                    method=TdmaMethod(),
                    args=(Val(val=ValId(7)), Val(val=ValId(8)), Idx(index=Loop(var="t1"))),
                    outs=(ValId(9),),
                    aliases=((0, 0),),
                ),
            ),
        ),
    )
    sched = ScheduleIr(
        family="test::two_folds",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(5), ValId(10)),
        values=values,
        body=body,
    )
    visa = VisaIr(
        function="forward",
        chips=1,
        ops={
            OpId(0): OpWork(items=(work.Hbm("op:0", 262144, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork(
                items=(work.Hbm("op:1", 262144, 256, HbmDirection.WRITE, Engine.TDMA),)
            ),
            OpId(2): OpWork(items=(work.Hbm("op:2", 262144, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(3): OpWork(
                items=(work.Hbm("op:3", 262144, 256, HbmDirection.WRITE, Engine.TDMA),)
            ),
        },
    )
    env = Envelope((AxisRange("Row", range(128, 129)),))
    machine = Machine()
    outcome = solve(sched, visa, env, machine, Duration(3_000_000.0))
    assert isinstance(outcome, Optimal | Bounded)
    assert outcome.certificate.dual_lower <= outcome.certificate.primal_upper + 1e-6
    cert_res = certify(outcome, sched, visa, env, machine)
    assert isinstance(cert_res, Ok), f"loop nest certify failed: {cert_res}"


def test_derivation_grouped_transfer_relayout_remove_shift_and_reorder() -> None:
    """`lower_derivation` groups multi-consumer transfers and applies all 3 rewrite axes."""
    dm = make_dm(64, 4096)
    trf = make_trf(64, 4096)
    hbm = make_hbm(64, 4096)
    values: dict[ValId, ValueType] = {
        ValId(0): hbm,
        ValId(1): dm,
        ValId(2): dm,
        ValId(3): dm,
        ValId(4): dm,
        ValId(5): dm,
    }
    sched = ScheduleIr(
        family="test::deriv",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(4), ValId(5)),
        values=values,
        body=(
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                carries=(),
                body=(
                    Op(
                        id=OpId(0),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(0)),),
                        outs=(ValId(1),),
                    ),
                    Op(
                        id=OpId(1),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(1)),),
                        outs=(ValId(2),),
                    ),
                    Op(
                        id=OpId(2),
                        op="Normalize",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(1)),),
                        outs=(ValId(3),),
                    ),
                ),
            ),
            Op(
                id=OpId(3),
                op="Normalize",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)),),
                outs=(ValId(4),),
            ),
            Op(
                id=OpId(4),
                op="Normalize",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)),),
                outs=(ValId(5),),
            ),
        ),
    )
    visa = VisaIr(
        function="forward",
        chips=1,
        ops={
            OpId(0): OpWork(items=(work.Hbm("op:0", 524288, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork(items=(work.Sram("op:1", 524288, 4, False, 512),)),
            OpId(2): OpWork(
                items=(work.Ve("op:2", 524288, 4, ComputeUnit.MAIN, dtype=Scalar.BF16),)
            ),
            OpId(3): OpWork(
                items=(work.Ve("op:3", 524288, 4, ComputeUnit.MAIN, dtype=Scalar.BF16),)
            ),
            OpId(4): OpWork(
                items=(work.Ve("op:4", 524288, 4, ComputeUnit.MAIN, dtype=Scalar.BF16),)
            ),
        },
    )
    env = Envelope((AxisRange("Layer", range(4, 5)),))
    machine = Machine()
    prog = build_program(sched, visa, env, machine)
    ten_v = prog.variables.tensor
    layouts = dict(ten_v.layouts)
    layouts[OpId(3)] = (LayoutChoice(MappingProxyType({ValId(0): trf}), dm),)
    layouts[OpId(4)] = (LayoutChoice(MappingProxyType({ValId(0): trf}), dm),)
    elided_idx = next((i for i, lc in enumerate(layouts[OpId(1)]) if lc.elided), 0)
    plan_in = TransferPlan(TransferKind.DMA_COPY, None, ())
    in_edges = (
        EdgeDomain(EdgeId(0), None, OpId(3), ValId(0), {(0, 0): (plan_in,)}, 0, ShiftScope.NONE),
        EdgeDomain(EdgeId(1), None, OpId(4), ValId(0), {(0, 0): (plan_in,)}, 0, ShiftScope.NONE),
    )
    patched_prog = replace(
        prog,
        variables=replace(
            prog.variables, tensor=replace(ten_v, layouts=layouts, edges=in_edges)
        ),
    )

    sol = Solution(
        sequence=SequenceSol(
            tiles={0: 1},
            hoists={i: False for i in range(5)},
            shifts={0: 1, 1: 0, 2: 0, 3: 0, 4: 0},
            timings=(
                ShapeTiming(
                    shape=0,
                    period=100,
                    starts={0: 0, 1: 10, 2: 20, 3: 50, 4: 10},
                    ends={0: 10, 1: 20, 2: 30, 3: 60, 4: 20},
                    edge_starts={0: 0, 1: 0},
                ),
            ),
            ranks={(): (4, 3), ((0, 0),): (0, 1, 2)},
            edge_ranks={0: 0, 1: 1},
            edge_shifts={0: 0, 1: 0},
        ),
        tensor=TensorSol(layouts={0: 0, 1: elided_idx, 2: 0, 3: 0, 4: 0}, edges={0: 0, 1: 0}),
        method=MethodSol(methods={i: 0 for i in range(5)}),
    )
    d_res = lower_derivation(sched, patched_prog, sol, machine, {"Layer": 4})
    assert isinstance(d_res, Ok), f"lower_derivation failed: {d_res}"
    deriv = d_res.value
    insert_rules = [r for r in deriv.steps if isinstance(r, rw.InsertTransfer)]
    assert len(insert_rules) == 2
    assert all(r.producer == ValId(0) for r in insert_rules)
    assert {c for r in insert_rules for c in r.consumers} == {OpId(3), OpId(4)}
    assert any(isinstance(r, rw.RemoveTransfer) and r.op_id == OpId(1) for r in deriv.steps)
    assert any(isinstance(r, rw.Shift) and r.axis == "Layer" for r in deriv.steps)
    assert any(isinstance(r, rw.Reorder) for r in deriv.steps)
    rep = rw.replay(sched, deriv.steps, machine, {"Layer": 4})
    assert isinstance(rep, Ok) and rep.value.value == deriv.value
    assert isinstance(deriv.value.check(), Ok)
    assert len(collect_ops(deriv.value.body)) >= 5


def test_analyze_hierarchy_monotone_and_relax() -> None:
    """`analyze.hierarchy` is monotone `F0 <= F1 <= F2 <= F3 <= F4 <= U`, and `relax` works."""
    sched, visa = make_tiled_block()
    shape = Shape((("Row", 128),))
    machine = Machine()
    h_res = hierarchy(sched, visa, shape, machine, Duration(3_000_000.0))
    assert isinstance(h_res, Ok), f"hierarchy failed: {h_res}"
    hier = h_res.value
    levels = tuple(st.level for st in hier.stages)
    assert levels == (
        FloorLevel.PHYSICAL,
        FloorLevel.PRECEDENCE,
        FloorLevel.ENGINES,
        FloorLevel.MEMORY,
        FloorLevel.COUPLING,
    )
    for prev, cur in zip(hier.stages, hier.stages[1:], strict=False):
        assert prev.lower <= cur.lower + Duration(1e-3)
    assert hier.primal is not None
    assert hier.stages[-1].lower <= hier.primal + Duration(1e-3)

    env = Envelope((AxisRange("Row", range(128, 129)),))
    prog = build_program(sched, visa, env, machine, BuildConfig(compiler=Compiler()))
    r_res = relax(prog, 2.0, Duration(2_000_000.0))
    assert isinstance(r_res, Ok)
    assert r_res.value.gain is not None

    bad_scale = relax(prog, 0.5, Duration(500_000.0))
    assert isinstance(bad_scale, Err)
    assert bad_scale.error.kind is analyze.ViolationKind.MODEL_INVALID


def test_cli_all_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `optimize`, `certify`, `analyze`, `compare`, and `diff` run end to end."""
    sched, _ = make_tiled_block()
    sched_p = tmp_path / "sched.json"
    visa_p = tmp_path / "visa.json"
    rust_p = tmp_path / "out.rs"
    ir_p = tmp_path / "out.ir.json"
    trace_p = tmp_path / "trace.tsv"
    sched_p.write_text(sched.model_dump_json(indent=2), encoding="utf-8")
    raw_visa: dict[str, object] = {
        "functions": {"forward": {"body": []}},
        "launches": [["forward", {"chip": 1}]],
    }
    visa_p.write_text(json.dumps(raw_visa), encoding="utf-8")

    rc_opt = run_cli(
        [
            "optimize",
            "--schedule",
            str(sched_p),
            "--visa",
            str(visa_p),
            "--axis",
            "Row=64..128",
            "--budget",
            "2s",
            "--rust-out",
            str(rust_p),
            "--ir-out",
            str(ir_p),
            "--import",
            "crate::demo::*",
        ]
    )
    assert rc_opt is ExitCode.OK
    capsys.readouterr()
    rust_txt = rust_p.read_text(encoding="utf-8")
    assert "pub fn forward<S: Sequencer, I0>(" in rust_txt
    assert "use crate::demo::*;" in rust_txt
    assert ir_p.exists()

    rc_cert = run_cli(
        [
            "certify",
            "--schedule",
            str(sched_p),
            "--visa",
            str(visa_p),
            "--axis",
            "Row=64..128",
            "--budget",
            "2s",
        ]
    )
    assert rc_cert is ExitCode.OK
    cert_rep = CertifyReport.model_validate_json(capsys.readouterr().out)
    assert cert_rep.floor_ratio >= 0.0

    rc_an = run_cli(
        [
            "analyze",
            "--schedule",
            str(sched_p),
            "--visa",
            str(visa_p),
            "--axis",
            "Row=64",
            "--budget",
            "2s",
            "--dm-scale",
            "2.0",
        ]
    )
    assert rc_an is ExitCode.OK
    an_rep = AnalyzeReport.model_validate_json(capsys.readouterr().out)
    assert len(an_rep.stages) == 5 and an_rep.counterfactual is not None

    trace_tsv = (
        "kernel=forward\tkind=task\tdur=1000\tlost_hits=0\n"
        "kernel=forward\tscope=op:0\tkind=Tdma\tname=dma_read\tcluster=0\tbegin_cycle=0\tend_cycle=500\n"
        "kernel=forward\tscope=op:1\tkind=Tu\tname=norm\tcluster=0\tbegin_cycle=500\tend_cycle=800\n"
        "kernel=forward\tscope=op:2\tkind=Tdma\tname=dma_write\tcluster=0\tbegin_cycle=800\tend_cycle=1000\n"
    )
    trace_p.write_text(trace_tsv, encoding="utf-8")
    rc_cmp = run_cli(
        [
            "compare",
            "--schedule",
            str(sched_p),
            "--visa",
            str(visa_p),
            "--trace",
            str(trace_p),
            "--axis",
            "Row=64",
        ]
    )
    assert rc_cmp is ExitCode.OK
    cmp_rep = CompareReport.model_validate_json(capsys.readouterr().out)
    assert len(cmp_rep.ops) == 3

    rc_diff = run_cli(["diff", "--upper", str(sched_p), "--lower", str(visa_p)])
    assert rc_diff in (ExitCode.OK, ExitCode.DRIFT_DETECTED)
    diff_rep = DiffReport.model_validate_json(capsys.readouterr().out)
    assert isinstance(diff_rep.has_drift, bool)

    bad_cand = tmp_path / "bad_cand.json"
    bad_ir = sched.model_copy(update={"family": "test::tampered"})
    bad_cand.write_text(bad_ir.model_dump_json(indent=2), encoding="utf-8")
    rc_bad = run_cli(
        [
            "certify",
            "--schedule",
            str(sched_p),
            "--visa",
            str(visa_p),
            "--candidate",
            str(bad_cand),
            "--axis",
            "Row=64..128",
            "--budget",
            "2s",
        ]
    )
    assert rc_bad is ExitCode.VERIFICATION_FAILED


def test_certify_rejects_tampered_solution_constraints() -> None:
    """`certify` rejects tampered `LeafProof` solution timings violating duration or precedence."""
    sched, visa = make_tiled_block()
    env = Envelope((AxisRange("Row", range(64, 65)),))
    machine = Machine()
    outcome = solve(sched, visa, env, machine, Duration(2_000_000.0))
    assert isinstance(outcome, Optimal | Bounded)
    leaf = outcome.certificate.proof
    assert isinstance(leaf, LeafProof)
    tm0 = leaf.solution.sequence.timings[0]
    bad_tm = replace(tm0, starts={k: 0 for k in tm0.starts}, ends={k: 0 for k in tm0.ends})
    bad_sol = replace(leaf.solution, sequence=replace(leaf.solution.sequence, timings=(bad_tm,)))
    bad_out = replace(
        outcome,
        certificate=replace(outcome.certificate, proof=replace(leaf, solution=bad_sol)),
    )
    assert isinstance(certify(bad_out, sched, visa, env, machine), Err)


def test_broadcast_fusion_elides_tdma_and_certifies() -> None:
    """`Switch(1#8) -> Direct -> Tdma(8)` fuses into `TransposedBroadcast1` and elides TDMA."""
    m = Machine()
    hid = Symbol(symbol="Hidden", size=1024)
    row = Symbol(symbol="RowTile", size=16)
    cl2 = Broadcast(size=2)
    ch1 = Broadcast(size=1)
    pad_sl = Pair(
        left=Stride(inner=hid, stride=128), right=Padding(inner=Broadcast(size=1), padding=8)
    )
    bcast_sl = Pair(left=Broadcast(size=8), right=Stride(inner=hid, stride=128))
    dm_in = Dm(
        scalar=Scalar.BF16,
        chip=ch1,
        cluster=cl2,
        slice=Stride(inner=hid, stride=16),
        element=Pair(left=row, right=Modulo(inner=hid, modulo=16)),
    )
    dm_sw = Dm(
        scalar=Scalar.BF16,
        chip=ch1,
        cluster=cl2,
        slice=pad_sl,
        element=Pair(left=row, right=Modulo(inner=hid, modulo=128)),
    )
    q_code_el = Pair(
        left=Modulo(inner=row, modulo=8),
        right=Pair(left=Stride(inner=row, stride=8), right=Modulo(inner=hid, modulo=128)),
    )
    q_sc_el = Pair(left=Stride(inner=Modulo(inner=hid, modulo=128), stride=128), right=row)
    sc_pad = Scaled(
        data=Dm(scalar=Scalar.F8E4M3, chip=ch1, cluster=cl2, slice=pad_sl, element=q_code_el),
        scale=Dm(scalar=Scalar.F32, chip=ch1, cluster=cl2, slice=pad_sl, element=q_sc_el),
        format=ScaleFormat.FP8_BLOCK,
    )
    sc_bcast = Scaled(
        data=Dm(scalar=Scalar.F8E4M3, chip=ch1, cluster=cl2, slice=bcast_sl, element=q_code_el),
        scale=Dm(scalar=Scalar.F32, chip=ch1, cluster=cl2, slice=bcast_sl, element=q_sc_el),
        format=ScaleFormat.FP8_BLOCK,
    )
    sched = ScheduleIr(
        family="test::bcast_fuse",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(3),),
        values={ValId(0): dm_in, ValId(1): dm_sw, ValId(2): sc_pad, ValId(3): sc_bcast},
        body=(
            Op(
                id=OpId(0),
                op="Transfer",
                method=SwitchMethod(tu=ComputeUnit.MAIN, switch=Broadcast1(slice1=8, slice0=1)),
                args=(Val(val=ValId(0)),),
                outs=(ValId(1),),
            ),
            Op(
                id=OpId(1),
                op="Transfer",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(1)),),
                outs=(ValId(2),),
            ),
            Op(
                id=OpId(2),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(2)),),
                outs=(ValId(3),),
            ),
        ),
    )
    visa = VisaIr(
        function="forward",
        chips=1,
        ops={
            OpId(0): OpWork(
                (work.Switch("op:0", 1_048_576, 1, "Broadcast1", 1, 2048, ComputeUnit.MAIN),)
            ),
            OpId(1): OpWork(
                (
                    work.Ve(
                        "op:1", 524_288, 1, ComputeUnit.MAIN, dtype=Scalar.F8E4M3, slice_ops=8192
                    ),
                )
            ),
            OpId(2): OpWork(
                (
                    work.Sram("op:2", 4_194_304, 2, False, 64, cross_pe=True),
                    work.Sram("op:2", 131_072, 2, False, 64, cross_pe=True),
                )
            ),
        },
    )
    env = Envelope((AxisRange("Row", range(64, 65)),))
    out = solve(sched, visa, env, m, Duration(3_000_000.0))
    assert isinstance(out, Optimal | Bounded)
    cert = certify(out, sched, visa, env, m)
    assert isinstance(cert, Ok)
    live = {op.id: op for op in collect_ops(out.schedule.body)}
    assert OpId(2) not in live
    m0 = live[OpId(0)].method
    assert isinstance(m0, SwitchMethod)
    assert isinstance(m0.switch, TransposedBroadcast1)
    assert out.schedule.values[ValId(1)] == dm_sw.model_copy(update={"slice": bcast_sl})


def test_outer_shift_preserves_modulo_phase_via_origin() -> None:
    """`lower_derivation` orders outer-shifted ops at CP-SAT `st_tick` and copies via `origin`."""
    m = Machine()
    hbm_w = make_hbm(64, 128)
    dm_w = make_dm(64, 128)
    sched = ScheduleIr(
        family="test::mod_phase",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(6),),
        values={
            ValId(0): hbm_w,
            ValId(1): dm_w,
            ValId(2): dm_w,
            ValId(3): dm_w,
            ValId(4): dm_w,
            ValId(5): dm_w,
            ValId(6): dm_w,
        },
        body=(
            Empty(out=ValId(4)),
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                carries=(Carry(init=ValId(4), param=ValId(5), result=ValId(3), out=ValId(6)),),
                body=(
                    Op(
                        id=OpId(0),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(0)), Idx(index=Loop(var="l"))),
                        outs=(ValId(1),),
                    ),
                    Op(
                        id=OpId(1),
                        op="Normalize",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(1)),),
                        outs=(ValId(2),),
                    ),
                    Op(
                        id=OpId(2),
                        op="Normalize",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(2)),),
                        outs=(ValId(3),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="forward",
        chips=1,
        ops={
            OpId(0): OpWork((work.Hbm("op:0", 16_384, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork((work.Ve("op:1", 32_768, 2, ComputeUnit.MAIN),)),
            OpId(2): OpWork((work.Ve("op:2", 32_768, 2, ComputeUnit.MAIN),)),
        },
    )
    env = Envelope((AxisRange("Layer", range(4, 5)),))
    prog = build_program(sched, visa, env, m)
    c0 = prog.parameters.op_costs[OpId(0)][(1, 0, 0, False)][0].duration_ticks
    c1 = prog.parameters.op_costs[OpId(1)][(1, 0, 0, False)][0].duration_ticks
    c2 = prog.parameters.op_costs[OpId(2)][(1, 0, 0, False)][0].duration_ticks
    tm = ShapeTiming(
        shape=0,
        period=max(10 + c0, c1 + 50 + c2),
        starts={0: 10, 1: 0, 2: c1 + 50},
        ends={0: 10 + c0, 1: c1, 2: c1 + 50 + c2},
    )
    sol = Solution(
        sequence=SequenceSol(
            tiles={0: 1},
            hoists={0: False, 1: False, 2: False},
            shifts={0: 1, 1: 0, 2: 0},
            timings=(tm,),
            ranks={((1, 0),): (1, 0, 2)},
        ),
        tensor=TensorSol(layouts={0: 0, 1: 0, 2: 0}, edges={}),
        method=MethodSol(methods={0: 0, 1: 0, 2: 0}),
    )
    res = lower_derivation(sched, prog, sol, m, {"Layer": 4})
    assert isinstance(res, Ok)
    steady = next(st for st in res.value.value.body if isinstance(st, Fold))
    order = [st.id for st in steady.body if isinstance(st, Op)]
    assert order.index(OpId(0)) < order.index(OpId(2))
