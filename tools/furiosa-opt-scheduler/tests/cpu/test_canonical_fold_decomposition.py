"""RED->GREEN tests for canonical 1+1+1(n)+1+1 rolled-step Fold decomposition."""

from __future__ import annotations

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.unroll import unroll_program
from furiosa_opt_scheduler.search.codegen.schedule_ir import ForStmt, parse_schedule_json
from furiosa_opt_scheduler.search.codegen.schedule_verify import verify_schedule_ir
from furiosa_opt_scheduler.search.proof.cert import HierarchicalCertificate
from furiosa_opt_scheduler.search.space.fold_decompose import (
    FoldMode,
    FoldStage,
    decompose_canonical_fold,
    plan_fold_stages,
)


def build_step_program(layers: int, *, dynamic_bound: bool = False) -> Program:
    rows, hidden = 64, 512
    act_nb = rows * hidden * 2
    w_nb = hidden * hidden
    sh = ContractionShape(rows, hidden, hidden, fp8=True)
    act_ax = FrozenMapping({"Rows": rows, "Hidden": hidden})
    w_ax = FrozenMapping({"K": hidden, "N": hidden})
    ts = {
        0: TensorSpec(0, "x_in", Space.HBM, "bf16", act_ax, act_nb),
        1: TensorSpec(1, "w_layer", Space.HBM, "fp8", w_ax, w_nb, weight_bytes=w_nb, fp8=True),
        2: TensorSpec(2, "entry_h", Space.DM, "bf16", act_ax, act_nb),
        3: TensorSpec(3, "carry_in", Space.DM, "bf16", act_ax, act_nb),
        4: TensorSpec(4, "proj_out", Space.DM, "bf16", act_ax, act_nb, contraction=sh),
        5: TensorSpec(5, "carry_out", Space.DM, "bf16", act_ax, act_nb),
        6: TensorSpec(6, "fold_out", Space.DM, "bf16", act_ax, act_nb),
        7: TensorSpec(7, "y_out", Space.HBM, "bf16", act_ax, act_nb),
    }
    entry = Op("entry_norm", "norm", OpRole.NORM, (0,), (2,))
    body = (
        Op("layer_proj", "mm", OpRole.PROJ, (3, 1), (4,), shape=sh),
        Op("layer_add", "add", OpRole.ADD, (3, 4), (5,)),
    )
    fld = Fold(
        "layers",
        "L",
        layers,
        (2,),
        (3,),
        (5,),
        (6,),
        body,
        max_back_edge_pages=16,
        dynamic_bound=dynamic_bound,
    )
    exit_op = Op("exit_norm", "norm", OpRole.NORM, (6,), (7,))
    return Program(f"step_{layers}l", (0, 1), (7,), (entry, fld, exit_op), FrozenMapping(ts))


def test_plan_fold_stages_conservation_and_edges() -> None:
    """plan_fold_stages preserves exact layer count across N=0, 1..4 full unroll, and N>=5."""
    assert tuple(plan_fold_stages(0)) == ()
    with pytest.raises(ValueError, match="non-negative"):
        plan_fold_stages(-1)

    for n in range(1, 5):
        stages = plan_fold_stages(n)
        assert len(stages) == n
        assert sum(s.trips for s in stages) == n
        assert all(not s.rolled and s.trips == 1 for s in stages)
        assert stages[0].layer_start == 0 and stages[-1].layer_end == n

    for n in (5, 36, 40):
        stages = plan_fold_stages(n)
        assert [s.stage for s in stages] == [
            FoldStage.PROLOGUE_0,
            FoldStage.PROLOGUE_1,
            FoldStage.STEADY,
            FoldStage.EPILOGUE_PRE,
            FoldStage.EPILOGUE_TAIL,
        ]
        assert [s.trips for s in stages] == [1, 1, n - 4, 1, 1]
        assert sum(s.trips for s in stages) == n
        assert [s.rolled for s in stages] == [False, False, True, False, False]
        for prev, nxt in zip(stages, stages[1:], strict=False):
            assert prev.layer_end == nxt.layer_start
        assert stages[0].layer_start == 0 and stages[-1].layer_end == n


def test_canonical_fold_zero_dynamic_and_small_unroll_soundness() -> None:
    """N=0 and dynamic bounds stay intact; N=1 and N=4 fully unroll and verify cleanly."""
    spec = fos.SearchSpec(fold_mode=FoldMode.CANONICAL, time_limit_s=1.0)

    p0 = build_step_program(0)
    d0 = decompose_canonical_fold(p0)
    folds0 = [n for n in d0.nodes if isinstance(n, Fold)]
    assert len(folds0) == 1 and folds0[0].count == 0
    s0 = fos.solve(p0, spec)
    assert s0.verdict.verified and s0.lower_bound_us <= s0.upper_bound_us + 1e-6
    assert not verify_schedule_ir(parse_schedule_json(s0.schedule_json))

    p_dyn = build_step_program(36, dynamic_bound=True)
    d_dyn = decompose_canonical_fold(p_dyn)
    folds_dyn = [n for n in d_dyn.nodes if isinstance(n, Fold)]
    assert len(folds_dyn) == 1 and folds_dyn[0].dynamic_bound and folds_dyn[0].count == 36
    s_dyn = fos.solve(p_dyn, spec)
    assert s_dyn.verdict.verified and s_dyn.lower_bound_us <= s_dyn.upper_bound_us + 1e-6

    for n in (1, 4):
        pn = build_step_program(n)
        dn = decompose_canonical_fold(pn)
        assert not any(isinstance(node, Fold) for node in dn.nodes)
        assert len(unroll_program(dn).ops) == len(unroll_program(pn).ops)
        sn = fos.solve(pn, spec)
        assert sn.verdict.verified and sn.lower_bound_us <= sn.upper_bound_us + 1e-6
        assert not verify_schedule_ir(parse_schedule_json(sn.schedule_json))


def test_canonical_fold_36_and_40_layers_o1_codegen_and_overlap() -> None:
    """N=36 -> 1+1+32+1+1 and N=40 -> 1+1+36+1+1 certify soundly with O(1) ScheduleIr size."""
    spec_can = fos.SearchSpec(fold_mode=FoldMode.CANONICAL, time_limit_s=1.0)
    spec_single = fos.SearchSpec(fold_mode=FoldMode.SINGLE, time_limit_s=1.0)
    stmt_counts: list[int] = []

    for total_layers in (36, 40):
        steady_trips = total_layers - 4
        prog = build_step_program(total_layers)
        dec = decompose_canonical_fold(prog)
        folds = [n for n in dec.nodes if isinstance(n, Fold)]
        assert len(folds) == 1 and folds[0].count == steady_trips
        assert len(unroll_program(dec).ops) == len(unroll_program(prog).ops)

        stages_seen = {o.attrs.get("fold_stage") for o in dec.all_ops() if "fold_stage" in o.attrs}
        assert stages_seen == {s.value for s in FoldStage}

        sol_can = fos.solve(prog, spec_can)
        sol_ref = fos.solve(prog, spec_single)
        assert sol_can.verdict.verified
        assert sol_can.lower_bound_us <= sol_can.upper_bound_us + 1e-6
        assert sol_can.upper_bound_us <= sol_ref.upper_bound_us + 1e-3
        verdict = fos.verify(prog, sol_can.certificate, spec_can)
        assert isinstance(verdict, fos.Verdict) and verdict.verified
        assert fos.prove_interval_bounds(prog, sol_can, spec_can).verified

        assert isinstance(sol_can.certificate, HierarchicalCertificate)
        assert [r.kind for r in sol_can.certificate.regions] == ["seq", "fold", "seq"]
        assert sol_can.certificate.regions[1].count == steady_trips

        sched_ir = parse_schedule_json(sol_can.schedule_json)
        assert not verify_schedule_ir(sched_ir)
        for_stmts = [st for st in sched_ir.stmts if isinstance(st, ForStmt)]
        assert len(for_stmts) == 1 and for_stmts[0].bound == str(steady_trips)
        stmt_counts.append(len(sched_ir.stmts))

    assert stmt_counts[0] == stmt_counts[1]
