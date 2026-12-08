"""Oracle soundness tests for Fold, Branch, Window, duplicate names (10/1), and domain_bounded."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.ir.program import (
    Branch,
    BranchArm,
    Engine,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
    TensorSpec,
    Window,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.cert import ProofCertificate, VerdictStatus
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.bnb import solve_flat_exact
from furiosa_opt_scheduler.search.solver.hier import solve_hierarchical_exact
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def _t(space: Space, nbytes: int = 32_768 * 512) -> ShapeTemplate:
    return ShapeTemplate(
        space, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=nbytes
    )


def test_10_vs_2_915_one_trip_fold_has_no_back_edge() -> None:
    """1-trip Fold (count=1) executes once and allows DM carry_out with max_back_edge_pages=0."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 65536)
        for i in range(4)
    }
    body_op = Op("b0", "ve", OpRole.VE, (1,), (2,))
    fold = Fold("f1", "L", 1, (0,), (1,), (2,), (3,), (body_op,), max_back_edge_pages=0)
    prog = Program("fold1", (0,), (3,), (fold,), FrozenMapping(ts))
    c_dm = CutCandidate(
        "b0_dm",
        "b0",
        (_t(Space.DM, 65536),),
        (_t(Space.DM, 65536),),
        (Step("m", Engine.MAIN, 2.915, (), (0,)),),
        (0,),
        2,
        0.0,
        1.0,
    )
    doms = {"b0": (c_dm,)}
    cert = solve_hierarchical_exact(prog, doms, m)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified and abs(cert.upper_bound_us - 2.915) < 1e-4


def test_16_vs_11_fold_exact_original_ir_primal_replay() -> None:
    """2-trip Fold exact original-IR replay computes exact unrolled makespan."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 65536)
        for i in range(4)
    }
    body_op = Op("b0", "ve", OpRole.VE, (1,), (2,))
    fold = Fold("f2", "L", 2, (0,), (1,), (2,), (3,), (body_op,), max_back_edge_pages=0)
    prog = Program("fold2", (0,), (3,), (fold,), FrozenMapping(ts))
    c = CutCandidate(
        "b0_hbm",
        "b0",
        (_t(Space.HBM, 65536),),
        (_t(Space.HBM, 65536),),
        (Step("d", Engine.DMA, 5.0, (), (0,)), Step("m", Engine.MAIN, 6.0, (0,), ())),
        (1,),
        2,
        0.0,
        1.0,
    )
    doms = {"b0": (c,)}
    cert = solve_hierarchical_exact(prog, doms, m)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified
    # Exact replay of 2 sequential iterations: 11.0 + 11.0 = 22.0.
    assert abs(cert.upper_bound_us - 22.0) < 1e-4


def test_nested_fold_branch_carry_disagreement_rejected() -> None:
    """Nested Fold(count=2) -> Branch rejects active arms disagreeing on carry cut."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 65536)
        for i in range(6)
    }
    op_a = Op("arm_a_op", "ve", OpRole.VE, (1,), (2,))
    op_b = Op("arm_b_op", "ve", OpRole.VE, (1,), (3,))
    br = Branch(
        "br",
        (BranchArm("a", (op_a,), (2,), True), BranchArm("b", (op_b,), (3,), True)),
        (4,),
        active_arm=0,
    )
    fold = Fold("f2", "L", 2, (0,), (1,), (4,), (5,), (br,), max_back_edge_pages=0)
    prog = Program("nested", (0,), (5,), (fold,), FrozenMapping(ts))
    # Arm A outputs HBM (0 DM pages), Arm B outputs DM (1 DM page > 0) -> MUST be rejected!
    ca = CutCandidate(
        "ca",
        "arm_a_op",
        (_t(Space.HBM, 65536),),
        (_t(Space.HBM, 65536),),
        (Step("m", Engine.MAIN, 2.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    cb = CutCandidate(
        "cb",
        "arm_b_op",
        (_t(Space.HBM, 65536),),
        (_t(Space.DM, 65536),),
        (Step("m", Engine.MAIN, 2.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    _, _, errs = replay_program_primal(
        prog, {"arm_a_op": "ca", "arm_b_op": "cb"}, {"arm_a_op": (ca,), "arm_b_op": (cb,)}, m
    )
    assert errs and any("Fold->Branch" in e for e in errs)


def test_10_vs_1_duplicate_candidate_names_rejected_flat_and_fold() -> None:
    """Duplicate candidate names are rejected before flat or hierarchical dispatch."""
    m = Machine()
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    op = Op("op0", "ve", OpRole.VE, (0,), (1,))
    prog_flat = Program("dup_flat", (0,), (1,), (op,), FrozenMapping(ts))
    c_fast = CutCandidate(
        "dup",
        "op0",
        (_t(Space.DM, 8192),),
        (_t(Space.DM, 8192),),
        (Step("m", Engine.MAIN, 1.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    c_slow = CutCandidate(
        "dup",
        "op0",
        (_t(Space.DM, 8192),),
        (_t(Space.DM, 8192),),
        (Step("m", Engine.MAIN, 10.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    with pytest.raises(SsaError, match="duplicate candidate name"):
        solve_flat_exact(prog_flat, {"op0": (c_fast, c_slow)}, m)

    fold = Fold("f2", "L", 2, (0,), (0,), (1,), (1,), (op,), max_back_edge_pages=16)
    prog_fold = Program("dup_fold", (0,), (1,), (fold,), FrozenMapping(ts))
    with pytest.raises(SsaError, match="duplicate candidate name"):
        solve_hierarchical_exact(prog_fold, {"op0": (c_fast, c_slow)}, m)


def test_window_l2_pro_body_cross_stage_sram_liveness_rejected() -> None:
    """Window L=2 overlaps prologue & body: 10 + 10 = 20 pages > 16 must fail SRAM liveness."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(4)
    }
    op_p = Op("pro", "ve", OpRole.VE, (0,), (1,))
    op_b = Op("body", "ve", OpRole.VE, (1,), (2,))
    op_e = Op("epi", "ve", OpRole.VE, (2,), (3,))
    win = Window("w2", depth=2, prologue=(op_p,), body=(op_b,), epilogue=(op_e,), outputs=(3,))
    prog = Program("win_l2", (0,), (3,), (win,), FrozenMapping(ts))
    cp = CutCandidate(
        "cp",
        "pro",
        (_t(Space.DM, 8192),),
        (_t(Space.DM, 8192),),
        (Step("m", Engine.MAIN, 2.0, (), (0,)),),
        (0,),
        10,
        0.0,
        1.0,
    )
    cb = CutCandidate(
        "cb",
        "body",
        (_t(Space.DM, 8192),),
        (_t(Space.DM, 8192),),
        (Step("m", Engine.MAIN, 2.0, (), (0,)),),
        (0,),
        10,
        0.0,
        1.0,
    )
    ce = CutCandidate(
        "ce",
        "epi",
        (_t(Space.DM, 8192),),
        (_t(Space.DM, 8192),),
        (Step("m", Engine.MAIN, 2.0, (), (0,)),),
        (0,),
        2,
        0.0,
        1.0,
    )
    _, peak, errs = replay_program_primal(
        prog,
        {"pro": "cp", "body": "cb", "epi": "ce"},
        {"pro": (cp,), "body": (cb,), "epi": (ce,)},
        m,
    )
    assert peak > m.sram_pages
    assert any("peak SRAM" in e for e in errs)


def test_76_96_vs_5_1573_domain_bounded_certificate_rejected() -> None:
    m = Machine()
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    op = Op("op0", "ve", OpRole.VE, (0,), (1,))
    prog = Program("dom_b", (0,), (1,), (op,), FrozenMapping(ts))
    c = CutCandidate(
        "c0",
        "op0",
        (_t(Space.DM, 8192),),
        (_t(Space.DM, 8192),),
        (Step("m", Engine.MAIN, 5.1573, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    cert = ProofCertificate(
        "dom_b",
        FrozenMapping({"op0": "c0"}),
        5.1573,
        5.1573,
        FrozenMapping({"Main": 5.1573}),
        (),
        (),
        (),
        domain_bounded=True,
    )
    v = verify_certificate(prog, cert, {"op0": (c,)}, m)
    assert not v.verified and v.status == VerdictStatus.INVALID
    assert any("domain_bounded" in r for r in v.reasons)
