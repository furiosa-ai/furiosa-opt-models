"""Counterexample regression tests for Fold carry, proof, branch, bound, and verifier soundness."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

from furiosa_opt_scheduler.cost.timeline import peak_sram_liveness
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
    TensorSpec,
)
from furiosa_opt_scheduler.ir.unroll import unroll_program
from furiosa_opt_scheduler.ir.visa import load_visa_json
from furiosa_opt_scheduler.ir.visa_scalar import compute_fold_span, is_dynamic_fold
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BeginStmt,
    BranchStmt,
    ConvertStmt,
    ForStmt,
    ScheduleIr,
    ScheduleMapping,
    ScheduleParam,
    build_schedule_ir,
)
from furiosa_opt_scheduler.search.codegen.schedule_verify import verify_schedule_ir
from furiosa_opt_scheduler.search.proof.bound import compute_timeline_lb
from furiosa_opt_scheduler.search.proof.cert import (
    HierarchicalCertificate,
    LeafRecord,
    ProofCertificate,
    RegionCertificate,
    VerdictStatus,
)
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.solve import solve_flat_exact, solve_hierarchical_exact
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def dm_tpl(nbytes: int) -> ShapeTemplate:
    return ShapeTemplate(
        Space.DM, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=nbytes
    )


def dm_cand(name: str, op: str, us: float, nbytes: int = 8192, sram: int = 1) -> CutCandidate:
    tpl = dm_tpl(nbytes)
    return CutCandidate(
        name, op, (tpl,), (tpl,), (Step("m", Engine.MAIN, us, (), (0,)),), (0,), sram, 0.0, 1.0
    )


def test_fold_carry_fanout_does_not_double_book_dm_slot() -> None:
    """Branched Fold carry fan-out (0->1000, 0->1001) cannot merge two live outputs into 1 slot."""
    m = Machine()
    page_b = m.slices_per_chip * m.sram_page_bytes
    nb = 12 * page_b
    tensors = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"R": 384, "H": 4096}), nb)
        for i in range(7)
    }
    body_op = Op("split", "ve", OpRole.VE, (1, 2), (3, 4))
    fld = Fold("f_fan", "k", 1, (0, 0), (1, 2), (3, 4), (5, 6), (body_op,), max_back_edge_pages=16)
    prog = Program("fold_fanout", (0,), (5, 6), (fld,), FrozenMapping(tensors))
    tr = unroll_program(prog)
    aliases = {e.next_vid: e.prev_vid for e in tr.carry_edges}
    assert len(tr.carry_edges) == 2 and all(e.prev_vid == 0 for e in tr.carry_edges)

    t_pg = {v: 12 for uo in tr.ops for v in (*uo.op.inputs, *uo.op.outputs)}
    peak = peak_sram_liveness(
        [0] * len(tr.ops),
        [u.op.inputs for u in tr.ops],
        [u.op.outputs for u in tr.ops],
        t_pg,
        external_outputs=tr.ext_outputs,
        external_inputs=prog.inputs,
        carry_aliases=aliases,
    )
    assert peak == 24

    tpl = dm_tpl(nb)
    cand = CutCandidate(
        "c_split",
        "split",
        (tpl, tpl),
        (tpl, tpl),
        (Step("m", Engine.MAIN, 2.0, (), (0,)),),
        (0, 0),
        1,
        0.0,
        1.0,
    )
    out = replay_program_primal(prog, {"split": "c_split"}, {"split": (cand,)}, m)
    assert out.peak_sram >= 24
    assert any("peak SRAM liveness" in e for e in out.errors)


def test_verifier_rejects_forged_leaf_and_hierarchical_region_bounds() -> None:
    """TCB verifier rejects fabricated leaf.lb, false infeasibility, and forged region sums."""
    m = Machine()
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    op = Op("op0", "ve", OpRole.VE, (0,), (1,))
    prog = Program("p", (0,), (1,), (op,), FrozenMapping(ts))
    doms = {"op0": (dm_cand("fast", "op0", 2.0), dm_cand("slow", "op0", 5.0))}

    real_cert = solve_flat_exact(prog, doms, m)
    assert verify_certificate(prog, real_cert, doms, m).status == VerdictStatus.PROVEN_OPTIMAL

    # 1. Forged root leaf claiming LB=5.0 on suboptimal UB=5.0 with empty dual_proofs.
    forged_root = ProofCertificate(
        "p",
        FrozenMapping({"op0": "slow"}),
        5.0,
        5.0,
        FrozenMapping({"Main": 5.0}),
        dual_proofs=(),
        leaves=(LeafRecord((), 5.0, "pruned"),),
    )
    assert not verify_certificate(prog, forged_root, doms, m).verified

    # 2. Forged full leaf cover with inflated leaf.lb=5.0 on fast candidate.
    forged_cover = replace(
        forged_root,
        leaves=(
            LeafRecord((("op0", "fast"),), 5.0, "evaluated"),
            LeafRecord((("op0", "slow"),), 5.0, "evaluated"),
        ),
    )
    assert not verify_certificate(prog, forged_cover, doms, m).verified

    # 3. Forged infeasible leaf marking the feasible fast candidate as infeasible.
    forged_inf = replace(
        forged_root,
        leaves=(
            LeafRecord((("op0", "fast"),), 0.0, "infeasible"),
            LeafRecord((("op0", "slow"),), 5.0, "evaluated"),
        ),
    )
    assert not verify_certificate(prog, forged_inf, doms, m).verified

    # 4. Forged hierarchical certificate using fabricated region engine_lbs and count.
    fake_reg = RegionCertificate("ghost", "fold", 10, None, forged_root)
    forged_hier = HierarchicalCertificate(
        "p",
        FrozenMapping({"op0": "slow"}),
        5.0,
        5.0,
        FrozenMapping({"Main": 50.0}),
        regions=(fake_reg,),
    )
    assert not verify_certificate(prog, forged_hier, doms, m).verified

    # 5. Real 1-trip Fold still passes, while forged region count/engine_lbs is rejected.
    fts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(4)
    }
    f_op = Op("b0", "ve", OpRole.VE, (1,), (2,))
    f_prog = Program(
        "f1",
        (0,),
        (3,),
        (Fold("f", "k", 1, (0,), (1,), (2,), (3,), (f_op,), max_back_edge_pages=8),),
        FrozenMapping(fts),
    )
    f_doms = {"b0": (dm_cand("fast", "b0", 2.0), dm_cand("slow", "b0", 5.0))}
    real_h = solve_hierarchical_exact(f_prog, f_doms, m)
    assert verify_certificate(f_prog, real_h, f_doms, m).status == VerdictStatus.PROVEN_OPTIMAL

    bad_reg = replace(
        real_h.regions[0],
        count=4,
        cert=replace(real_h.regions[0].cert, engine_lbs=FrozenMapping({"Main": 5.0})),
    )
    bad_h = replace(
        real_h,
        chosen=FrozenMapping({"b0": "slow"}),
        lower_bound_us=5.0,
        upper_bound_us=5.0,
        regions=(bad_reg,),
    )
    assert not verify_certificate(f_prog, bad_h, f_doms, m).verified


def test_dynamic_branch_lowers_distinct_arm_results_and_verifier_checks_both_arms() -> None:
    """Dynamic Branch without ops still assigns both distinct arm results; missing arm fails."""
    ts = {
        0: TensorSpec(0, "x0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "x1", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        2: TensorSpec(2, "out", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    br = Branch(
        "pick",
        (BranchArm("then", (), (0,), True), BranchArm("else", (), (1,), True)),
        (2,),
        active_arm=None,
    )
    prog = Program("dyn_select", (0, 1), (2,), (br,), FrozenMapping(ts))
    spec = build_schedule_ir(prog, {}, {})
    assert verify_schedule_ir(spec) == ()
    branches = [s for s in spec.stmts if isinstance(s, BranchStmt)]
    assert len(branches) == 1
    join_var = spec.result
    assert join_var not in ("x0", "x1", "()")
    t_assigns = [
        s
        for s in branches[0].then_body
        if isinstance(s, ConvertStmt) and s.assign and s.bind == join_var
    ]
    e_assigns = [
        s
        for s in branches[0].else_body
        if isinstance(s, ConvertStmt) and s.assign and s.bind == join_var
    ]
    assert len(t_assigns) == 1 and t_assigns[0].arg == "x0"
    assert len(e_assigns) == 1 and e_assigns[0].arg == "x1"

    # Verifier must reject a BranchStmt whose join variable is only written in one arm.
    m0 = ScheduleMapping(name="M0", sequence="1", chip="1", cluster="1", slice="1", in_slice="1")
    broken_br = ScheduleIr(
        fn_name="bad_br",
        model_type="M",
        state_type="()",
        params=[
            ScheduleParam(name="x0", ty="usize"),
            ScheduleParam(name="x1", ty="usize"),
            ScheduleParam(name="cond", ty="bool"),
        ],
        mappings=[m0],
        stmts=[
            ConvertStmt(bind="mut j", from_map="M0", to_map="M0", transfer="Noop", arg="x0"),
            BranchStmt(
                cond="cond",
                then_body=[
                    ConvertStmt(
                        bind="j", assign=True, from_map="M0", to_map="M0", transfer="Noop", arg="x1"
                    )
                ],
                else_body=[],
            ),
        ],
        result="j",
    )
    assert verify_schedule_ir(broken_br)


def test_unknown_branch_and_zero_trip_static_fold_bounds_are_sound() -> None:
    """Unknown Branch LB takes min over feasible arms; static lo==hi Fold has 0 trips and 0 LB."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(5)
    }
    heavy = Op("heavy", "ve", OpRole.VE, (0,), (1,))
    lit_a = Op("lit_a", "ve", OpRole.VE, (0,), (2,))
    lit_b = Op("lit_b", "ve", OpRole.VE, (2,), (3,))
    arms = (BranchArm("then", (heavy,), (1,), True), BranchArm("else", (lit_a, lit_b), (3,), True))
    doms = {
        "heavy": (dm_cand("h100", "heavy", 100.0),),
        "lit_a": (dm_cand("l1", "lit_a", 1.0),),
        "lit_b": (dm_cand("l2", "lit_b", 1.0),),
    }
    p_unk = Program("unk", (0,), (4,), (Branch("br", arms, (4,), None),), FrozenMapping(ts))
    p_then = Program("thn", (0,), (4,), (Branch("br", arms, (4,), 0),), FrozenMapping(ts))
    p_else = Program("els", (0,), (4,), (Branch("br", arms, (4,), 1),), FrozenMapping(ts))
    lb_unk = compute_timeline_lb(p_unk, doms, m)
    lb_then = compute_timeline_lb(p_then, doms, m)
    lb_else = compute_timeline_lb(p_else, doms, m)
    assert lb_then == pytest.approx(100.0, abs=1e-4)
    assert lb_else == pytest.approx(2.0, abs=1e-4)
    assert lb_unk <= lb_else + 1e-4
    assert lb_unk == pytest.approx(2.0, abs=1e-4)

    # Zero-trip static Fold (begin == end == 4) via vISA parser and direct AST.
    pay = {"begin": {"Var": 0}, "end": {"Var": 1}}
    consts = {0: 4, 1: 4}
    assert compute_fold_span(pay, consts) == 0
    assert is_dynamic_fold(pay, consts) is False

    s_dm: dict[str, Any] = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 16}},
            "InSlice": {
                "Pair": {
                    "left": {"Symbol": {"symbol": "Rows", "size": 64}},
                    "right": {"Symbol": {"symbol": "N", "size": 64}},
                }
            },
        },
    }
    raw_zero = {
        "functions": {
            "zero_loop": {
                "params": [
                    {"Tensor": {"decl": {"var": 0, "shape": s_dm, "element_type": "Bfloat16"}}}
                ],
                "constants": {"0": {"Int": {"I64": 4}}, "1": {"Int": {"I64": 4}}},
                "body": [
                    {
                        "kind": {
                            "For": {
                                "variable": 2,
                                "variable_type": "I64",
                                "begin": {"Var": 0},
                                "end": {"Var": 1},
                                "phi_functions": [{"lhs": 10, "rhs1": 0, "rhs2": 11}],
                                "inner": [
                                    {
                                        "kind": {
                                            "TensorOp": {
                                                "Tu": {
                                                    "args": {
                                                        "sram_input_shape": s_dm,
                                                        "sram_input_element_type": "Bfloat16",
                                                        "output_shape": s_dm,
                                                        "output_element_type": "Bfloat16",
                                                        "ve_args": {},
                                                    },
                                                    "inputs": {"sram_input": 10, "vrf_inputs": []},
                                                    "output": {"Fresh": {"result": 11}},
                                                }
                                            }
                                        },
                                        "metadata": None,
                                    }
                                ],
                            }
                        },
                        "metadata": None,
                    },
                    {"kind": {"Return": {"values": [10]}}, "metadata": None},
                ],
            }
        },
        "launches": [["zero_loop", {"chip": 1}]],
    }
    z_prog = load_visa_json(raw_zero)
    z_fold = z_prog.nodes[0]
    assert isinstance(z_fold, Fold) and z_fold.count == 0 and z_fold.dynamic_bound is False
    z_tr = unroll_program(z_prog, for_lb=True)
    assert len(z_tr.ops) == 0 and z_tr.ext_outputs == (0,)
    z_op = z_prog.all_ops()[0]
    z_doms = {z_op.name: (dm_cand("h100", z_op.name, 100.0),)}
    assert compute_timeline_lb(z_prog, z_doms, m) == 0.0
    z_rep = replay_program_primal(z_prog, {z_op.name: "h100"}, z_doms, m)
    assert z_rep.timeline is not None and z_rep.timeline.makespan_us == 0.0


def test_timeline_lb_ignores_in_place_domain_mutation() -> None:
    """Mutating a domain mapping in-place must never return a stale id()-cached bound."""
    m = Machine()
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    prog = Program(
        "mut_dom", (0,), (1,), (Op("op0", "ve", OpRole.VE, (0,), (1,)),), FrozenMapping(ts)
    )
    doms: dict[str, list[CutCandidate]] = {"op0": [dm_cand("slow", "op0", 5.0)]}
    assert compute_timeline_lb(prog, doms, m) == pytest.approx(5.0, abs=1e-4)
    doms["op0"] = [dm_cand("fast", "op0", 2.0)]
    assert compute_timeline_lb(prog, doms, m) == pytest.approx(2.0, abs=1e-4)


def test_schedule_verifier_drops_mutability_when_shadowed_by_immutable_binding() -> None:
    """Shadowing a mutable binding with an immutable one forbids subsequent assignment."""
    m0 = ScheduleMapping(name="M0", sequence="1", chip="1", cluster="1", slice="1", in_slice="1")
    spec = ScheduleIr(
        fn_name="shadow_mut",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="usize")],
        mappings=[m0],
        stmts=[
            ConvertStmt(bind="mut v", from_map="M0", to_map="M0", transfer="Noop", arg="x"),
            ConvertStmt(bind="v", from_map="M0", to_map="M0", transfer="Noop", arg="x"),
            ConvertStmt(
                bind="v", assign=True, from_map="M0", to_map="M0", transfer="Noop", arg="x"
            ),
        ],
        result="v",
    )
    errs = verify_schedule_ir(spec)
    assert any("immutable" in e for e in errs)


def test_dynamic_branch_with_ops_and_alternating_fold_branch_lb() -> None:
    """Op-bearing dynamic Branch writes both arms; Fold-nested unknown Branch stays sound."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(6)
    }
    op_a = Op("arm_a", "ve", OpRole.VE, (0,), (1,))
    op_b = Op("arm_b", "ve", OpRole.VE, (0,), (2,))
    br = Branch(
        "dyn_ops",
        (BranchArm("then", (op_a,), (1,), True), BranchArm("else", (op_b,), (2,), True)),
        (3,),
        active_arm=None,
    )
    prog = Program("br_ops", (0,), (3,), (br,), FrozenMapping(ts))
    doms = {"arm_a": (dm_cand("ca", "arm_a", 4.0),), "arm_b": (dm_cand("cb", "arm_b", 2.0),)}
    spec = build_schedule_ir(prog, {"arm_a": "ca", "arm_b": "cb"}, doms)
    assert verify_schedule_ir(spec) == ()
    jvar = spec.result
    branches = [s for s in spec.stmts if isinstance(s, BranchStmt)]
    assert len(branches) == 1
    assert any(
        isinstance(s, ConvertStmt) and s.assign and s.bind == jvar for s in branches[0].then_body
    )
    assert any(
        isinstance(s, ConvertStmt) and s.assign and s.bind == jvar for s in branches[0].else_body
    )

    # Unknown Branch inside a multi-trip Fold must never over-claim an alternating-arm LB.
    fld_br = Branch(
        "inner_br",
        (
            BranchArm("then", (Op("fa", "ve", OpRole.VE, (1,), (2,)),), (2,), True),
            BranchArm("else", (Op("fb", "ve", OpRole.VE, (1,), (3,)),), (3,), True),
        ),
        (4,),
        active_arm=None,
    )
    fld = Fold("f_alt", "k", 4, (0,), (1,), (4,), (5,), (fld_br,), max_back_edge_pages=8)
    p_alt = Program("fold_alt_br", (0,), (5,), (fld,), FrozenMapping(ts))
    d_alt = {"fa": (dm_cand("ca", "fa", 5.0),), "fb": (dm_cand("cb", "fb", 5.0),)}
    assert compute_timeline_lb(p_alt, d_alt, m) == 0.0


def test_pcie_slice_burst_floor_and_zero_trip_loop_barrier_defect() -> None:
    """80B/slice PCIe Broadcast<2> drops to ~10 GB/s vs >=320B; zero-trip loop flags 0.95 us."""
    from furiosa_opt_scheduler.cost.timeline import BurstFloor, TimelineStep, simulate_timeline
    from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
    from furiosa_opt_scheduler.search.proof.rlir_defects import DefectKind
    from furiosa_opt_scheduler.search.proof.rlir_verify import detect_defects

    m2 = Machine(chips=2)
    tl_80 = simulate_timeline(
        (
            TimelineStep(
                "bcast_80b",
                Engine.COLLECTIVE,
                0.5,
                pcie_bytes=40_960,
                burst=BurstFloor(pcie_slice_bytes=80),
            ),
        ),
        m2,
    )
    tl_320 = simulate_timeline(
        (
            TimelineStep(
                "bcast_320b",
                Engine.COLLECTIVE,
                0.5,
                pcie_bytes=40_960,
                burst=BurstFloor(pcie_slice_bytes=320),
            ),
        ),
        m2,
    )
    assert tl_80.makespan_us == pytest.approx(6.496, abs=0.2)
    assert tl_320.makespan_us == pytest.approx(2.128, abs=0.2)
    assert tl_80.makespan_us > tl_320.makespan_us * 2.5

    graph = RlirGraph(
        "rlir/1",
        (
            RlirCommand(
                0,
                "root/loop0",
                "CoreImpCmd",
                "Sync",
                "for_flag",
                0,
                950,
                (),
                (),
                (),
                (),
                (),
                (),
                "loop_trips=0 ClusterSync",
            ),
        ),
    )
    defects = detect_defects(graph, m2)
    assert any(d.kind == DefectKind.BRANCH_DEAD_SYNC and d.us >= 0.95 for d in defects)


def test_counterexample_a_dag_leaf_optimality_and_nested_region_checks() -> None:
    """Flat DAG leaf cannot claim single-order replay as LB; region names/nested LBs are checked."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(4)
    }
    tpl = dm_tpl(8192)
    long_op = Op("long", "ve", OpRole.VE, (0,), (1,))
    launch_op = Op("launch", "ve", OpRole.VE, (0,), (2,))
    drain_op = Op("drain", "ve", OpRole.VE, (2,), (3,))
    prog = Program("dag_ce", (0,), (1, 3), (long_op, launch_op, drain_op), FrozenMapping(ts))
    c_long = dm_cand("c_long", "long", 100.0)
    c_launch = dm_cand("c_launch", "launch", 1.0)
    c_drain = CutCandidate(
        "c_drain",
        "drain",
        (tpl,),
        (tpl,),
        (Step("d", Engine.DMA, 100.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    doms = {"long": (c_long,), "launch": (c_launch,), "drain": (c_drain,)}
    chosen = FrozenMapping({"long": "c_long", "launch": "c_launch", "drain": "c_drain"})

    rep_src = replay_program_primal(prog, chosen, doms, m)
    assert rep_src.timeline is not None and not rep_src.errors
    assert rep_src.timeline.makespan_us == pytest.approx(201.0, abs=1e-4)

    rep_dag = replay_program_primal(prog, chosen, doms, m, op_order=("launch", "drain", "long"))
    assert rep_dag.timeline is not None and not rep_dag.errors
    assert rep_dag.timeline.makespan_us == pytest.approx(101.0, abs=1e-4)

    leaf = LeafRecord(
        (("long", "c_long"), ("launch", "c_launch"), ("drain", "c_drain")), 201.0, "evaluated"
    )
    forged_dag = ProofCertificate(
        "dag_ce",
        chosen,
        201.0,
        201.0,
        FrozenMapping(),
        dual_proofs=(),
        leaves=(leaf,),
        order_mode="dag",
    )
    assert not verify_certificate(prog, forged_dag, doms, m).verified

    honest_fixed = replace(forged_dag, order_mode="fixed")
    assert verify_certificate(prog, honest_fixed, doms, m).status == VerdictStatus.PROVEN_OPTIMAL

    fts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(6)
    }
    f_op = Op("b0", "ve", OpRole.VE, (2,), (3,))
    inner_f = Fold("inner", "j", 2, (1,), (2,), (3,), (4,), (f_op,), max_back_edge_pages=8)
    outer_f = Fold("outer", "k", 2, (0,), (1,), (4,), (5,), (inner_f,), max_back_edge_pages=8)
    n_prog = Program("nested", (0,), (5,), (outer_f,), FrozenMapping(fts))
    n_doms = {"b0": (dm_cand("fast", "b0", 2.0), dm_cand("slow", "b0", 5.0))}
    real_n = solve_hierarchical_exact(n_prog, n_doms, m)
    assert verify_certificate(n_prog, real_n, n_doms, m).verified

    renamed = replace(real_n, regions=(replace(real_n.regions[0], region_name="ghost"),))
    assert not verify_certificate(n_prog, renamed, n_doms, m).verified

    inflated_nested = replace(
        real_n,
        regions=(
            replace(
                real_n.regions[0],
                cert=replace(real_n.regions[0].cert, engine_lbs=FrozenMapping({"Main": 999.0})),
            ),
        ),
    )
    assert not verify_certificate(n_prog, inflated_nested, n_doms, m).verified


def test_counterexample_b_lifted_empty_branch_join_and_zero_trip_for_write() -> None:
    """Lifted empty-body unknown Branch keeps live join; zero-trip For is not a definite write."""
    ts = {
        0: TensorSpec(0, "x0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "x1", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        2: TensorSpec(
            2, "model.proj.weight", Space.HBM, "bf16", FrozenMapping({"K": 64, "N": 64}), 8192
        ),
        3: TensorSpec(3, "p_out", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        4: TensorSpec(4, "out", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    proj = Op("proj", "linear", OpRole.PROJ, (0, 2), (3,))
    br = Branch(
        "pick",
        (BranchArm("then", (), (3,), True), BranchArm("else", (), (1,), True)),
        (4,),
        active_arm=None,
    )
    prog = Program("lifted_join", (0, 1, 2), (4,), (proj, br), FrozenMapping(ts))
    tpl = dm_tpl(8192)
    c_proj = CutCandidate(
        "c_proj",
        "proj",
        (tpl, tpl),
        (tpl,),
        (Step("m", Engine.MAIN, 2.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    spec = build_schedule_ir(prog, {"proj": "c_proj"}, {"proj": (c_proj,)})
    assert verify_schedule_ir(spec, forbid_raw_visa_paths=True) == ()
    assert spec.result not in ("", "()")
    pnames = {p.name for p in spec.params}
    assert "x0" in pnames and "x1" in pnames
    assert any(p.ty == "bool" for p in spec.params)
    branches = [s for s in spec.stmts if isinstance(s, BranchStmt)]
    assert len(branches) == 1
    assert any(
        isinstance(s, ConvertStmt) and s.assign and s.bind == spec.result
        for s in branches[0].then_body
    )
    assert any(
        isinstance(s, ConvertStmt) and s.assign and s.bind == spec.result
        for s in branches[0].else_body
    )

    m0 = ScheduleMapping(name="M0", sequence="1", chip="1", cluster="1", slice="1", in_slice="1")
    zero_for_br = ScheduleIr(
        fn_name="zero_for_br",
        model_type="M",
        state_type="()",
        params=[
            ScheduleParam(name="x0", ty="usize"),
            ScheduleParam(name="x1", ty="usize"),
            ScheduleParam(name="cond", ty="bool"),
        ],
        mappings=[m0],
        stmts=[
            ConvertStmt(bind="mut j", from_map="M0", to_map="M0", transfer="Noop", arg="x0"),
            BranchStmt(
                cond="cond",
                then_body=[
                    ConvertStmt(
                        bind="j", assign=True, from_map="M0", to_map="M0", transfer="Noop", arg="x0"
                    )
                ],
                else_body=[
                    ForStmt(
                        var="_k",
                        bound="0",
                        body=[
                            ConvertStmt(
                                bind="j",
                                assign=True,
                                from_map="M0",
                                to_map="M0",
                                transfer="Noop",
                                arg="x1",
                            )
                        ],
                    )
                ],
            ),
        ],
        result="j",
    )
    errs = verify_schedule_ir(zero_for_br)
    assert any("not written by both arms" in e for e in errs)


def test_counterexample_c_canonical_fold_decompose_remaps_branch_arm_outputs() -> None:
    """Canonical decomposition of empty Fold inside Branch arm must remap arm.outputs."""
    from furiosa_opt_scheduler.search.space.fold_decompose import decompose_canonical_fold

    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(6)
    }
    empty_fold = Fold("f_empty", "k", 2, (0,), (3,), (3,), (4,), (), max_back_edge_pages=8)
    br = Branch(
        "br",
        (BranchArm("then", (empty_fold,), (4,), True), BranchArm("else", (), (1,), True)),
        (5,),
        active_arm=0,
    )
    prog = Program("ce_c", (0, 1), (5,), (br,), FrozenMapping(ts))
    assert unroll_program(prog).ext_outputs == (0,)
    decomp = decompose_canonical_fold(prog)
    assert unroll_program(decomp).ext_outputs == (0,)
    new_br = decomp.nodes[0]
    assert isinstance(new_br, Branch) and new_br.arms[0].outputs == (0,)


def test_counterexample_p0_5_unknown_branch_primal_ub_is_worst_case() -> None:
    """Unknown Branch primal UB takes max over feasible arms; multi-trip alternating declines."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(6)
    }
    heavy = Op("heavy", "ve", OpRole.VE, (0,), (1,))
    lit_a = Op("lit_a", "ve", OpRole.VE, (0,), (2,))
    lit_b = Op("lit_b", "ve", OpRole.VE, (2,), (3,))
    arms = (BranchArm("then", (heavy,), (1,), True), BranchArm("else", (lit_a, lit_b), (3,), True))
    doms = {
        "heavy": (dm_cand("h100", "heavy", 100.0),),
        "lit_a": (dm_cand("l1", "lit_a", 1.0),),
        "lit_b": (dm_cand("l2", "lit_b", 1.0),),
    }
    p_unk = Program("unk", (0,), (4,), (Branch("br", arms, (4,), None),), FrozenMapping(ts))
    chosen = {"heavy": "h100", "lit_a": "l1", "lit_b": "l2"}
    rep = replay_program_primal(p_unk, chosen, doms, m)
    assert rep.timeline is not None and not rep.errors
    assert rep.timeline.makespan_us == pytest.approx(100.0, abs=1e-4)

    hc = solve_hierarchical_exact(p_unk, doms, m)
    vd = verify_certificate(p_unk, hc, doms, m)
    assert vd.verified and vd.status == VerdictStatus.VALID_GAP
    assert vd.lower_bound_us == pytest.approx(2.0, abs=1e-4)
    assert vd.upper_bound_us == pytest.approx(100.0, abs=1e-4)

    forged_opt = replace(hc, lower_bound_us=2.0, upper_bound_us=2.0)
    assert not verify_certificate(p_unk, forged_opt, doms, m).verified

    fld_br = Branch(
        "inner_br",
        (
            BranchArm("then", (Op("fa", "ve", OpRole.VE, (1,), (2,)),), (2,), True),
            BranchArm("else", (Op("fb", "ve", OpRole.VE, (1,), (3,)),), (3,), True),
        ),
        (4,),
        active_arm=None,
    )
    fld = Fold("f_alt", "k", 4, (0,), (1,), (4,), (5,), (fld_br,), max_back_edge_pages=8)
    p_alt = Program("fold_alt_br", (0,), (5,), (fld,), FrozenMapping(ts))
    d_alt = {"fa": (dm_cand("ca", "fa", 5.0),), "fb": (dm_cand("cb", "fb", 5.0),)}
    rep_alt = replay_program_primal(p_alt, {"fa": "ca", "fb": "cb"}, d_alt, m)
    assert rep_alt.timeline is None and bool(rep_alt.errors)


def test_p1_gap_ratio_begin_transfer_and_u1_mismatched_axis() -> None:
    """P1s: L=0/U>0 gap_ratio is inf; Begin preserves explicit transfer; U1 prices axis mismatch."""
    from furiosa_opt_scheduler.ir.program import AxisCut
    from furiosa_opt_scheduler.search.codegen.mapping_expr import format_mapping_fields
    from furiosa_opt_scheduler.search.codegen.method_emit import PhaseTracker
    from furiosa_opt_scheduler.search.space.dm_cuts import dm_physical_copies
    from furiosa_opt_scheduler.search.space.moe_combine import expert_combine_cands

    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(4)
    }
    dyn_f = Fold(
        "f_dyn",
        "k",
        4,
        (0,),
        (1,),
        (2,),
        (3,),
        (Op("b0", "ve", OpRole.VE, (1,), (2,)),),
        max_back_edge_pages=8,
        dynamic_bound=True,
    )
    p_dyn = Program("dyn_fold", (0,), (3,), (dyn_f,), FrozenMapping(ts))
    d_dyn = {"b0": (dm_cand("c5", "b0", 5.0),)}
    hc = solve_hierarchical_exact(p_dyn, d_dyn, m)
    vd = verify_certificate(p_dyn, hc, d_dyn, m)
    assert vd.verified and vd.status == VerdictStatus.VALID_GAP
    assert vd.lower_bound_us == 0.0 and vd.upper_bound_us == pytest.approx(20.0, abs=1e-4)
    assert math.isinf(vd.gap_ratio)

    tr = PhaseTracker()
    op_b = Op(
        "comb_b",
        "expert_combine",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping({"phase": "begin", "pair_with": "combine"}),
    )
    used: set[str] = set()

    def fresh(raw: str, fb: str, *, unused: bool = False) -> str:
        nm = f"_{raw}" if unused else raw
        while nm in used:
            nm = f"{nm}_2"
        used.add(nm)
        return nm

    stmt_tdma, _ = tr.emit_op(
        op_b, "combine", "Main", "Tdma", "Fp8", "&mut ()", ["x"], fresh, unused=False
    )
    assert isinstance(stmt_tdma, BeginStmt)
    assert stmt_tdma.context == "Main" and stmt_tdma.transfer == "Tdma"
    assert '"transfer":"Tdma"' in stmt_tdma.model_dump_json(exclude_none=True)
    stmt_noop, _ = tr.emit_op(
        op_b, "combine2", "Main", "Noop", "Bf16", "&mut ()", ["x"], fresh, unused=False
    )
    assert isinstance(stmt_noop, BeginStmt) and stmt_noop.transfer is None

    bad_base = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 32), ("Hidden", 2048)),
        (
            AxisCut("OtherWidth", 2, "cluster"),
            AxisCut("OtherWidth", 4, "pe"),
            AxisCut("OtherWidth", 16, "slice"),
        ),
        512,
        256,
        False,
        131_072,
    )
    bad_w256 = replace(
        bad_base,
        cuts=(
            AxisCut("OtherWidth", 2, "cluster"),
            AxisCut("OtherWidth", 4, "pe"),
            AxisCut("OtherWidth", 2, "slice"),
        ),
    )
    assert dm_physical_copies(bad_base) == 128
    assert dm_physical_copies(bad_w256) == 16

    nb = 32 * 2048 * 2
    t_in = TensorSpec(0, "x_in", Space.DM, "bf16", FrozenMapping({"Rows": 32, "Hidden": 2048}), nb)
    t_out = TensorSpec(
        1, "y_out", Space.DM, "bf16", FrozenMapping({"Rows": 32, "OtherWidth": 2048}), nb
    )
    c_op = Op(
        "comb",
        "expert_combine",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping({"live_rows": 32, "hidden": 2048, "experts": 128}),
    )
    c_prog = Program(
        "comb_mismatch", (0,), (1,), (c_op,), FrozenMapping({0: t_in, 1: t_out}), chips_hint=2
    )
    cands = [
        c
        for c in expert_combine_cands(c_op, c_prog, Machine(chips=2), 2)
        if "tdma_chip_shuffle" in c.name
    ]
    assert cands
    for c in cands:
        assert dm_physical_copies(c.in_cuts[0]) == 1
        assert dm_physical_copies(c.out_cuts[0]) == 1
        fm_in = format_mapping_fields(c.in_cuts[0], 32, t_in, chips=2)
        assert not fm_in.cluster.isdigit() and not fm_in.slice.isdigit()
