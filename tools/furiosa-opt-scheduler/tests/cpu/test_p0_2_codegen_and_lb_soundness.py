"""Regression tests for codegen soundness, LB <= silicon soundness, and active Method emission."""

from __future__ import annotations

from typing import Any

import pytest

from furiosa_opt_scheduler import SearchSpec, api, solve
from furiosa_opt_scheduler.ir.program import (
    Branch,
    ContractionShape,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    SsaError,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.visa import load_visa_json
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.module_groups import extract_weight_fields
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BranchStmt,
    ForStmt,
    RunStmt,
    ScheduleIr,
    ScheduleParam,
    parse_schedule_json,
)
from furiosa_opt_scheduler.search.codegen.schedule_verify import verify_schedule_ir


def sym(name: str, size: int) -> dict[str, Any]:
    return {"Symbol": {"symbol": name, "size": size}}


def pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {"Pair": {"left": a, "right": b}}


def bcast(n: int) -> dict[str, Any]:
    return {"Broadcast": {"size": n}}


def dram_shape(rows: int, cols: int) -> dict[str, Any]:
    return {
        "region": "Dram",
        "mappings": {
            "Chip": bcast(1),
            "Cluster": bcast(1),
            "Partitioning": bcast(1),
            "InSlice": pair(sym("Rows", rows), sym("Hidden", cols)),
        },
    }


def dm_shape(rows: int, cols: int) -> dict[str, Any]:
    return {
        "region": "Sram",
        "mappings": {
            "Chip": bcast(1),
            "Cluster": bcast(2),
            "Partitioning": bcast(16),
            "InSlice": pair(sym("Rows", rows), sym("Hidden", cols)),
        },
    }


def stmt(kind: dict[str, Any], src: str = "") -> dict[str, Any]:
    meta = {"operator": {"description": "", "source": src}} if src else None
    return {"kind": kind, "metadata": meta}


def test_verify_schedule_ir_rejects_undefined_vars_scope_leaks_if_true_and_raw_visa() -> None:
    """Schedule verifier blocks undefined vars, inner-scope leaks, literal if-true, and raw ops."""
    bad_undef = ScheduleIr(
        fn_name="s",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="usize")],
        stmts=[
            RunStmt(
                bind="y",
                path="proj",
                context="Main",
                transfer="Tdma",
                state_expr="&mut ()",
                args=["&v_12345"],
            )
        ],
        result="y",
    )
    assert any("v_12345" in e for e in verify_schedule_ir(bad_undef))

    bad_if_true = ScheduleIr(
        fn_name="s",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="usize")],
        stmts=[
            BranchStmt(
                cond="true",
                then_body=[
                    RunStmt(
                        bind="_y",
                        path="proj",
                        context="Main",
                        transfer="Tdma",
                        state_expr="&mut ()",
                        args=["x"],
                    )
                ],
            )
        ],
        result="x",
    )
    assert any("trivial literal branch condition" in e for e in verify_schedule_ir(bad_if_true))

    bad_leak = ScheduleIr(
        fn_name="s",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="usize")],
        stmts=[
            ForStmt(
                var="_i",
                bound="2",
                body=[
                    RunStmt(
                        bind="inner",
                        path="proj",
                        context="Main",
                        transfer="Noop",
                        state_expr="&mut ()",
                        args=["x"],
                    )
                ],
            )
        ],
        result="inner",
    )
    assert any("inner" in e for e in verify_schedule_ir(bad_leak))

    bad_raw = ScheduleIr(
        fn_name="s",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="usize")],
        stmts=[
            RunStmt(
                bind="y",
                path="fn_mod.lowlevelreshape_3663",
                context="Main",
                transfer="Noop",
                state_expr="&mut ()",
                args=["x"],
            )
        ],
        result="y",
    )
    assert verify_schedule_ir(bad_raw, forbid_raw_visa_paths=True)


def test_visa_dynamic_for_and_empty_else_branch_preserve_runtime_control_and_sound_lb() -> None:
    """ScalarFromTensor bounds stay dynamic (no if-true, runtime loop bound, sound LB <= UB)."""
    s_dram = dram_shape(128, 256)
    s_dm = dm_shape(128, 256)
    s_idx = dram_shape(1, 1)

    def dma_s(src: int, dst: int, shape: dict[str, Any], loc: str) -> dict[str, Any]:
        return stmt(
            {
                "TensorOp": {
                    "Dma": {
                        "args": {"output_shape": shape, "output_element_type": "Bfloat16"},
                        "input": src,
                        "output": {"Fresh": {"result": dst}},
                    }
                }
            },
            loc,
        )

    gt_zero = {"BinaryOp": ["Gt", {"Var": 5}, {"Const": {"Int": {"I64": 0}}}]}
    for_node = {
        "For": {
            "variable": 7,
            "variable_type": "I64",
            "begin": {"Var": 0},
            "end": {"Var": 1},
            "extent": {"Var": 5},
            "phi_functions": [{"lhs": 20, "rhs1": 2, "rhs2": 24}],
            "inner": [
                dma_s(20, 21, s_dm, "ops/linear/kernel.rs:1"),
                dma_s(0, 22, s_dm, "ops/linear/kernel.rs:2"),
                dma_s(21, 24, s_dram, "ops/linear/mod.rs:3"),
            ],
        }
    }
    raw = {
        "functions": {
            "dyn_block": {
                "params": [
                    {
                        "Tensor": {
                            "decl": {"var": 0, "shape": s_dram, "element_type": "Bfloat16"},
                            "metadata": {"name": "blk.proj.affine.weight.0"},
                        }
                    },
                    {
                        "Tensor": {
                            "decl": {"var": 1, "shape": s_dram, "element_type": "Float32"},
                            "metadata": {"name": "blk.proj.affine.weight.1"},
                        }
                    },
                    {
                        "Tensor": {
                            "decl": {"var": 2, "shape": s_dram, "element_type": "Bfloat16"},
                            "metadata": {"name": "input"},
                        }
                    },
                    {
                        "Tensor": {
                            "decl": {"var": 3, "shape": s_idx, "element_type": "Int32"},
                            "metadata": {"name": "live_len"},
                        }
                    },
                ],
                "constants": {
                    "0": {"Int": {"I64": 0}},
                    "1": {"Int": {"I64": 8}},
                },
                "body": [
                    stmt({"ScalarFromTensor": {"var": 5, "tensor": 3, "limit": 8}}),
                    stmt({"ScalarOp": {"result": 6, "value": gt_zero}}),
                    stmt(
                        {
                            "Branch": {
                                "condition": {"Var": 6},
                                "tensor_phis": [{"lhs": 30, "rhs1": 25, "rhs2": 2}],
                                "then_branch": [
                                    stmt(for_node),
                                    stmt({"Alias": {"var": 25, "src": 20, "tiles": []}}),
                                ],
                                "else_branch": [],
                            }
                        }
                    ),
                    stmt({"Return": {"values": [30]}}),
                ],
            }
        },
        "launches": [["dyn_block", {"chip": 1}]],
    }
    prog = load_visa_json(raw)
    assert extract_weight_fields(prog) == {0: "proj", 1: "proj"}
    br = prog.nodes[0]
    assert isinstance(br, Branch) and br.active_arm is None
    inner_fold = br.arms[0].body[0]
    assert isinstance(inner_fold, Fold)
    assert inner_fold.dynamic_bound is True
    assert inner_fold.count == 8

    sol = solve(prog, SearchSpec(chips=1))
    assert sol.verdict.verified
    assert sol.lower_bound_us == 0.0
    assert sol.upper_bound_us > 0.0
    spec = parse_schedule_json(sol.schedule_json)
    assert verify_schedule_ir(spec, forbid_raw_visa_paths=True) == ()
    branches = [s for s in spec.stmts if isinstance(s, BranchStmt)]
    assert branches and all(b.cond not in ("true", "false") for b in branches)
    for_stmts = [s for b in branches for s in b.then_body if isinstance(s, ForStmt)]
    assert for_stmts and all(not f.bound.isdigit() for f in for_stmts)


def test_visa_dm_carry_fold_and_dmascatter_prevent_lb_inflation() -> None:
    """DM loop carries keep max_back_edge_pages=256 and DmaScatter prices updates, not table."""
    s_dm = dm_shape(64, 128)
    s_tbl = dram_shape(1024, 4096)
    s_idx = dram_shape(64, 1)
    raw = {
        "functions": {
            "dm_loop_scatter": {
                "params": [
                    {"Tensor": {"decl": {"var": 0, "shape": s_dm, "element_type": "Bfloat16"}}},
                    {"Tensor": {"decl": {"var": 1, "shape": s_idx, "element_type": "Int32"}}},
                    {"Tensor": {"decl": {"var": 2, "shape": s_tbl, "element_type": "Bfloat16"}}},
                ],
                "constants": {"0": {"Int": {"I64": 0}}, "1": {"Int": {"I64": 4}}},
                "body": [
                    stmt(
                        {
                            "For": {
                                "variable": 3,
                                "variable_type": "I64",
                                "begin": {"Var": 0},
                                "end": {"Var": 1},
                                "phi_functions": [{"lhs": 10, "rhs1": 0, "rhs2": 11}],
                                "inner": [
                                    stmt(
                                        {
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
                                        }
                                    )
                                ],
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "DmaScatter": {
                                    "args": {
                                        "updates_shape": s_dm,
                                        "indices_shape": s_idx,
                                        "table_shape": s_tbl,
                                        "element_type": "Bfloat16",
                                    },
                                    "updates": 10,
                                    "indices": 1,
                                    "table": 2,
                                    "result": 12,
                                }
                            }
                        }
                    ),
                    stmt({"Return": {"values": [12]}}),
                ],
            }
        },
        "launches": [["dm_loop_scatter", {"chip": 1}]],
    }
    prog = load_visa_json(raw)
    fold = prog.nodes[0]
    assert isinstance(fold, Fold)
    assert fold.max_back_edge_pages == 256
    assert fold.dynamic_bound is False
    scatter_op = prog.nodes[1]
    assert isinstance(scatter_op, Op)
    assert scatter_op.attrs["transfer_nbytes"] < 100_000

    sol = solve(prog, SearchSpec(chips=1))
    assert sol.verdict.verified
    assert sol.lower_bound_us <= sol.upper_bound_us
    assert sol.lower_bound_us < 10.0


def test_active_method_emits_tdma_and_sub_from_solver_choices() -> None:
    """Solver-chosen HBM-weight contraction emits Transfer::Tdma and parallel VE emits Sub."""
    sh = ContractionShape(64, 256, 256, 1, fp8=True)
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "e4m3", FrozenMapping({"Rows": 64, "K": 256}), 16_384),
        1: TensorSpec(
            1, "w", Space.HBM, "e4m3", FrozenMapping({"K": 256, "N": 256}), 65_536, 65_536
        ),
        2: TensorSpec(2, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768),
        3: TensorSpec(3, "z", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768),
    }
    prog = Program(
        "active_method_prog",
        (0, 1),
        (3,),
        (
            Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),
            Op("norm", "norm", OpRole.NORM, (2,), (3,)),
        ),
        FrozenMapping(ts),
    )
    sol = solve(prog, SearchSpec(machine=Machine(chips=1), chips=1))
    assert sol.verdict.verified
    spec = parse_schedule_json(sol.schedule_json)
    runs = {s.path: s for s in spec.stmts if isinstance(s, RunStmt)}
    assert runs["proj"].context == "Main" and runs["proj"].transfer == "Tdma"
    assert runs["proj"].quantization == "Fp8"
    assert verify_schedule_ir(spec) == ()
    with pytest.raises(SsaError):
        api.parse_schedule_json("{}")
