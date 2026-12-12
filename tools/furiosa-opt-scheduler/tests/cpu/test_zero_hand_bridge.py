"""Model-agnostic tests for zero-hand-edit vISA-to-Rust schedule bridge closures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from furiosa_opt_scheduler import api
from furiosa_opt_scheduler.cli import main as cli_main
from furiosa_opt_scheduler.ir.program import (
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.visa import load_visa_json
from furiosa_opt_scheduler.ir.visa_mapping import make_tensor_spec, parse_mapping_shape
from furiosa_opt_scheduler.ir.visa_transform import transform_visa_program
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.module_groups import extract_weight_fields
from furiosa_opt_scheduler.search.codegen.module_lift import EmitOptions
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    ConvertStmt,
    ForStmt,
    RunStmt,
    build_schedule_ir,
)
from furiosa_opt_scheduler.search.space.ops import populate_all, populate_raw


def sym(name: str, size: int) -> dict[str, Any]:
    return {"Symbol": {"symbol": name, "size": size}}


def pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"Pair": {"left": left, "right": right}}


def bcast(size: int) -> dict[str, Any]:
    return {"Broadcast": {"size": size}}


def stmt(kind: dict[str, Any], src: str = "", rname: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] | None = None
    if src or rname:
        meta = {
            "operator": {"description": "", "source": src} if src else None,
            "result": {"name": rname} if rname else None,
        }
    return {"kind": kind, "metadata": meta}


def dm_shape(rows: int, hidden: int) -> dict[str, Any]:
    return {
        "region": "Sram",
        "mappings": {
            "Chip": bcast(1),
            "Cluster": bcast(2),
            "Partitioning": {"Stride": {"inner": sym("Hidden", hidden), "stride": 16}},
            "InSlice": pair(
                sym("Rows", rows), {"Modulo": {"inner": sym("Hidden", hidden), "modulo": 16}}
            ),
        },
    }


def dram_shape(rows: int, cols: int) -> dict[str, Any]:
    return {
        "region": "Dram",
        "mappings": {"Chip": bcast(1), "InSlice": pair(sym("Rows", rows), sym("Cols", cols))},
    }


def test_coarse_strided_spatial_axis_does_not_inflate_tensor_nbytes() -> None:
    """Coarse-strided Cluster axis counts its mapped extent, not raw Symbol.size."""
    sh = parse_mapping_shape(
        {
            "region": "Sram",
            "mappings": {
                "Chip": bcast(1),
                "Cluster": {
                    "Stride": {
                        "inner": {"Modulo": {"inner": sym("OutWidth", 28672), "modulo": 14336}},
                        "stride": 7168,
                    }
                },
                "Partitioning": {"Stride": {"inner": sym("Hidden", 4096), "stride": 16}},
                "InSlice": pair(
                    sym("Rows", 64),
                    {"Modulo": {"inner": sym("Hidden", 4096), "modulo": 16}},
                ),
            },
        }
    )
    spec = make_tensor_spec(0, "act_tile", sh, "bf16")
    assert spec.axes.to_dict() == {"OutWidth": 2, "Hidden": 4096, "Rows": 64}
    assert spec.nbytes == 2 * 4096 * 64 * 2


def test_alias_and_alias_mut_resolve_to_true_ssa_producers_and_for_phis() -> None:
    """Alias/AliasMut chains resolve to true producer vids while WriteView keeps its own output."""
    s_dram = dram_shape(64, 256)
    s_dm = dm_shape(64, 256)
    raw = {
        "functions": {
            "alias_flow": {
                "params": [
                    {
                        "Tensor": {
                            "decl": {"var": 0, "shape": s_dram, "element_type": "Bfloat16"},
                            "metadata": {"name": "x"},
                        }
                    },
                ],
                "constants": {
                    "0": {"Int": {"I64": 0}},
                    "1": {"Int": {"I64": 1}},
                },
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": s_dm,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 0,
                                    "output": {"Fresh": {"result": 10}},
                                }
                            }
                        }
                    ),
                    stmt({"Alias": {"var": 11, "src": 10, "tiles": []}}),
                    stmt({"Decl": {"var": 12, "shape": s_dm, "element_type": "Bfloat16"}}),
                    stmt({"AliasMut": {"var": {"TensorViewMutVar": 13}, "src": 12, "tiles": []}}),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": s_dm,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 11,
                                    "output": {
                                        "WriteView": {
                                            "result": 14,
                                            "target": {"TensorViewMutVar": 13},
                                        }
                                    },
                                }
                            }
                        }
                    ),
                    stmt({"Alias": {"var": 15, "src": 14, "tiles": []}}),
                    stmt(
                        {
                            "For": {
                                "variable": 2,
                                "variable_type": "I64",
                                "begin": {"Var": 0},
                                "end": {"Var": 1},
                                "phi_functions": [{"lhs": 20, "rhs1": 15, "rhs2": 22}],
                                "inner": [
                                    stmt({"Alias": {"var": 21, "src": 20, "tiles": []}}),
                                    stmt(
                                        {
                                            "TensorOp": {
                                                "LowLevelReshape": {
                                                    "input": 21,
                                                    "input_shape": s_dm,
                                                    "output_shape": s_dm,
                                                    "element_type": "Bfloat16",
                                                    "result": 22,
                                                }
                                            }
                                        }
                                    ),
                                ],
                            }
                        }
                    ),
                    stmt({"Alias": {"var": 23, "src": 20, "tiles": []}}),
                    stmt({"Return": {"values": [23]}}),
                ],
            }
        },
        "launches": [["alias_flow", {"chip": 1}]],
    }
    prog = load_visa_json(raw)
    ops = prog.all_ops()
    assert ops[0].inputs == (0,) and ops[0].outputs == (10,)
    assert ops[1].inputs == (10,) and ops[1].outputs == (14,)
    fold = prog.nodes[2]
    assert isinstance(fold, Fold)
    assert fold.init == (14,)
    body0 = fold.body[0]
    assert isinstance(body0, Op) and body0.inputs == (20,)
    assert prog.outputs == (20,)

    sol = api.solve(prog, api.SearchSpec(chips=1))
    assert sol.verdict.verified is True
    assert "v_11" not in sol.schedule_json and "v_15" not in sol.schedule_json


def test_module_lift_recovers_field_paths_and_cli_overrides(tmp_path: Path) -> None:
    """Post-inlining vISA ops with weight prefixes lift to Module calls and honor CLI flags."""
    s_dram = dram_shape(64, 256)
    s_w = dram_shape(256, 256)
    s_dm = dm_shape(64, 256)
    s_trf = {
        "region": "Trf",
        "mappings": {
            "Chip": bcast(1),
            "Cluster": bcast(2),
            "Partitioning": bcast(16),
            "InSlice": pair(sym("Rows", 64), sym("Hidden", 16)),
        },
    }
    raw = {
        "functions": {
            "run_block": {
                "params": [
                    {
                        "Tensor": {
                            "decl": {"var": 0, "shape": s_dram, "element_type": "Bfloat16"},
                            "metadata": {"name": "blk.norm.weight.tensor"},
                        }
                    },
                    {
                        "Tensor": {
                            "decl": {"var": 1, "shape": s_w, "element_type": "Bfloat16"},
                            "metadata": {"name": "blk.proj.weight"},
                        }
                    },
                    {
                        "Tensor": {
                            "decl": {"var": 2, "shape": s_dram, "element_type": "Bfloat16"},
                            "metadata": {"name": "input"},
                        }
                    },
                ],
                "constants": {"0": {"Int": {"I64": 0}}, "1": {"Int": {"I64": 1}}},
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": s_dm,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 2,
                                    "output": {"Fresh": {"result": 10}},
                                }
                            }
                        },
                        "src/lib.rs:1",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": s_dm,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 0,
                                    "output": {"Fresh": {"result": 11}},
                                }
                            }
                        },
                        "ops/normalization/rms_norm.rs:1",
                    ),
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
                                    "inputs": {"sram_input": 10, "vrf_inputs": [11]},
                                    "output": {"Fresh": {"result": 12}},
                                }
                            }
                        },
                        "ops/normalization/rms_norm.rs:2",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": s_dm,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 12,
                                    "output": {"Fresh": {"result": 13}},
                                }
                            }
                        },
                        "ops/linear/kernel.rs:1",
                    ),
                    stmt({"Decl": {"var": 14, "shape": s_dm, "element_type": "Bfloat16"}}),
                    stmt(
                        {
                            "For": {
                                "variable": 2,
                                "variable_type": "I64",
                                "begin": {"Var": 0},
                                "end": {"Var": 1},
                                "phi_functions": [{"lhs": 15, "rhs1": 14, "rhs2": 18}],
                                "inner": [
                                    stmt(
                                        {
                                            "TensorOp": {
                                                "Dma": {
                                                    "args": {
                                                        "output_shape": s_dm,
                                                        "output_element_type": "Bfloat16",
                                                    },
                                                    "input": 1,
                                                    "output": {"Fresh": {"result": 16}},
                                                }
                                            }
                                        },
                                        "ops/linear/kernel.rs:2",
                                    ),
                                    stmt(
                                        {
                                            "TensorOp": {
                                                "StoTrf": {
                                                    "args": {
                                                        "trf_shape": s_trf,
                                                        "trf_element_type": "Bfloat16",
                                                    },
                                                    "input": 13,
                                                    "result": 17,
                                                }
                                            }
                                        },
                                        "ops/linear/kernel.rs:3",
                                    ),
                                    stmt(
                                        {
                                            "TensorOp": {
                                                "Tu": {
                                                    "args": {
                                                        "sram_input_shape": s_dm,
                                                        "sram_input_element_type": "Bfloat16",
                                                        "output_shape": s_dm,
                                                        "output_element_type": "Bfloat16",
                                                        "contraction_args": {
                                                            "input_element_type": "Bfloat16",
                                                            "input_shape": s_dm,
                                                            "trf_element_type": "Bfloat16",
                                                            "trf_shape": s_trf,
                                                            "computation_shape": s_dm,
                                                            "output_shape": s_dm,
                                                        },
                                                    },
                                                    "inputs": {
                                                        "sram_input": 16,
                                                        "vrf_inputs": [],
                                                        "trf_input": 17,
                                                    },
                                                    "output": {"Fresh": {"result": 18}},
                                                }
                                            }
                                        },
                                        "ops/linear/kernel.rs:4",
                                    ),
                                ],
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": s_dm,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 15,
                                    "output": {"Fresh": {"result": 19}},
                                }
                            }
                        },
                        "ops/linear/mod.rs:1",
                    ),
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
                                    "inputs": {"sram_input": 10, "vrf_inputs": [19]},
                                    "output": {"Fresh": {"result": 20}},
                                }
                            }
                        },
                        "ops/pointwise/add.rs:1",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": s_dram,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 20,
                                    "output": {"Fresh": {"result": 21}},
                                }
                            }
                        },
                        "src/lib.rs:2",
                    ),
                    stmt({"Return": {"values": [21]}}),
                ],
            }
        },
        "launches": [["run_block", {"chip": 1}]],
    }
    prog = load_visa_json(raw)
    assert extract_weight_fields(prog) == {0: "norm", 1: "proj"}

    visa_path = tmp_path / "block.visa.json"
    sched_path = tmp_path / "block.sched.json"
    raw_path = tmp_path / "block_raw.sched.json"
    visa_path.write_text(json.dumps(raw), encoding="utf-8")

    rc = cli_main(
        [
            "solve",
            str(visa_path),
            "--chips",
            "1",
            "--emit-schedule",
            str(sched_path),
            "--fn-name",
            "custom_step",
            "--model-type",
            "CustomModel",
            "--state-type",
            "()",
            "--input-type",
            "&CustomRows",
            "--result-type",
            "CustomRows",
            "--json",
        ]
    )
    assert rc == 0
    spec = api.parse_schedule_json(sched_path.read_text(encoding="utf-8"))
    assert spec.fn_name == "custom_step"
    assert spec.model_type == "CustomModel"
    assert spec.state_type == "()"
    assert spec.result_type == "CustomRows"
    assert [p.ty for p in spec.params] == ["&CustomRows"]
    paths = [s.path for s in spec.stmts if isinstance(s, RunStmt)]
    assert paths == ["stage_in", "norm", "proj", "add", "stage_out"]

    rc2 = cli_main(
        [
            "solve",
            str(visa_path),
            "--chips",
            "1",
            "--emit-schedule",
            str(raw_path),
            "--no-module-lift",
            "--json",
        ]
    )
    assert rc2 == 0
    raw_spec = api.parse_schedule_json(raw_path.read_text(encoding="utf-8"))
    assert any(isinstance(s, ForStmt) for s in raw_spec.stmts)


def test_lower_fold_carries_mutable_accumulator_across_iterations() -> None:
    """SpecLowerer.lower_fold binds a mutable accumulator before For and threads &mut acc inside."""
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32768),
        1: TensorSpec(1, "c_in", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32768),
        2: TensorSpec(2, "c_out", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32768),
        3: TensorSpec(3, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32768),
    }
    body_op = Op("step", "ve", OpRole.VE, (1,), (2,))
    fold = Fold("layers", "layer", 4, (0,), (1,), (2,), (3,), (body_op,))
    prog = Program("loop_carry", (0,), (3,), (fold,), FrozenMapping(ts))
    m = Machine(chips=1)
    pack = populate_all(prog, m, chips=1)
    sol = api.solve(prog, api.SearchSpec(machine=m, chips=1))
    ir_s = build_schedule_ir(
        prog, sol.chosen, pack.pruned, chips=1, opts=EmitOptions(module_lift=False)
    )

    mut_convs = [s for s in ir_s.stmts if isinstance(s, ConvertStmt) and s.bind.startswith("mut ")]
    assert len(mut_convs) == 1
    acc = mut_convs[0].bind.removeprefix("mut ")
    loops = [s for s in ir_s.stmts if isinstance(s, ForStmt)]
    assert len(loops) == 1
    runs = [s for s in loops[0].body if isinstance(s, RunStmt)]
    assert runs and runs[0].state_expr == f"&mut {acc}"
    assert ir_s.result == acc


def test_buffer_select_variants_and_buffer_write_parse_and_transform() -> None:
    """BufferSelect (Array/Slice/Bytes + TensorDecl) and BufferWrite parse and keep hazards."""
    s_tbl = dram_shape(64, 128)
    s_sel = dram_shape(64, 64)
    raw = {
        "functions": {
            "buf_ops": {
                "params": [
                    {"Tensor": {"decl": {"var": 0, "shape": s_tbl, "element_type": "Bfloat16"}}},
                    {"Tensor": {"decl": {"var": 1, "shape": s_tbl, "element_type": "Bfloat16"}}},
                    {"Tensor": {"decl": {"var": 2, "shape": s_sel, "element_type": "Bfloat16"}}},
                ],
                "constants": {"0": {"Int": {"U64": 0}}},
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "BufferSelect": {
                                    "candidates": {"Array": [0, 1]},
                                    "index": {"Var": 0},
                                    "output": {
                                        "var": 10,
                                        "shape": s_sel,
                                        "element_type": "Bfloat16",
                                    },
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "BufferSelect": {
                                    "candidates": {"Slice": 0},
                                    "index": {"Var": 0},
                                    "output": {
                                        "var": 11,
                                        "shape": s_sel,
                                        "element_type": "Bfloat16",
                                    },
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "BufferSelect": {
                                    "candidates": {"Bytes": 1},
                                    "index": {"Var": 0},
                                    "output": {
                                        "var": 12,
                                        "shape": s_sel,
                                        "element_type": "Bfloat16",
                                    },
                                }
                            }
                        }
                    ),
                    stmt({"TensorOp": {"BufferWrite": {"table": 0, "update": 10, "result": 13}}}),
                    stmt({"Return": {"values": [13]}}),
                ],
            }
        },
        "launches": [["buf_ops", {"chip": 1}]],
    }
    prog = load_visa_json(raw)
    ops = prog.all_ops()
    assert [o.op_type for o in ops] == [
        "bufferselect",
        "bufferselect",
        "bufferselect",
        "bufferwrite",
    ]
    assert ops[0].inputs == (0, 1) and ops[0].outputs == (10,)
    assert ops[1].inputs == (0,) and ops[1].outputs == (11,)
    assert ops[2].inputs == (1,) and ops[2].outputs == (12,)
    assert ops[3].inputs == (0, 10) and ops[3].outputs == (13,) and ops[3].effectful is True
    assert prog.tensors[10].nbytes == 64 * 64 * 2
    assert prog.tensors[13].nbytes == 64 * 128 * 2

    out_v = transform_visa_program(raw, fn_name="buf_ops", op_order=[0, 1, 2, 3, 4])
    assert len(out_v["functions"]["buf_ops"]["body"]) == 5


def test_dmagather_and_dmascatter_size_from_transfer_payload_not_table() -> None:
    """DmaGather prices values_shape and DmaScatter prices updates via store without issuer hold."""
    table_bytes = 256 * 1024 * 1024  # 256 MiB HBM table
    val_bytes = 64 * 1024  # 64 KiB gathered/scattered payload
    idx_bytes = 1024
    ts = {
        0: TensorSpec(
            0, "table", Space.HBM, "bf16", FrozenMapping({"T": table_bytes // 2}), table_bytes
        ),
        1: TensorSpec(
            1, "indices", Space.HBM, "i32", FrozenMapping({"I": idx_bytes // 4}), idx_bytes
        ),
        2: TensorSpec(
            2, "values", Space.DM, "bf16", FrozenMapping({"V": val_bytes // 2}), val_bytes
        ),
        3: TensorSpec(
            3, "table_next", Space.HBM, "bf16", FrozenMapping({"T": table_bytes // 2}), table_bytes
        ),
    }
    g_op = Op("g0", "dmagather", OpRole.GATHER, (0, 1), (2,))
    s_op = Op("s0", "dmascatter", OpRole.GATHER, (2, 1, 0), (3,), effectful=True)
    prog = Program("gs_size", (0, 1), (3,), (g_op, s_op), FrozenMapping(ts))
    m = Machine(chips=1)
    raw = populate_raw(prog, m, chips=1)

    g_dm = next(c for c in raw["g0"] if c.name == "gather_dm")
    expected_g = laws.gather(m, val_bytes) + m.gather_issuer_hold_us
    assert g_dm.total_us() == pytest.approx(expected_g, rel=1e-6)
    assert g_dm.total_us() < laws.gather(m, table_bytes) * 0.05

    s_dm = next(c for c in raw["s0"] if c.name == "scatter_dm")
    expected_s = laws.store(m, val_bytes, 256, active_slices=512)
    assert s_dm.total_us() == pytest.approx(expected_s, rel=1e-6)
    assert s_dm.total_us() < expected_s + m.gather_issuer_hold_us * 0.5
