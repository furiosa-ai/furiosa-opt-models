"""Contract tests for the real vISA Program serde JSON parser and Mapping algebra."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from furiosa_opt_scheduler.api import solve, transform_visa
from furiosa_opt_scheduler.ir.program import (
    Branch,
    ContractionShape,
    Fold,
    Op,
    OpRole,
    Space,
    SsaError,
)
from furiosa_opt_scheduler.ir.visa import dump_ssa_json, load_program, load_ssa_json, load_visa_json
from furiosa_opt_scheduler.ir.visa_mapping import (
    BroadcastMapping,
    ModuloMapping,
    PaddingMapping,
    PairMapping,
    ResizeMapping,
    StrideMapping,
    SymbolMapping,
    abstract_limits,
    mapping_size,
    parse_mapping,
    parse_mapping_shape,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.lower import lower_to_schedule
from furiosa_opt_scheduler.search.codegen.rust_emit import emit_tagless_schedule
from furiosa_opt_scheduler.search.space.ops import populate_all

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def dram_shape(in_slice: dict[str, Any], chips: int = 1) -> dict[str, Any]:
    return {
        "region": "Dram",
        "mappings": {
            "Chip": {"Broadcast": {"size": chips}},
            "InSlice": in_slice,
        },
    }


def sram_shape(
    in_slice: dict[str, Any],
    partitioning: dict[str, Any] | None = None,
    chips: int = 1,
) -> dict[str, Any]:
    mappings: dict[str, Any] = {
        "Chip": {"Broadcast": {"size": chips}},
        "Cluster": {"Broadcast": {"size": 8}},
        "InSlice": in_slice,
    }
    if partitioning is not None:
        mappings["Partitioning"] = partitioning
    return {"region": "Sram", "mappings": mappings}


def trf_shape(in_slice: dict[str, Any], chips: int = 1) -> dict[str, Any]:
    return {
        "region": "Trf",
        "mappings": {
            "Chip": {"Broadcast": {"size": chips}},
            "InSlice": in_slice,
        },
    }


def sym(name: str, size: int) -> dict[str, Any]:
    return {"Symbol": {"symbol": name, "size": size}}


def pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"Pair": {"left": left, "right": right}}


def tensor_param(
    var: int,
    shape: dict[str, Any],
    element_type: str,
    name: str,
    *,
    mutable: bool = False,
) -> dict[str, Any]:
    tag = "TensorMut" if mutable else "Tensor"
    return {
        tag: {
            "decl": {"var": var, "shape": shape, "element_type": element_type},
            "metadata": {"name": name, "shape": "", "source": None},
        }
    }


def stmt(kind: dict[str, Any], description: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] | None = None
    if description is not None:
        meta = {
            "operator": {"description": description, "source": None},
            "result": None,
        }
    return {"kind": kind, "metadata": meta}


def make_tu_args(
    in_shape: dict[str, Any],
    out_shape: dict[str, Any],
    *,
    in_ty: str = "Bfloat16",
    out_ty: str = "Bfloat16",
    contraction: dict[str, Any] | None = None,
    ve: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "sram_input_shape": in_shape,
        "sram_input_element_type": in_ty,
        "fetch_args": {},
        "contraction_args": contraction,
        "ve_args": ve,
        "transpose_args": None,
        "commit_args": None,
        "output_shape": out_shape,
        "output_element_type": out_ty,
    }


def test_parse_all_seven_mapping_variants_and_sizes() -> None:
    """Mapping parser covers all 7 variants and reproduces exact cell sizes and symbol limits."""
    raw = {
        "Pair": {
            "left": {
                "Padding": {
                    "inner": {
                        "Resize": {
                            "inner": {
                                "Stride": {
                                    "inner": {"Symbol": {"symbol": "M", "size": 512}},
                                    "stride": 8,
                                }
                            },
                            "resize": 48,
                        }
                    },
                    "padding": 64,
                    "kind": "Zero",
                }
            },
            "right": {
                "Pair": {
                    "left": {
                        "Modulo": {
                            "inner": {"Symbol": {"symbol": "K", "size": 256}},
                            "modulo": 32,
                        }
                    },
                    "right": {"Broadcast": {"size": 2}},
                }
            },
        }
    }
    parsed = parse_mapping(raw)
    assert isinstance(parsed, PairMapping)
    assert isinstance(parsed.left, PaddingMapping)
    assert parsed.left.kind == "Zero"
    assert isinstance(parsed.left.inner, ResizeMapping)
    assert isinstance(parsed.left.inner.inner, StrideMapping)
    assert isinstance(parsed.left.inner.inner.inner, SymbolMapping)
    assert isinstance(parsed.right, PairMapping)
    assert isinstance(parsed.right.left, ModuloMapping)
    assert isinstance(parsed.right.right, BroadcastMapping)

    assert mapping_size(parsed) == 64 * 32 * 2
    assert abstract_limits(parsed) == {"M": 512, "K": 256}


def test_mapping_rejects_mock_split_unknown_padding_and_inconsistent_symbol() -> None:
    """Malformed or mock mappings fail loudly with SsaError."""
    with pytest.raises(SsaError, match="Split"):
        parse_mapping({"Split": {"inner": sym("A", 64)}})

    with pytest.raises(SsaError, match="PaddingKind"):
        parse_mapping({"Padding": {"inner": sym("A", 32), "padding": 64, "kind": "Invalid"}})

    inconsistent = pair(sym("A", 64), sym("A", 128))
    with pytest.raises(SsaError, match="inconsistent"):
        abstract_limits(parse_mapping(inconsistent))

    with pytest.raises(SsaError):
        parse_mapping_shape({"region": "UnknownRegion", "mappings": {}})


def test_tu_contraction_vs_ve_only_classification_and_metadata_refinement() -> None:
    """Tu classifies contraction_args -> PROJ and ve_args -> VE refined by statement metadata."""
    a_sh = sram_shape(pair(sym("M", 128), sym("K", 256)))
    w_sh = trf_shape(pair(sym("K", 256), sym("N", 512)))
    c_sh = sram_shape(pair(sym("M", 128), sym("N", 512)))
    comp_sh = sram_shape(pair(pair(sym("M", 128), sym("K", 256)), sym("N", 512)))

    contraction_args = {
        "input_element_type": "Float8e4m3",
        "input_shape": a_sh,
        "trf_element_type": "Float8e4m3",
        "trf_shape": w_sh,
        "computation_shape": comp_sh,
        "output_shape": c_sh,
        "acc_reduce_op": "Add",
    }
    ve_args = {"signature": {}, "vau": {"op": "Mul"}, "vru": None, "execution_order": "VauFirst"}

    raw_prog = {
        "functions": {
            "block::fwd": {
                "params": [
                    tensor_param(0, a_sh, "Float8e4m3", "act"),
                    tensor_param(1, w_sh, "Float8e4m3", "weight"),
                    {"Scalar": 10},
                    {"Struct": "LayerMeta"},
                ],
                "constants": {},
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(
                                        a_sh,
                                        c_sh,
                                        in_ty="Float8e4m3",
                                        out_ty="Bfloat16",
                                        contraction=contraction_args,
                                        ve=ve_args,
                                    ),
                                    "inputs": {
                                        "sram_input": 0,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": 1,
                                    },
                                    "output": {"Fresh": {"result": 2}},
                                }
                            }
                        },
                        description="linear_proj",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(c_sh, c_sh, ve=ve_args),
                                    "inputs": {
                                        "sram_input": 2,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": None,
                                    },
                                    "output": {"Fresh": {"result": 3}},
                                }
                            }
                        },
                        description="rms_norm",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(c_sh, c_sh, ve=ve_args),
                                    "inputs": {
                                        "sram_input": 3,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": None,
                                    },
                                    "output": {"Fresh": {"result": 4}},
                                }
                            }
                        },
                        description="silu_act",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(c_sh, c_sh, ve=ve_args),
                                    "inputs": {
                                        "sram_input": 4,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": None,
                                    },
                                    "output": {"Fresh": {"result": 5}},
                                }
                            }
                        },
                        description="residual_add",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(
                                        c_sh, c_sh, out_ty="Float8e4m3", ve=ve_args
                                    ),
                                    "inputs": {
                                        "sram_input": 5,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": None,
                                    },
                                    "output": {"Fresh": {"result": 6}},
                                }
                            }
                        },
                        description="fp8_quant",
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(c_sh, c_sh, ve=ve_args),
                                    "inputs": {
                                        "sram_input": 6,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": None,
                                    },
                                    "output": {"Fresh": {"result": 7}},
                                }
                            }
                        },
                    ),
                    stmt({"Return": {"values": [7]}}),
                ],
            }
        },
        "launches": [["block::fwd", {"chip": 4, "pe": 8}]],
    }

    prog = load_visa_json(raw_prog)
    assert prog.name == "block::fwd"
    assert prog.chips_hint == 4
    assert prog.inputs == (0, 1)
    assert prog.outputs == (7,)
    ops = prog.all_ops()
    assert [op.role for op in ops] == [
        OpRole.PROJ,
        OpRole.NORM,
        OpRole.ACT,
        OpRole.ADD,
        OpRole.QUANT,
        OpRole.VE,
    ]
    assert ops[0].inputs == (0, 1)
    assert ops[0].shape == ContractionShape(128, 256, 512, 1, fp8=True, fp4=False, fp32=False)


def test_write_view_alias_mut_tensor_mut_and_launches() -> None:
    """TensorMut, AliasMut with Tile, OutputBinding::WriteView, and launches parse losslessly."""
    full_sh = dram_shape(pair(sym("M", 256), sym("N", 128)), chips=2)
    tile_sh = sram_shape(pair(sym("M", 64), sym("N", 128)), chips=2)
    ve_args = {"signature": {}, "vau": {"op": "Copy"}, "vru": None, "execution_order": "VauFirst"}

    raw_prog = {
        "functions": {
            "helper": {"params": [], "constants": {}, "body": []},
            "kernel::write_tile": {
                "params": [
                    tensor_param(0, tile_sh, "Bfloat16", "src"),
                    tensor_param(1, full_sh, "Bfloat16", "dst", mutable=True),
                ],
                "constants": {"0": {"Int": {"Usize": 0}}},
                "body": [
                    stmt(
                        {
                            "AliasMut": {
                                "var": 2,
                                "src": 1,
                                "tiles": [
                                    {
                                        "index": sym("M", 256),
                                        "start": 0,
                                        "len": 64,
                                        "target": {
                                            "class": "InSlice",
                                            "mapping": pair(sym("M", 64), sym("N", 128)),
                                        },
                                    }
                                ],
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(tile_sh, tile_sh, ve=ve_args),
                                    "inputs": {
                                        "sram_input": 0,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": None,
                                    },
                                    "output": {"WriteView": {"result": 3, "target": 2}},
                                }
                            }
                        }
                    ),
                    stmt({"Return": {"values": [3]}}),
                ],
            },
        },
        "launches": [["kernel::write_tile", {"chip": 2}]],
    }

    prog = load_visa_json(raw_prog)
    assert prog.name == "kernel::write_tile"
    assert prog.chips_hint == 2
    assert prog.inputs == (0, 1)
    assert prog.outputs == (3,)
    assert prog.tensors[2].axes.to_dict() == {"M": 64, "N": 128}
    assert prog.tensors[3].axes.to_dict() == {"M": 256, "N": 128}
    assert prog.tensors[3].space == Space.HBM
    ops = prog.all_ops()
    assert len(ops) == 1
    assert ops[0].outputs == (3,)
    assert ops[0].effectful is True
    assert ops[0].attrs["output_binding"] == "write_view"
    assert ops[0].attrs["write_target"] == 2


def test_for_to_fold_and_branch_to_branch_and_comm_ops() -> None:
    """For lowers to Fold with resolved trip count, Branch lowers to Branch with phis."""
    sh = sram_shape(pair(sym("M", 64), sym("N", 64)))
    ve_args = {"signature": {}, "vau": {"op": "Add"}, "vru": None, "execution_order": "VauFirst"}

    raw_prog = {
        "functions": {
            "ctrl::loop_and_branch": {
                "params": [
                    tensor_param(0, sh, "Bfloat16", "x"),
                    {"Scalar": 10},
                ],
                "constants": {
                    "0": {"Int": {"U64": 0}},
                    "1": {"Int": {"U64": 8}},
                    "2": {"Bool": True},
                },
                "body": [
                    stmt(
                        {
                            "For": {
                                "variable": 3,
                                "variable_type": "U64",
                                "loop_hint": {"Bound": {"max": 16}},
                                "begin": 0,
                                "end": 1,
                                "loop_carried": [
                                    {"initial": 0, "current": 4, "next": 5, "result": 6}
                                ],
                                "inner": [
                                    stmt(
                                        {
                                            "TensorOp": {
                                                "Tu": {
                                                    "args": make_tu_args(sh, sh, ve=ve_args),
                                                    "inputs": {
                                                        "sram_input": 4,
                                                        "interleaved_input": None,
                                                        "vrf_inputs": [],
                                                        "trf_input": None,
                                                    },
                                                    "output": {"Fresh": {"result": 5}},
                                                }
                                            }
                                        },
                                        description="add_step",
                                    )
                                ],
                            }
                        }
                    ),
                    stmt(
                        {
                            "Branch": {
                                "condition": 2,
                                "then_branch": [
                                    stmt(
                                        {
                                            "TensorOp": {
                                                "TensorDmaDramChipShuffle": {
                                                    "source_chips": [1, 0, 3, 2],
                                                    "input": 6,
                                                    "result": 7,
                                                }
                                            }
                                        }
                                    )
                                ],
                                "else_branch": [
                                    stmt(
                                        {
                                            "TensorOp": {
                                                "Tu": {
                                                    "args": make_tu_args(sh, sh, ve=ve_args),
                                                    "inputs": {
                                                        "sram_input": 6,
                                                        "interleaved_input": None,
                                                        "vrf_inputs": [],
                                                        "trf_input": None,
                                                    },
                                                    "output": {"Fresh": {"result": 8}},
                                                }
                                            }
                                        }
                                    )
                                ],
                                "tensor_phis": [{"lhs": 9, "rhs1": 7, "rhs2": 8}],
                                "scalar_phis": [],
                            }
                        }
                    ),
                    stmt({"Return": {"values": [9]}}),
                ],
            }
        },
        "launches": [["ctrl::loop_and_branch", {"chip": 4, "pe": 8}]],
    }

    prog = load_visa_json(raw_prog)
    assert len(prog.nodes) == 2
    fold = prog.nodes[0]
    assert isinstance(fold, Fold)
    assert fold.count == 8
    assert fold.init == (0,)
    assert fold.carry_in == (4,)
    assert fold.carry_out == (5,)
    assert fold.outputs == (6,)

    branch = prog.nodes[1]
    assert isinstance(branch, Branch)
    assert branch.active_arm == 0
    assert branch.outputs == (9,)
    assert len(branch.arms) == 2
    assert branch.arms[0].name == "then"
    assert branch.arms[0].outputs == (7,)
    assert branch.arms[1].name == "else"
    assert branch.arms[1].outputs == (8,)

    shuffle_op = branch.arms[0].body[0]
    assert isinstance(shuffle_op, Op)
    assert shuffle_op.role == OpRole.PCIE
    assert prog.tensors[7].comm_chips == 4


def test_rejects_mock_visa_and_missing_outputs_loudly() -> None:
    """Mock VISA formats without real OutputBinding / args / launches fail with SsaError."""
    legacy_mock = {
        "functions": {
            "mock::mm": {
                "params": [
                    tensor_param(0, dram_shape(sym("A", 64)), "Int8", "lhs"),
                    tensor_param(1, dram_shape(sym("B", 64)), "Int8", "rhs"),
                ],
                "constants": {},
                "body": [
                    {"kind": {"TensorOp": {"Tu": {"inputs": [0, 1]}}}},
                ],
            }
        },
        "launches": [["mock::mm", {"chip": 1, "pe": 8}]],
    }
    with pytest.raises(SsaError):
        load_visa_json(legacy_mock)

    no_launches = {
        "functions": {
            "f": {"params": [], "constants": {}, "body": []},
        }
    }
    with pytest.raises(SsaError, match="launches"):
        load_visa_json(no_launches)

    bad_launch = {
        "functions": {"f": {"params": [], "constants": {}, "body": []}},
        "launches": [["missing_fn", {"chip": 1, "pe": 8}]],
    }
    with pytest.raises(SsaError, match="missing_fn"):
        load_visa_json(bad_launch)


def test_remaining_statement_kinds_and_tensor_ops_lossless() -> None:
    """All remaining StatementKind and TensorOp variants parse strictly with exact roles."""
    sram_sh = sram_shape(pair(sym("M", 64), sym("N", 64)))
    dram_sh = dram_shape(pair(sym("M", 64), sym("N", 64)))
    vrf_sh = {
        "region": "Vrf",
        "mappings": {"Chip": {"Broadcast": {"size": 1}}, "InSlice": sym("M", 64)},
    }
    spm_sh = {
        "region": "Spm",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 8}},
            "Pe": {"Padding": {"inner": {"Broadcast": {"size": 1}}, "padding": 8, "kind": "Top"}},
            "InSlice": {"Broadcast": {"size": 1}},
        },
    }

    raw_prog = {
        "functions": {
            "all::ops": {
                "params": [
                    tensor_param(0, dram_sh, "Bfloat16", "table0"),
                    tensor_param(1, dram_sh, "Bfloat16", "table1"),
                    tensor_param(2, dram_sh, "Int32", "idx"),
                    {"Scalar": 20},
                    {"Scalar": 21},
                ],
                "constants": {"0": {"Int": {"U64": 0}}, "1": "Unit"},
                "body": [
                    stmt({"Decl": {"var": 3, "shape": sram_sh, "element_type": "Bfloat16"}}),
                    stmt({"ScalarOp": {"result": 22, "value": {"Const": {"Int": {"U64": 3}}}}}),
                    stmt({"ScalarLoad": {"var": 23, "src": 3, "ty": "U64"}}),
                    stmt({"SpmLoad": {"var": 24, "src": 3, "index": 0, "ty": "I32"}}),
                    stmt(
                        {
                            "TensorOp": {
                                "BufferSelect": {"candidates": [0, 1], "index": 20, "result": 4}
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "DmaScatter": {
                                    "args": {
                                        "updates_shape": sram_sh,
                                        "indices_shape": dram_sh,
                                        "table_shape": dram_sh,
                                        "domain": sym("M", 64),
                                        "indexed_axis": sym("M", 64),
                                        "element_type": "Bfloat16",
                                        "scaled": False,
                                    },
                                    "updates": 3,
                                    "indices": 2,
                                    "table": 4,
                                    "result": 5,
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "TensorDmaSramRedistribute": {
                                    "args": {
                                        "sources": [],
                                        "axes_to_slice": [],
                                        "result_element": sym("M", 64),
                                        "output_shape": sram_sh,
                                    },
                                    "input": 3,
                                    "output": {"Fresh": {"result": 6}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "StoVrf": {
                                    "args": {"vrf_shape": vrf_sh, "vrf_element_type": "Bfloat16"},
                                    "input": 6,
                                    "output": {"Fresh": {"result": 7}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "LowLevelReshape": {
                                    "input_shape": sram_sh,
                                    "output_shape": sram_sh,
                                    "element_type": None,
                                    "input": 6,
                                    "result": 8,
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "LowLevelSlice": {
                                    "args": {
                                        "offsets_per_cluster": [0],
                                        "lumped_input_shape": sram_sh,
                                        "output_shape": sram_sh,
                                    },
                                    "input": 8,
                                    "result": 9,
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "SpmWrite": {
                                    "shape": spm_sh,
                                    "element_type": "Int32",
                                    "kind": "Zero",
                                    "output": {"Fresh": {"result": 10}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Memset": {
                                    "args": {
                                        "shape": sram_sh,
                                        "element_type": "Bfloat16",
                                        "value": "Zero",
                                    },
                                    "output": {"Fresh": {"result": 11}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "PerCluster": {
                                "inner": [
                                    stmt(
                                        {
                                            "For": {
                                                "variable": 30,
                                                "variable_type": "U64",
                                                "loop_hint": {"Bound": {"max": 5}},
                                                "begin": 0,
                                                "end": 21,
                                                "loop_carried": [],
                                                "inner": [stmt({"Panic": {"message": "oom"}})],
                                            }
                                        }
                                    )
                                ]
                            }
                        }
                    ),
                    stmt({"Return": {"values": [11]}}),
                ],
            }
        },
        "launches": [["all::ops", {"chip": 1, "pe": 8}]],
    }

    prog = load_visa_json(raw_prog)
    by_type = {op.op_type: op for op in prog.all_ops()}
    assert by_type["bufferselect"].inputs == (0, 1)
    assert by_type["dmascatter"].role == OpRole.GATHER
    assert by_type["dmascatter"].effectful is True
    assert by_type["tensordmasramredistribute"].role == OpRole.MULTICAST
    assert by_type["stovrf"].role == OpRole.OTHER
    assert prog.tensors[7].space == Space.VRF
    assert by_type["lowlevelreshape"].role == OpRole.OTHER
    assert by_type["lowlevelslice"].role == OpRole.OTHER
    assert by_type["spmwrite"].effectful is True
    assert by_type["memset"].effectful is True
    folds = [n for n in prog.nodes if isinstance(n, Fold)]
    assert len(folds) == 1 and folds[0].count == 5


def test_real_fixtures_load_roundtrip_and_solve() -> None:
    """Real Program fixtures load cleanly, round-trip SSA, and matmul_4096 solves with proof."""
    mm = load_program(FIXTURES / "matmul_4096.visa.json")
    assert mm.source_kind == "visa"
    proj_ops = [op for op in mm.all_ops() if op.role == OpRole.PROJ]
    assert len(proj_ops) == 1
    assert proj_ops[0].shape is not None
    assert (proj_ops[0].shape.m, proj_ops[0].shape.k, proj_ops[0].shape.n) == (4096, 4096, 4096)

    dumped = dump_ssa_json(mm)
    reloaded = load_ssa_json(dumped)
    assert reloaded.name == mm.name
    assert len(reloaded.all_ops()) == len(mm.all_ops())

    sol = solve(mm)
    assert sol.verdict.verified is True
    assert sol.lower_bound_us > 0.0

    lb = load_program(FIXTURES / "loop_branch_kernel.visa.json")
    assert lb.source_kind == "visa"
    assert lb.has_hierarchy()
    assert lb.contains_branch()
    roles = {op.role for op in lb.all_ops()}
    assert {OpRole.PROJ, OpRole.GATHER, OpRole.PCIE}.issubset(roles)
    assert any(isinstance(n, Fold) for n in lb.nodes)
    assert any(isinstance(n, Branch) for n in lb.nodes)


def test_authentic_visa_serde_edge_cases_const_spmwrite_loophint_and_constants() -> None:
    """Parser matches npu-visa-syntax serde for Const, SpmWriteKind, LoopHint, and constant keys."""
    dram_sh = dram_shape(sym("M", 64))
    spm_sh = {
        "region": "Spm",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Pe": {"Padding": {"inner": {"Broadcast": {"size": 1}}, "padding": 4, "kind": "Top"}},
            "InSlice": {"Broadcast": {"size": 1}},
        },
    }
    raw_prog = {
        "functions": {
            "serde::edge_cases": {
                "params": [
                    tensor_param(0, dram_sh, "Bfloat16", "x"),
                    {"Scalar": 0},
                ],
                "constants": {
                    "1": "Unit",
                    "2": {"Bool": True},
                    "3": {"Int": {"Usize": 0}},
                    "4": {"Int": {"Isize": -1}},
                    "5": {"Int": {"I32": -4}},
                    "6": {"Int": {"U32": 4}},
                    "7": {"Int": {"I64": -8}},
                    "8": {"Int": {"U64": 8}},
                    "9": {"Int": {"I8": -2}},
                    "10": {"Int": {"I16": 16}},
                    "11": {"Int": {"I4": 3}},
                    "12": {"Float": {"F32": 1.5}},
                    "13": {"Float": {"F32": None}},
                    "14": {"Float": {"Bf16": 16256}},
                    "15": {"Float": {"F8e4m3": 56}},
                },
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "SpmWrite": {
                                    "shape": spm_sh,
                                    "element_type": "Int32",
                                    "kind": "Zero",
                                    "output": {"Fresh": {"result": 1}},
                                }
                            }
                        }
                    ),
                    stmt({"AliasMut": {"var": 2, "src": 1, "tiles": []}}),
                    stmt(
                        {
                            "TensorOp": {
                                "SpmWrite": {
                                    "shape": spm_sh,
                                    "element_type": "Int32",
                                    "kind": {"Store": {"index": 3, "value": 6}},
                                    "output": {"WriteView": {"result": 3, "target": 2}},
                                }
                            }
                        }
                    ),
                    stmt({"SpmLoad": {"var": 20, "src": 3, "index": 3, "ty": "I32"}}),
                    stmt(
                        {
                            "PerCluster": {
                                "inner": [
                                    stmt(
                                        {
                                            "For": {
                                                "variable": 21,
                                                "variable_type": "U64",
                                                "loop_hint": "Unroll",
                                                "begin": 3,
                                                "end": 8,
                                                "inner": [stmt({"Panic": {"message": "bounds"}})],
                                                "loop_carried": [],
                                            }
                                        }
                                    )
                                ]
                            }
                        }
                    ),
                    stmt({"Return": {"values": [3]}}),
                ],
            }
        },
        "launches": [["serde::edge_cases", {"chip": 1, "pe": 8}]],
    }

    prog = load_visa_json(raw_prog)
    spm_ops = [op for op in prog.all_ops() if op.op_type == "spmwrite"]
    assert len(spm_ops) == 2
    assert spm_ops[1].attrs.get("output_binding") == "write_view"
    folds = [n for n in prog.nodes if isinstance(n, Fold)]
    assert len(folds) == 1 and folds[0].count == 8

    for bad_const in (
        {"Unit": 1},
        {"Float": {"Bf16": 1.5}},
        {"Float": {"Bf16": -1}},
        {"Float": {"F8e4m3": 256}},
    ):
        bad = {
            "functions": {
                "k": {
                    "params": [tensor_param(0, dram_sh, "Bfloat16", "x")],
                    "constants": {"0": bad_const},
                    "body": [stmt({"Return": {"values": [0]}})],
                }
            },
            "launches": [["k", {"chip": 1}]],
        }
        with pytest.raises(SsaError):
            load_visa_json(bad)

    for bad_key in ("not_int", "-1"):
        bad = {
            "functions": {
                "k": {
                    "params": [tensor_param(0, dram_sh, "Bfloat16", "x")],
                    "constants": {bad_key: "Unit"},
                    "body": [stmt({"Return": {"values": [0]}})],
                }
            },
            "launches": [["k", {"chip": 1}]],
        }
        with pytest.raises(SsaError):
            load_visa_json(bad)

    for bad_kind in ("Bogus", {"Store": {"index": "bad", "value": 0}}):
        bad = {
            "functions": {
                "k": {
                    "params": [tensor_param(0, dram_sh, "Bfloat16", "x")],
                    "constants": {},
                    "body": [
                        stmt(
                            {
                                "TensorOp": {
                                    "SpmWrite": {
                                        "shape": spm_sh,
                                        "element_type": "Int32",
                                        "kind": bad_kind,
                                        "output": {"Fresh": {"result": 1}},
                                    }
                                }
                            }
                        ),
                        stmt({"Return": {"values": [1]}}),
                    ],
                }
            },
            "launches": [["k", {"chip": 1}]],
        }
        with pytest.raises(SsaError):
            load_visa_json(bad)

    bad_hint = {
        "functions": {
            "k": {
                "params": [tensor_param(0, dram_sh, "Bfloat16", "x")],
                "constants": {"0": {"Int": {"U64": 0}}, "1": {"Int": {"U64": 2}}},
                "body": [
                    stmt(
                        {
                            "For": {
                                "variable": 2,
                                "variable_type": "U64",
                                "loop_hint": {"Unroll": 4},
                                "begin": 0,
                                "end": 1,
                                "inner": [],
                                "loop_carried": [],
                            }
                        }
                    ),
                    stmt({"Return": {"values": [0]}}),
                ],
            }
        },
        "launches": [["k", {"chip": 1}]],
    }
    with pytest.raises(SsaError):
        load_visa_json(bad_hint)


def test_authentic_compiler_visa_end_to_end_solve_codegen_and_transform() -> None:
    """Authentic npu-visa-syntax JSON runs load -> solve -> emit_tagless_schedule -> transform."""
    src_span = {
        "file": "kernel.rs",
        "start": {"line": 12, "character": 4},
        "end": {"line": 12, "character": 40},
    }
    a_dram = dram_shape(pair(sym("M", 128), sym("K", 256)))
    w_dram = dram_shape(pair(sym("K", 256), sym("N", 256)))
    a_sram = sram_shape(pair(sym("M", 128), sym("K", 256)))
    w_sram = sram_shape(pair(sym("K", 256), sym("N", 256)))
    w_trf = trf_shape(pair(sym("K", 256), sym("N", 256)))
    c_sram = sram_shape(pair(sym("M", 128), sym("N", 256)))
    comp_sh = sram_shape(pair(pair(sym("M", 128), sym("K", 256)), sym("N", 256)))
    c_dram = dram_shape(pair(sym("M", 128), sym("N", 256)))

    def with_meta(kind: dict[str, Any], desc: str, res_name: str) -> dict[str, Any]:
        return {
            "kind": kind,
            "metadata": {
                "operator": {"description": desc, "source": src_span},
                "result": {"name": res_name, "shape": desc, "source": src_span},
            },
        }

    authentic: dict[str, Any] = {
        "functions": {
            "dense::gemm": {
                "params": [
                    tensor_param(0, a_dram, "Bfloat16", "lhs"),
                    tensor_param(1, w_dram, "Bfloat16", "rhs"),
                ],
                "constants": {
                    "0": {"Int": {"U64": 0}},
                    "1": {"Int": {"U64": 4}},
                    "2": {"Float": {"F32": None}},
                },
                "body": [
                    with_meta(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_shape": a_dram,
                                        "input_element_type": "Bfloat16",
                                        "input_buffer_type": "Dram",
                                        "stream_shape": None,
                                        "output_shape": a_sram,
                                        "output_element_type": "Bfloat16",
                                        "output_buffer_type": "Sram",
                                    },
                                    "input": 0,
                                    "output": {"Fresh": {"result": 2}},
                                }
                            }
                        },
                        "load_lhs",
                        "lhs_dm",
                    ),
                    with_meta(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_shape": w_dram,
                                        "input_element_type": "Bfloat16",
                                        "input_buffer_type": "Dram",
                                        "stream_shape": None,
                                        "output_shape": w_sram,
                                        "output_element_type": "Bfloat16",
                                        "output_buffer_type": "Sram",
                                    },
                                    "input": 1,
                                    "output": {"Fresh": {"result": 3}},
                                }
                            }
                        },
                        "load_rhs",
                        "rhs_dm",
                    ),
                    with_meta(
                        {
                            "TensorOp": {
                                "StoTrf": {
                                    "args": {
                                        "sram_input_shape": w_sram,
                                        "sram_input_element_type": "Bfloat16",
                                        "fs_output_shape": w_sram,
                                        "broadcast_kind": "NoBroadcast",
                                        "fn_output_shape": w_sram,
                                        "trf_shape": w_trf,
                                        "trf_element_type": "Bfloat16",
                                        "is_main_context": True,
                                    },
                                    "input": 3,
                                    "result": 4,
                                }
                            }
                        },
                        "sto_trf",
                        "rhs_trf",
                    ),
                    with_meta(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": make_tu_args(
                                        a_sram,
                                        c_sram,
                                        contraction={
                                            "input_element_type": "Bfloat16",
                                            "input_shape": a_sram,
                                            "trf_element_type": "Bfloat16",
                                            "trf_shape": w_trf,
                                            "computation_shape": comp_sh,
                                            "output_shape": c_sram,
                                            "acc_reduce_op": "Add",
                                        },
                                    ),
                                    "inputs": {
                                        "sram_input": 2,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": 4,
                                    },
                                    "output": {"Fresh": {"result": 5}},
                                }
                            }
                        },
                        "gemm_tu",
                        "out_dm",
                    ),
                    with_meta(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_shape": c_sram,
                                        "input_element_type": "Bfloat16",
                                        "input_buffer_type": "Sram",
                                        "stream_shape": None,
                                        "output_shape": c_dram,
                                        "output_element_type": "Bfloat16",
                                        "output_buffer_type": "Dram",
                                    },
                                    "input": 5,
                                    "output": {"Fresh": {"result": 6}},
                                }
                            }
                        },
                        "store_out",
                        "out_hbm",
                    ),
                    stmt({"Return": {"values": [6]}}),
                ],
            }
        },
        "launches": [["dense::gemm", {"chip": 1, "pe": 8}]],
    }

    prog = load_program(authentic)
    assert prog.source_kind == "visa"
    sol = solve(prog)
    assert sol.verdict.verified is True
    assert sol.lower_bound_us > 0.0

    m = Machine(chips=sol.certificate.chips)
    pack = populate_all(prog, m, chips=m.chips)
    block = lower_to_schedule(
        prog,
        sol.chosen,
        pack.pruned,
        op_order=sol.certificate.op_order,
        edge_bridges=sol.certificate.edge_bridges,
    )
    tagless_rs = emit_tagless_schedule(block)
    assert "pub fn dense_gemm<S: Schedule>(" in tagless_rs
    assert "s.run(" in tagless_rs

    reordered = transform_visa(authentic, op_order=[1, 0, 2, 3, 4, 5])
    reloaded = load_program(reordered)
    assert len(reloaded.all_ops()) == len(prog.all_ops())
    first_meta = reordered["functions"]["dense::gemm"]["body"][0]["metadata"]
    assert first_meta["result"]["name"] == "rhs_dm"
