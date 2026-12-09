"""Contract tests for pure lossless vISA-to-vISA schedule transformations."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from furiosa_opt_scheduler.ir.program import SsaError
from furiosa_opt_scheduler.ir.visa_transform import (
    apply_loop_hints,
    apply_op_order,
    transform_visa_program,
)


def make_meta(desc: str, result_name: str | None = None) -> dict[str, Any]:
    return {
        "operator": {
            "description": desc,
            "source": {
                "file": "/src/kernel.rs",
                "start": {"line": 10, "character": 5},
                "end": {"line": 10, "character": 42},
            },
        },
        "result": (
            {"name": result_name, "shape": "Dm[64, 128]", "source": None}
            if result_name is not None
            else None
        ),
    }


def make_shape(region: str = "Sram") -> dict[str, Any]:
    return {
        "region": region,
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "InSlice": {"Symbol": {"symbol": "D0", "size": 64}},
        },
    }


def make_decl(var: int, region: str = "Sram") -> dict[str, Any]:
    return {
        "kind": {
            "Decl": {
                "var": var,
                "shape": make_shape(region),
                "element_type": "Bf16",
            }
        },
        "metadata": None,
    }


def make_dma(
    src: int,
    output: dict[str, Any],
    *,
    tag: str = "dma_args",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {"opaque_tag": tag, "stride": [64, 1]},
                    "input": src,
                    "output": output,
                }
            }
        },
        "metadata": meta,
    }


def make_tu(
    sram: int,
    output: dict[str, Any],
    *,
    trf: int | None = None,
    vrf: list[int] | None = None,
    interleaved: int | None = None,
    tag: str = "tu_args",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "kind": {
            "TensorOp": {
                "Tu": {
                    "args": {"opaque_unit": tag, "acc_mode": "Fp32"},
                    "inputs": {
                        "sram_input": sram,
                        "interleaved_input": interleaved,
                        "vrf_inputs": list(vrf) if vrf is not None else [],
                        "trf_input": trf,
                    },
                    "output": output,
                }
            }
        },
        "metadata": meta,
    }


def make_program(
    body: list[dict[str, Any]],
    *,
    fn_name: str = "mod::kernel",
    constants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "functions": {
            fn_name: {
                "params": [
                    {
                        "Tensor": {
                            "decl": {
                                "var": 0,
                                "shape": make_shape("Dram"),
                                "element_type": "Bf16",
                            },
                            "metadata": {"name": "a", "shape": "Dram[64]", "source": None},
                        }
                    },
                    {
                        "Tensor": {
                            "decl": {
                                "var": 1,
                                "shape": make_shape("Dram"),
                                "element_type": "Bf16",
                            },
                            "metadata": {"name": "b", "shape": "Dram[64]", "source": None},
                        }
                    },
                ],
                "body": body,
                "constants": constants if constants is not None else {"0": {"Int": {"I32": 0}}},
            }
        },
        "launches": [[fn_name, {"chip": 1, "pe": 8}]],
    }


def test_legal_reorder_preserves_opaque_fields_and_does_not_mutate_input() -> None:
    """Reordering independent Dma/Tu statements preserves all opaque fields byte-for-byte."""
    s0 = make_dma(0, {"Fresh": {"result": 10}}, tag="dma_a", meta=make_meta("load_a", "a_dm"))
    s1 = make_dma(1, {"Fresh": {"result": 11}}, tag="dma_b", meta=make_meta("load_b", "b_dm"))
    s2 = make_tu(10, {"Fresh": {"result": 12}}, tag="tu_a", meta=make_meta("act_a", "y_a"))
    s3 = make_tu(11, {"Fresh": {"result": 13}}, tag="tu_b", meta=make_meta("act_b", "y_b"))
    s4 = {"kind": {"Return": {"values": [12, 13]}}, "metadata": None}
    raw = make_program([s0, s1, s2, s3, s4])
    snapshot = copy.deepcopy(raw)

    reordered = apply_op_order(raw, "mod::kernel", [1, 3, 0, 2, 4])

    assert raw == snapshot
    fn_out = reordered["functions"]["mod::kernel"]
    assert fn_out["body"] == [s1, s3, s0, s2, s4]
    assert fn_out["constants"] == raw["functions"]["mod::kernel"]["constants"]
    assert fn_out["params"] == raw["functions"]["mod::kernel"]["params"]
    assert reordered["launches"] == raw["launches"]

    # Mutating the returned dict must never alias the original input.
    fn_out["body"][0]["kind"]["TensorOp"]["Dma"]["args"]["opaque_tag"] = "mutated"
    assert raw == snapshot


def test_illegal_swap_across_tensor_raw_edge_raises_ssa_error() -> None:
    """Swapping a TensorVar consumer ahead of its producer raises SsaError with indices and var."""
    s0 = make_dma(0, {"Fresh": {"result": 10}})
    s1 = make_tu(10, {"Fresh": {"result": 11}})
    s2 = {"kind": {"Return": {"values": [11]}}, "metadata": None}
    raw = make_program([s0, s1, s2])

    with pytest.raises(SsaError) as exc_info:
        apply_op_order(raw, "mod::kernel", [1, 0, 2])

    msg = str(exc_info.value)
    assert "0" in msg and "1" in msg
    assert "10" in msg


def test_illegal_swap_across_alias_mut_and_write_view_raises_ssa_error() -> None:
    """Tracing Alias/AliasMut to root tensor vars catches RAW, WAR, and WAW WriteView hazards."""
    s0 = make_decl(20)
    s1 = {"kind": {"AliasMut": {"var": 21, "src": 20, "tiles": []}}, "metadata": None}
    s2 = make_dma(20, {"Fresh": {"result": 30}})
    s3 = make_tu(0, {"WriteView": {"result": 22, "target": 21}})
    s4 = make_dma(20, {"Fresh": {"result": 31}})
    s5 = {"kind": {"Return": {"values": [22, 30, 31]}}, "metadata": None}
    raw = make_program([s0, s1, s2, s3, s4, s5])

    # Move WriteView (3) before AliasMut (1).
    with pytest.raises(SsaError, match=r"1.*3|3.*1"):
        apply_op_order(raw, "mod::kernel", [0, 3, 1, 2, 4, 5])

    # Move WriteView (3) before earlier root read (2): WAR on root TensorVar(20).
    with pytest.raises(SsaError) as war_exc:
        apply_op_order(raw, "mod::kernel", [0, 1, 3, 2, 4, 5])
    assert "20" in str(war_exc.value)

    # Move later root read (4) before WriteView (3): RAW on root TensorVar(20).
    with pytest.raises(SsaError) as raw_exc:
        apply_op_order(raw, "mod::kernel", [0, 1, 2, 4, 3, 5])
    assert "20" in str(raw_exc.value)

    # Chained AliasMut -> WAW across two views of the same root tensor.
    s_v1 = {"kind": {"AliasMut": {"var": 21, "src": 20, "tiles": []}}, "metadata": None}
    s_v2 = {"kind": {"AliasMut": {"var": 23, "src": 21, "tiles": []}}, "metadata": None}
    s_w1 = make_tu(0, {"WriteView": {"result": 22, "target": 21}})
    s_w2 = make_tu(1, {"WriteView": {"result": 24, "target": 23}})
    raw_waw = make_program([s0, s_v1, s_v2, s_w1, s_w2])
    with pytest.raises(SsaError) as waw_exc:
        apply_op_order(raw_waw, "mod::kernel", [0, 1, 2, 4, 3])
    assert "20" in str(waw_exc.value)


def test_illegal_reorder_across_control_barriers_raises_ssa_error() -> None:
    """Statements cannot move across Branch, For, PerCluster, Panic, or Return barriers."""
    s0 = make_dma(0, {"Fresh": {"result": 10}})
    s1 = make_dma(1, {"Fresh": {"result": 11}})
    s2 = {
        "kind": {
            "Branch": {
                "condition": 0,
                "then_branch": [],
                "else_branch": [],
                "tensor_phis": [],
                "scalar_phis": [],
            }
        },
        "metadata": None,
    }
    s3 = make_tu(10, {"Fresh": {"result": 12}})
    s4 = {"kind": {"Return": {"values": [12]}}, "metadata": None}
    raw = make_program([s0, s1, s2, s3, s4])

    # Independent ops before Branch CAN swap.
    ok = apply_op_order(raw, "mod::kernel", [1, 0, 2, 3, 4])
    assert ok["functions"]["mod::kernel"]["body"][:2] == [s1, s0]

    # Moving s1 across Branch raises SsaError naming the barrier.
    with pytest.raises(SsaError, match="Branch"):
        apply_op_order(raw, "mod::kernel", [0, 2, 1, 3, 4])

    # Moving s3 after Return raises SsaError naming the barrier.
    with pytest.raises(SsaError, match="Return"):
        apply_op_order(raw, "mod::kernel", [0, 1, 2, 4, 3])


def test_scalar_and_extended_tensor_op_hazards() -> None:
    """ScalarOp/SpmLoad/DmaGather/DmaScatter/BufferSelect/SpmWrite hazards are enforced."""
    s0 = {
        "kind": {"ScalarOp": {"result": 5, "value": {"Const": {"Int": {"I32": 4}}}}},
        "metadata": None,
    }
    s1 = {
        "kind": {
            "ScalarOp": {
                "result": 6,
                "value": {"BinaryOp": ["Add", {"Var": 5}, {"Const": {"Int": {"I32": 1}}}]},
            }
        },
        "metadata": None,
    }
    s2 = {
        "kind": {
            "TensorOp": {
                "DmaGather": {
                    "args": {"opaque": 1},
                    "table": 0,
                    "indices": 1,
                    "valid_length": 6,
                    "output": {"Fresh": {"result": 40}},
                }
            }
        },
        "metadata": None,
    }
    s3 = {
        "kind": {
            "TensorOp": {
                "DmaScatter": {
                    "args": {"opaque": 2},
                    "updates": 40,
                    "indices": 1,
                    "table": 0,
                    "result": 41,
                }
            }
        },
        "metadata": None,
    }
    s4 = make_dma(0, {"Fresh": {"result": 42}})
    raw = make_program([s0, s1, s2, s3, s4])

    # Scalar RAW 0 -> 1
    with pytest.raises(SsaError, match="5"):
        apply_op_order(raw, "mod::kernel", [1, 0, 2, 3, 4])

    # Scalar valid_length RAW 1 -> 2
    with pytest.raises(SsaError, match="6"):
        apply_op_order(raw, "mod::kernel", [0, 2, 1, 3, 4])

    # DmaScatter mutates table 0 in place, so later read of 0 (s4) cannot cross s3.
    with pytest.raises(SsaError, match="0"):
        apply_op_order(raw, "mod::kernel", [0, 1, 2, 4, 3])


def test_apply_loop_hints_nested_paths_metadata_and_validation() -> None:
    """apply_loop_hints rewrites For.loop_hint by path or metadata and rejects invalid hints."""
    inner_0 = {
        "kind": {
            "For": {
                "variable": 1,
                "variable_type": "U32",
                "loop_hint": {"Bound": {"max": 8}},
                "begin": 10,
                "end": 11,
                "inner": [],
                "loop_carried": [],
            }
        },
        "metadata": make_meta("inner_k_loop"),
    }
    inner_1 = {
        "kind": {
            "For": {
                "variable": 2,
                "variable_type": "U32",
                "loop_hint": None,
                "begin": 10,
                "end": 12,
                "inner": [],
                "loop_carried": [],
            }
        },
        "metadata": None,
    }
    outer = {
        "kind": {
            "For": {
                "variable": 0,
                "variable_type": "U32",
                "loop_hint": None,
                "begin": 10,
                "end": 13,
                "inner": [inner_0, inner_1],
                "loop_carried": [],
            }
        },
        "metadata": make_meta("outer_layer_loop"),
    }
    raw = make_program([outer])
    snapshot = copy.deepcopy(raw)

    updated = apply_loop_hints(
        raw,
        "mod::kernel",
        {
            "for_0": "Unroll",
            "inner_k_loop": None,
            "for_0/for_1": 32,
        },
    )

    assert raw == snapshot
    out_outer = updated["functions"]["mod::kernel"]["body"][0]["kind"]["For"]
    assert out_outer["loop_hint"] == "Unroll"
    assert out_outer["inner"][0]["kind"]["For"]["loop_hint"] is None
    assert out_outer["inner"][1]["kind"]["For"]["loop_hint"] == {"Bound": {"max": 32}}

    # Unknown path raises SsaError.
    with pytest.raises(SsaError, match="for_9"):
        apply_loop_hints(raw, "mod::kernel", {"for_9": "Unroll"})

    # Bound < 1 raises SsaError.
    with pytest.raises(SsaError):
        apply_loop_hints(raw, "mod::kernel", {"for_0": 0})
    with pytest.raises(SsaError):
        apply_loop_hints(raw, "mod::kernel", {"for_0": -3})

    # Unsupported hint string and bool raise SsaError.
    with pytest.raises(SsaError):
        apply_loop_hints(raw, "mod::kernel", {"for_0": "Pipeline"})
    with pytest.raises(SsaError):
        apply_loop_hints(raw, "mod::kernel", {"for_0": True})


def test_transform_visa_program_resolves_launch_fn_and_rejects_bad_permutation() -> None:
    """transform_visa_program resolves fn_name from launches[0][0] and applies both transforms."""
    s0 = make_dma(0, {"Fresh": {"result": 10}})
    s1 = make_dma(1, {"Fresh": {"result": 11}})
    s2 = {
        "kind": {
            "For": {
                "variable": 0,
                "variable_type": "U32",
                "loop_hint": None,
                "begin": 0,
                "end": 1,
                "inner": [],
                "loop_carried": [],
            }
        },
        "metadata": None,
    }
    raw = make_program([s0, s1, s2], fn_name="pkg::entry")
    snapshot = copy.deepcopy(raw)

    out = transform_visa_program(raw, op_order=[1, 0, 2], loop_hints={"for_0": 16})
    assert raw == snapshot
    body = out["functions"]["pkg::entry"]["body"]
    assert body[0] == s1 and body[1] == s0
    assert body[2]["kind"]["For"]["loop_hint"] == {"Bound": {"max": 16}}

    # Duplicate / out-of-range / wrong-length permutation raises SsaError.
    with pytest.raises(SsaError):
        transform_visa_program(raw, op_order=[0, 0, 2])
    with pytest.raises(SsaError):
        transform_visa_program(raw, op_order=[0, 1])
    with pytest.raises(SsaError):
        transform_visa_program(raw, op_order=[0, 1, 5])


def test_all_tensor_ops_alias_tiles_and_nested_branch_percluster_loops() -> None:
    """Covers remaining TensorOp variants, Alias tile scalar deps, and nested Branch/PerCluster."""
    tile = {"index": "D0", "start": 7, "len": 4, "target": {"class": "InSlice", "mapping": "D0"}}
    body = [
        {"kind": {"ScalarLoad": {"var": 7, "src": 0, "ty": "U32"}}, "metadata": None},
        {"kind": {"Alias": {"var": 50, "src": 0, "tiles": [tile]}}, "metadata": None},
        {
            "kind": {"TensorOp": {"StoTrf": {"args": {}, "input": 50, "result": 51}}},
            "metadata": None,
        },
        {
            "kind": {
                "TensorOp": {
                    "StoVrf": {"args": {}, "input": 1, "output": {"Fresh": {"result": 52}}}
                }
            },
            "metadata": None,
        },
        {
            "kind": {
                "TensorOp": {
                    "TensorDmaSramRedistribute": {
                        "args": {},
                        "input": 52,
                        "output": {"Fresh": {"result": 53}},
                    }
                }
            },
            "metadata": None,
        },
        {
            "kind": {
                "TensorOp": {
                    "TensorDmaDramChipShuffle": {"source_chips": [0], "input": 1, "result": 54}
                }
            },
            "metadata": None,
        },
        {
            "kind": {
                "TensorOp": {
                    "LowLevelReshape": {
                        "input_shape": make_shape(),
                        "output_shape": make_shape(),
                        "element_type": None,
                        "input": 54,
                        "result": 55,
                    }
                }
            },
            "metadata": None,
        },
        {
            "kind": {"TensorOp": {"LowLevelSlice": {"args": {}, "input": 55, "result": 56}}},
            "metadata": None,
        },
        {
            "kind": {
                "TensorOp": {"BufferSelect": {"candidates": [53, 56], "index": 7, "result": 57}}
            },
            "metadata": None,
        },
        {
            "kind": {
                "TensorOp": {
                    "SpmWrite": {
                        "shape": make_shape("Spm"),
                        "element_type": "U32",
                        "kind": {"Store": {"index": 7, "value": 7}},
                        "output": {"Fresh": {"result": 58}},
                    }
                }
            },
            "metadata": None,
        },
        {
            "kind": {"SpmLoad": {"var": 8, "src": 58, "index": 7, "ty": "U32"}},
            "metadata": None,
        },
        {
            "kind": {"TensorOp": {"Memset": {"args": {}, "output": {"Fresh": {"result": 59}}}}},
            "metadata": None,
        },
    ]
    raw = make_program(body)

    moved = apply_op_order(raw, "mod::kernel", [11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert moved["functions"]["mod::kernel"]["body"][0] == body[11]

    with pytest.raises(SsaError, match="7"):
        apply_op_order(raw, "mod::kernel", [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])

    with pytest.raises(SsaError, match="58"):
        apply_op_order(raw, "mod::kernel", [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 9, 11])

    def make_for(desc: str) -> dict[str, Any]:
        return {
            "kind": {
                "For": {
                    "variable": 0,
                    "variable_type": "U32",
                    "loop_hint": None,
                    "begin": 0,
                    "end": 1,
                    "inner": [],
                    "loop_carried": [],
                }
            },
            "metadata": make_meta(desc),
        }

    nested = make_program(
        [
            {
                "kind": {
                    "Branch": {
                        "condition": 0,
                        "then_branch": [make_for("dup_loop")],
                        "else_branch": [make_for("dup_loop")],
                        "tensor_phis": [],
                        "scalar_phis": [],
                    }
                },
                "metadata": None,
            },
            {"kind": {"PerCluster": {"inner": [make_for("cluster_loop")]}}, "metadata": None},
        ]
    )
    updated = apply_loop_hints(
        nested,
        "mod::kernel",
        {"branch_0/then/for_0": "Unroll", "branch_0/else/for_0": 4, "per_cluster_0/for_0": 8},
    )
    br = updated["functions"]["mod::kernel"]["body"][0]["kind"]["Branch"]
    pc = updated["functions"]["mod::kernel"]["body"][1]["kind"]["PerCluster"]
    assert br["then_branch"][0]["kind"]["For"]["loop_hint"] == "Unroll"
    assert br["else_branch"][0]["kind"]["For"]["loop_hint"] == {"Bound": {"max": 4}}
    assert pc["inner"][0]["kind"]["For"]["loop_hint"] == {"Bound": {"max": 8}}

    with pytest.raises(SsaError, match="dup_loop"):
        apply_loop_hints(nested, "mod::kernel", {"dup_loop": "Unroll"})
