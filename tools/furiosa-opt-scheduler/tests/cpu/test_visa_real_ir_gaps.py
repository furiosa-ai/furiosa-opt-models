"""Model-agnostic unit tests for real --dump-visa IR constructs and resident TRF/VRF inputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import pytest

from furiosa_opt_scheduler.api import SearchSpec, prove_interval_bounds, solve
from furiosa_opt_scheduler.ir.program import (
    Branch,
    ContractionShape,
    FetchTopology,
    Fold,
    OpRole,
    ShapeTemplate,
    Space,
    SsaError,
)
from furiosa_opt_scheduler.ir.visa import load_visa_json
from furiosa_opt_scheduler.ir.visa_mapping import (
    abstract_limits,
    contraction_shape_from_args,
    eval_scalar_expr,
    make_tensor_spec,
    parse_mapping,
    parse_mapping_shape,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.cpsat_constraints import make_solver
from furiosa_opt_scheduler.search.solver.cpsat_flow import SolveBudget
from furiosa_opt_scheduler.search.space.ops import populate_all
from furiosa_opt_scheduler.search.space.translayout import classify_fetch_topology, resolve


def sym(name: str, size: int) -> dict[str, Any]:
    return {"Symbol": {"symbol": name, "size": size}}


def pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"Pair": {"left": left, "right": right}}


def sharded_shape(region: str, in_slice: dict[str, Any], chips: int = 4) -> dict[str, Any]:
    return {
        "region": region,
        "mappings": {
            "Chip": sym("Chips", chips),
            "InSlice": in_slice,
        },
    }


def stmt(kind: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "metadata": None}


def test_scalar_from_tensor_and_scalar_expr_for_branch_tile() -> None:
    """ScalarFromTensor bounds dynamic For.extent, and ScalarExpr evaluates For/Branch/Tile."""
    consts = {5: 12, 6: 4}
    assert eval_scalar_expr(5, consts) == 12
    assert eval_scalar_expr({"Var": 5}, consts) == 12
    assert eval_scalar_expr({"Const": {"Int": {"U64": 7}}}, consts) == 7
    assert (
        eval_scalar_expr(
            {
                "BinaryOp": [
                    "Add",
                    {"Var": 6},
                    {
                        "BinaryOp": [
                            "Mul",
                            {"Const": {"Int": {"I32": 2}}},
                            {"Const": {"Int": {"I32": 3}}},
                        ]
                    },
                ]
            },
            consts,
        )
        == 10
    )
    assert (
        eval_scalar_expr(
            {"Cast": {"operand": {"Var": 5}, "from": "I32", "to": "U64"}},
            consts,
        )
        == 12
    )
    assert (
        eval_scalar_expr(
            {
                "Ternary": {
                    "cond": {"BinaryOp": ["Lt", {"Var": 6}, {"Var": 5}]},
                    "then_expr": {"Const": {"Int": {"U64": 9}}},
                    "else_expr": {"Const": {"Int": {"U64": 2}}},
                }
            },
            consts,
        )
        == 9
    )
    with pytest.raises(SsaError):
        eval_scalar_expr({"BinaryOp": ["UnknownOp", {"Var": 5}, {"Var": 6}]}, consts)

    base_sh = sharded_shape("Dram", pair(sym("TileAxis", 16), sym("Cols", 64)))
    tiled_sh = {
        "Padding": {
            "inner": {"Resize": {"inner": sym("TileAxis", 16), "resize": 1}},
            "padding": 16,
            "kind": "Zero",
        }
    }
    raw_prog = {
        "launches": [["kernel::dynamic_loop", {"chip": 4, "pe": 8}]],
        "functions": {
            "kernel::dynamic_loop": {
                "params": [
                    {"Tensor": {"var": 0, "shape": base_sh, "element_type": "Bfloat16"}},
                    {
                        "Tensor": {
                            "var": 1,
                            "shape": sharded_shape("Spm", {"Broadcast": {"size": 1}}),
                            "element_type": "Int32",
                        }
                    },
                ],
                "body": [
                    stmt({"ScalarFromTensor": {"var": 10, "tensor": 1, "limit": 6}}),
                    stmt(
                        {
                            "For": {
                                "variable": 11,
                                "variable_type": "U64",
                                "loop_hint": None,
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"Usize": 16}}},
                                "extent": {"Var": 10},
                                "inner": [
                                    stmt(
                                        {
                                            "Alias": {
                                                "var": 2,
                                                "src": 0,
                                                "tiles": [
                                                    {
                                                        "index": sym("TileAxis", 16),
                                                        "start": {"Var": 11},
                                                        "len": 1,
                                                        "target": {
                                                            "class": "InSlice",
                                                            "mapping": pair(
                                                                tiled_sh, sym("Cols", 64)
                                                            ),
                                                        },
                                                    }
                                                ],
                                            }
                                        }
                                    ),
                                    stmt(
                                        {
                                            "Branch": {
                                                "condition": {
                                                    "BinaryOp": [
                                                        "Eq",
                                                        {"Const": {"Int": {"I32": 2}}},
                                                        {"Const": {"Int": {"I32": 2}}},
                                                    ]
                                                },
                                                "then_branch": [],
                                                "else_branch": [],
                                                "phi_functions": [{"lhs": 3, "rhs1": 2, "rhs2": 2}],
                                            }
                                        }
                                    ),
                                ],
                                "phi_functions": [{"lhs": 4, "rhs1": 0, "rhs2": 3}],
                            }
                        }
                    ),
                    stmt({"Return": {"values": [4]}}),
                ],
            }
        },
    }
    prog = load_visa_json(raw_prog)
    assert prog.chips_hint == 4
    assert len(prog.nodes) == 1
    fold = prog.nodes[0]
    assert isinstance(fold, Fold)
    assert fold.count == 6
    assert fold.init == (0,) and fold.carry_in == (4,) and fold.carry_out == (3,)
    assert fold.outputs == (4,)
    assert len(fold.body) == 1 and isinstance(fold.body[0], Branch)
    br = fold.body[0]
    assert br.active_arm == 0
    assert br.outputs == (3,)
    assert prog.tensors[2].axes["TileAxis"] == 1
    assert prog.tensors[2].nbytes == 1 * 64 * 2


def test_dma_engine_type_attrs_stotrf_stovrf_and_write_view_unwrap() -> None:
    """Dma roles, extent/span_depth attrs, StoTrf/StoVrf fallbacks, and WriteView unwrap."""
    dm_sh = sharded_shape("Sram", pair(sym("M", 64), sym("K", 128)))
    trf_sh = sharded_shape("Trf", pair(sym("K", 128), sym("N", 64)))
    vrf_sh = sharded_shape("Vrf", sym("M", 64))

    raw_prog = {
        "launches": [["kernel::dma_and_resident", {"chip": 4, "pe": 8}]],
        "functions": {
            "kernel::dma_and_resident": {
                "params": [
                    {"Tensor": {"var": 0, "shape": dm_sh, "element_type": "Float8e4m3"}},
                    {"TensorMut": {"var": 1, "shape": dm_sh, "element_type": "Float8e4m3"}},
                ],
                "body": [
                    stmt({"AliasMut": {"var": {"TensorViewMutVar": 2}, "src": 1, "tiles": []}}),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": dm_sh,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "input": 0,
                                    "output": {
                                        "WriteView": {
                                            "result": 3,
                                            "target": {"TensorViewMutVar": {"TensorVar": 2}},
                                        }
                                    },
                                    "dma_engine_type": "Pdma",
                                    "extent": {
                                        "axis": sym("M", 64),
                                        "count": {"Const": {"Int": {"U64": 32}}},
                                    },
                                    "span_depth": {"Const": {"Int": {"U64": 2}}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "output_shape": dm_sh,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "input": 3,
                                    "output": {"Fresh": {"result": 4}},
                                    "dma_engine_type": "Tdma",
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "StoTrf": {
                                    "args": {
                                        "trf_shape": trf_sh,
                                        "trf_element_type": "Float8e4m3",
                                    },
                                    "inputs": [4],
                                    "extent": {"Const": {"Int": {"U64": 16}}},
                                    "result": 5,
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "StoVrf": {
                                    "args": {
                                        "vrf_shape": vrf_sh,
                                        "vrf_element_type": "Float32",
                                    },
                                    "inputs": [4],
                                    "result": 6,
                                }
                            }
                        }
                    ),
                    stmt({"Return": {"values": [5, 6]}}),
                ],
            }
        },
    }
    prog = load_visa_json(raw_prog)
    ops = prog.all_ops()
    assert len(ops) == 4
    pdma, tdma, stotrf, stovrf = ops
    assert pdma.role == OpRole.PCIE
    assert pdma.effectful is True
    assert pdma.attrs["write_target"] == 2
    assert pdma.attrs["extent"] == 32
    assert pdma.attrs["span_depth"] == 2
    assert tdma.role == OpRole.GATHER
    assert stotrf.inputs == (4,) and stotrf.outputs == (5,)
    assert stotrf.attrs["extent"] == 16
    assert prog.tensors[5].space == Space.TRF
    assert stovrf.inputs == (4,) and stovrf.outputs == (6,)
    assert prog.tensors[6].space == Space.VRF


def test_resize_clamping_and_chip_exclusion_in_nbytes_and_contraction_shape() -> None:
    """ResizeMapping clamps tiled symbols, and Chip-class symbols never inflate nbytes or groups."""
    resized = parse_mapping(
        {
            "Padding": {
                "inner": {"Resize": {"inner": sym("Layers", 43), "resize": 1}},
                "padding": 43,
                "kind": "Zero",
            }
        }
    )
    assert abstract_limits(resized) == {"Layers": 1}

    tiled_sh = parse_mapping_shape(
        sharded_shape(
            "Sram",
            pair(
                pair(
                    {
                        "Padding": {
                            "inner": {"Resize": {"inner": sym("Layers", 43), "resize": 1}},
                            "padding": 43,
                            "kind": "Zero",
                        }
                    },
                    sym("Rows", 64),
                ),
                sym("Hidden", 128),
            ),
            chips=4,
        )
    )
    spec = make_tensor_spec(0, "tiled_dm", tiled_sh, "bf16")
    assert spec.nbytes == 1 * 64 * 128 * 2

    # Contraction sharded across 4 chips must NOT leak Chips=4 into groups.
    in_sh = sharded_shape("Sram", pair(pair(sym("Experts", 8), sym("Rows", 64)), sym("K", 256)))
    trf_sh = sharded_shape("Trf", pair(pair(sym("Experts", 8), sym("K", 256)), sym("N", 512)))
    out_sh = sharded_shape("Sram", pair(pair(sym("Experts", 8), sym("Rows", 64)), sym("N", 512)))
    comp_sh = sharded_shape(
        "Sram", pair(pair(sym("Experts", 8), sym("Rows", 64)), pair(sym("K", 256), sym("N", 512)))
    )
    cs = contraction_shape_from_args(
        {
            "input_element_type": "Float8e4m3",
            "input_shape": in_sh,
            "trf_element_type": "Float8e4m3",
            "trf_shape": trf_sh,
            "computation_shape": comp_sh,
            "output_shape": out_sh,
        }
    )
    assert cs == ContractionShape(64, 256, 512, 8, fp8=True, fp4=False, fp32=False, sharded=True)


def test_resident_trf_vrf_contraction_solve_replay_and_interval_proof() -> None:
    """Space.TRF and Space.VRF contraction inputs bridge as Noop and prove TCB+IV end-to-end."""
    m = Machine(chips=4)
    trf_tpl = ShapeTemplate(Space.TRF, "e4m3", (("K", 256), ("N", 512)))
    vrf_tpl = ShapeTemplate(Space.VRF, "fp32", (("Rows", 64),))
    dm_tpl = ShapeTemplate(Space.DM, "e4m3", (("Rows", 64), ("K", 256)))

    assert classify_fetch_topology(trf_tpl, trf_tpl) == FetchTopology.NOOP
    assert classify_fetch_topology(vrf_tpl, vrf_tpl) == FetchTopology.NOOP
    assert classify_fetch_topology(trf_tpl, dm_tpl) == FetchTopology.INVALID
    assert classify_fetch_topology(vrf_tpl, dm_tpl) == FetchTopology.INVALID
    assert classify_fetch_topology(trf_tpl, vrf_tpl) == FetchTopology.INVALID
    opt_trf = resolve(trf_tpl, trf_tpl, m)
    opt_vrf = resolve(vrf_tpl, vrf_tpl, m)
    assert opt_trf is not None and opt_trf.total_us == 0.0 and opt_trf.steps == ()
    assert opt_vrf is not None and opt_vrf.total_us == 0.0 and opt_vrf.steps == ()

    in_sh = sharded_shape("Sram", pair(sym("Rows", 64), sym("K", 256)))
    trf_sh = sharded_shape("Trf", pair(sym("K", 256), sym("N", 512)))
    vrf_sh = sharded_shape("Vrf", sym("Rows", 64))
    out_sh = sharded_shape("Sram", pair(sym("Rows", 64), sym("N", 512)))
    comp_sh = sharded_shape("Sram", pair(pair(sym("Rows", 64), sym("K", 256)), sym("N", 512)))

    raw_prog = {
        "launches": [["kernel::resident_tu", {"chip": 4, "pe": 8}]],
        "functions": {
            "kernel::resident_tu": {
                "params": [
                    {"Tensor": {"var": 0, "shape": in_sh, "element_type": "Float8e4m3"}},
                    {"Tensor": {"var": 1, "shape": vrf_sh, "element_type": "Float32"}},
                    {"Tensor": {"var": 2, "shape": trf_sh, "element_type": "Float8e4m3"}},
                ],
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "sram_input_shape": in_sh,
                                        "sram_input_element_type": "Float8e4m3",
                                        "output_shape": out_sh,
                                        "output_element_type": "Bfloat16",
                                        "contraction_args": {
                                            "input_element_type": "Float8e4m3",
                                            "input_shape": in_sh,
                                            "trf_element_type": "Float8e4m3",
                                            "trf_shape": trf_sh,
                                            "computation_shape": comp_sh,
                                            "output_shape": out_sh,
                                        },
                                        "ve_args": {"present": True},
                                    },
                                    "inputs": {
                                        "sram_input": 0,
                                        "interleaved_input": None,
                                        "vrf_inputs": [1],
                                        "trf_input": 2,
                                    },
                                    "output": {"Fresh": {"result": 3}},
                                }
                            }
                        }
                    ),
                    stmt({"Return": {"values": [3]}}),
                ],
            }
        },
    }
    prog = load_visa_json(raw_prog)
    op = prog.all_ops()[0]
    assert op.inputs == (0, 1, 2)
    assert op.shape == ContractionShape(
        64, 256, 512, 1, fp8=True, fp4=False, fp32=False, sharded=True
    )

    pack = populate_all(prog, m, chips=4)
    cands = pack.pruned[op.name]
    assert cands
    assert all(c.in_cuts[1].space == Space.VRF and c.in_cuts[2].space == Space.TRF for c in cands)

    sol = solve(prog, SearchSpec(machine=m, chips=4))
    assert sol.verdict.verified is True
    verdict = verify_certificate(prog, sol.certificate, pack.pruned, m, raw_domains=pack.raw)
    assert verdict.verified is True

    replay = replay_program_primal(
        prog, sol.chosen, pack.pruned, m, op_order=sol.certificate.op_order
    )
    assert not replay.errors and replay.timeline is not None

    iv = prove_interval_bounds(prog, sol, m)
    assert iv.verified is True
    assert iv.l_phys_us <= sol.upper_bound_us <= iv.u_phys_us


def test_internal_stotrf_stovrf_to_tu_pipeline_solves_and_proves() -> None:
    """Internal StoTrf and StoVrf producers feeding a Tu contraction solve with TCB+IV."""
    m = Machine(chips=4)
    dm_a = sharded_shape("Sram", pair(sym("Rows", 64), sym("K", 256)))
    dm_w = sharded_shape("Sram", pair(sym("K", 256), sym("N", 512)))
    dm_s = sharded_shape("Sram", sym("Rows", 64))
    trf_w = sharded_shape("Trf", pair(sym("K", 256), sym("N", 512)))
    vrf_s = sharded_shape("Vrf", sym("Rows", 64))
    out_sh = sharded_shape("Sram", pair(sym("Rows", 64), sym("N", 512)))
    comp_sh = sharded_shape("Sram", pair(pair(sym("Rows", 64), sym("K", 256)), sym("N", 512)))

    raw_prog = {
        "launches": [["kernel::resident_pipe", {"chip": 4, "pe": 8}]],
        "functions": {
            "kernel::resident_pipe": {
                "params": [
                    {"Tensor": {"var": 0, "shape": dm_a, "element_type": "Float8e4m3"}},
                    {"Tensor": {"var": 1, "shape": dm_w, "element_type": "Float8e4m3"}},
                    {"Tensor": {"var": 2, "shape": dm_s, "element_type": "Float32"}},
                ],
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "StoTrf": {
                                    "args": {
                                        "trf_shape": trf_w,
                                        "trf_element_type": "Float8e4m3",
                                    },
                                    "inputs": [1],
                                    "result": 3,
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "StoVrf": {
                                    "args": {
                                        "vrf_shape": vrf_s,
                                        "vrf_element_type": "Float32",
                                    },
                                    "input": 2,
                                    "result": 4,
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "sram_input_shape": dm_a,
                                        "sram_input_element_type": "Float8e4m3",
                                        "output_shape": out_sh,
                                        "output_element_type": "Bfloat16",
                                        "contraction_args": {
                                            "input_element_type": "Float8e4m3",
                                            "input_shape": dm_a,
                                            "trf_element_type": "Float8e4m3",
                                            "trf_shape": trf_w,
                                            "computation_shape": comp_sh,
                                            "output_shape": out_sh,
                                        },
                                        "ve_args": {"present": True},
                                    },
                                    "inputs": {
                                        "sram_input": 0,
                                        "interleaved_input": None,
                                        "vrf_inputs": [4],
                                        "trf_input": 3,
                                    },
                                    "output": {"Fresh": {"result": 5}},
                                }
                            }
                        }
                    ),
                    stmt({"Return": {"values": [5]}}),
                ],
            }
        },
    }
    prog = load_visa_json(raw_prog)
    sol = solve(prog, SearchSpec(machine=m, chips=4))
    assert sol.verdict.verified is True
    iv = prove_interval_bounds(prog, sol, m)
    assert iv.verified is True


def test_unit_extent_stride_does_not_leak_symbol_into_axes_or_groups() -> None:
    """StrideMapping with mapping_size <= 1 never leaks its inner symbol into nbytes or groups."""
    unit_eq = parse_mapping({"Stride": {"inner": sym("D", 4096), "stride": 4096}})
    unit_gt = parse_mapping({"Stride": {"inner": sym("Qr", 64), "stride": 40}})
    non_unit = parse_mapping({"Stride": {"inner": sym("M", 512), "stride": 8}})
    assert abstract_limits(unit_eq) == {}
    assert abstract_limits(unit_gt) == {}
    assert abstract_limits(non_unit) == {"M": 512}

    part = pair(
        {"Modulo": {"inner": sym("R", 1024), "modulo": 256}},
        {"Stride": {"inner": sym("D", 4096), "stride": 4096}},
    )
    clust = {"Stride": {"inner": sym("R", 1024), "stride": 256}}
    in_sh = {
        "region": "Sram",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": clust,
            "Partitioning": part,
            "InSlice": pair(
                pair({"Stride": {"inner": sym("D", 4096), "stride": 32}}, sym("Terms", 5)),
                {
                    "Stride": {
                        "inner": {"Modulo": {"inner": sym("D", 4096), "modulo": 32}},
                        "stride": 16,
                    }
                },
            ),
            "Access": {"Modulo": {"inner": sym("D", 4096), "modulo": 16}},
        },
    }
    trf_sh = {
        "region": "Trf",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": clust,
            "Partitioning": part,
            "TrfMacRows": sym("G", 64),
            "InSlice": {"Padding": {"inner": sym("Terms", 5), "padding": 16, "kind": "Zero"}},
        },
    }
    out_sh = {
        "region": "Sram",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": clust,
            "Partitioning": part,
            "InSlice": pair(
                pair({"Stride": {"inner": sym("D", 4096), "stride": 32}}, sym("G", 64)),
                {
                    "Stride": {
                        "inner": {"Modulo": {"inner": sym("D", 4096), "modulo": 32}},
                        "stride": 8,
                    }
                },
            ),
            "Access": {"Modulo": {"inner": sym("D", 4096), "modulo": 8}},
        },
    }
    comp_sh = {"region": "Sram", "mappings": {"Chip": sym("Chips", 4)}}
    spec = make_tensor_spec(0, "unit_stride_trf", parse_mapping_shape(trf_sh), "bf16")
    assert spec.nbytes == 1024 * 64 * 5 * 2
    cs = contraction_shape_from_args(
        {
            "input_element_type": "Bfloat16",
            "input_shape": in_sh,
            "trf_element_type": "Bfloat16",
            "trf_shape": trf_sh,
            "computation_shape": comp_sh,
            "output_shape": out_sh,
        }
    )
    assert cs == ContractionShape(4096, 5, 64, 1, fp8=False, fp4=False, fp32=False, sharded=True)


def test_spatial_cluster_partitioning_excluded_from_groups_and_split_axes_recovered() -> None:
    """Spatial Cluster/Partitioning axes never inflate groups; split axes keep exact extents."""
    clust = {"Stride": {"inner": sym("Grp", 16), "stride": 8}}
    part = pair({"Modulo": {"inner": sym("Grp", 16), "modulo": 8}}, sym("D_o", 32))
    in_sh = {
        "region": "Sram",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": clust,
            "Partitioning": part,
            "InSlice": pair(sym("Tr", 64), {"Stride": {"inner": sym("D_i", 128), "stride": 16}}),
            "Access": {"Modulo": {"inner": sym("D_i", 128), "modulo": 16}},
        },
    }
    trf_sh = {
        "region": "Trf",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": clust,
            "Partitioning": part,
            "TrfMacRows": {"Modulo": {"inner": sym("Out", 512), "modulo": 8}},
            "InSlice": pair({"Stride": {"inner": sym("Out", 512), "stride": 8}}, sym("D_i", 128)),
        },
    }
    out_sh = {
        "region": "Sram",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": clust,
            "Partitioning": part,
            "InSlice": pair(sym("Tr", 64), {"Stride": {"inner": sym("Out", 512), "stride": 8}}),
            "Access": {"Modulo": {"inner": sym("Out", 512), "modulo": 8}},
        },
    }
    comp_sh = {"region": "Sram", "mappings": {"Chip": sym("Chips", 4)}}
    cs = contraction_shape_from_args(
        {
            "input_element_type": "Bfloat16",
            "input_shape": in_sh,
            "trf_element_type": "Bfloat16",
            "trf_shape": trf_sh,
            "computation_shape": comp_sh,
            "output_shape": out_sh,
        }
    )
    assert cs == ContractionShape(64, 128, 512, 1, fp8=False, fp4=False, fp32=False, sharded=True)

    split_in = sharded_shape("Sram", sym("D", 4096))
    split_trf = sharded_shape(
        "Trf", pair(sym("Out", 64), {"Modulo": {"inner": sym("D", 4096), "modulo": 4}})
    )
    split_out = sharded_shape(
        "Sram", pair({"Stride": {"inner": sym("D", 4096), "stride": 4}}, sym("Out", 64))
    )
    split_comp = sharded_shape("Sram", pair(sym("D", 4096), sym("Out", 64)))
    cs_split = contraction_shape_from_args(
        {
            "input_element_type": "Bfloat16",
            "input_shape": split_in,
            "trf_element_type": "Bfloat16",
            "trf_shape": split_trf,
            "computation_shape": split_comp,
            "output_shape": split_out,
        }
    )
    assert cs_split == ContractionShape(
        1024, 4, 64, 1, fp8=False, fp4=False, fp32=False, sharded=True
    )


def test_cpsat_solver_parameters_and_multi_op_primal_are_deterministic() -> None:
    """Deterministic CP-SAT settings yield bit-exact L, U, and choices across PYTHONHASHSEED."""
    slv_sched = make_solver(0.75, SolveBudget().workers, interleave=True)
    assert slv_sched.parameters.interleave_search is True
    assert slv_sched.parameters.num_search_workers == 4
    assert slv_sched.parameters.random_seed == 42
    assert slv_sched.parameters.max_deterministic_time >= 2.5

    slv_flow = make_solver(0.75, 1)
    assert slv_flow.parameters.num_search_workers == 1
    assert slv_flow.parameters.random_seed == 42
    assert slv_flow.parameters.max_deterministic_time >= 1.0

    probe = (
        "import json; from furiosa_opt_scheduler import api; "
        "from furiosa_opt_scheduler.ir.program import ("
        "ContractionShape, FrozenMapping, Op, OpRole, Program, Space, TensorSpec); "
        "from furiosa_opt_scheduler.machine.spec import Machine; "
        "m = Machine(chips=4); "
        "ts = {i: TensorSpec(i, f't{i}', Space.HBM if i in (0, 2, 4) else Space.DM, 'bf16', "
        "FrozenMapping({'M': 128, 'K': 256}), 128 * 256 * 2) for i in range(6)}; "
        "ops = ("
        "Op('p0', 'mm', OpRole.PROJ, (0, 2), (1,), False, ContractionShape(128, 256, 256, 1)), "
        "Op('v0', 've', OpRole.ACT, (1,), (3,), False, None), "
        "Op('p1', 'mm', OpRole.PROJ, (3, 4), (5,), False, ContractionShape(128, 256, 256, 1))); "
        "p = Program('det_probe', (0, 2, 4), (5,), ops, FrozenMapping(ts), chips_hint=4); "
        "s = api.solve(p, api.SearchSpec(machine=m, chips=4)); "
        "print(json.dumps([repr(s.lower_bound_us), repr(s.upper_bound_us), "
        "dict(s.chosen), list(s.certificate.op_order or ())]))"
    )
    results = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
        results.append(json.loads(out.strip().splitlines()[-1]))
    assert results[0] == results[1]
