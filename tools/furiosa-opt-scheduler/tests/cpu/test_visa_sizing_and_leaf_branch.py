"""Unit and furiosa-opt-core roundtrip tests for vISA sizing bounds and leaf-local BranchStmt."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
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
from furiosa_opt_scheduler.ir.visa import load_visa_json
from furiosa_opt_scheduler.ir.visa_mapping import (
    effective_sym_extents,
    make_tensor_spec,
    parse_mapping_shape,
)
from furiosa_opt_scheduler.ir.visa_ops import DM_MAX_CHIP_BYTES, clamped_dm_nbytes
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.emit import emit_multicell_schedule
from furiosa_opt_scheduler.search.codegen.leaf_branch import build_multicell_schedule
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BranchStmt,
    ForStmt,
    RunStmt,
    emit_rust_via_core_cli,
    parse_schedule_json,
)
from furiosa_opt_scheduler.search.solver.multicell import (
    HardwareConstraint,
    prove_multicell_optimal,
)
from furiosa_opt_scheduler.search.solver.multicell_branch import branch_constraint
from furiosa_opt_scheduler.search.space.cuts import Step, make_candidate
from furiosa_opt_scheduler.search.space.ops import populate_all


def sym(name: str, size: int) -> dict[str, Any]:
    return {"Symbol": {"symbol": name, "size": size}}


def pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"Pair": {"left": left, "right": right}}


def bcast(size: int) -> dict[str, Any]:
    return {"Broadcast": {"size": size}}


def stmt(kind: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "metadata": None}


def step_cell(name: str, rows: int, h: int = 4096, inter: int = 2048, *, chips: int = 4) -> Program:
    up_sh = ContractionShape(rows, h, inter, fp8=True)
    ts = {
        0: TensorSpec(
            0, "x", Space.DM, "bf16", FrozenMapping({"Rows": rows, "K": h}), rows * h * 2
        ),
        1: TensorSpec(
            1, "x_norm", Space.DM, "bf16", FrozenMapping({"Rows": rows, "K": h}), rows * h * 2
        ),
        2: TensorSpec(
            2,
            "w_up",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": h, "N": inter}),
            h * inter,
            weight_bytes=h * inter,
            fp8=True,
        ),
        3: TensorSpec(
            3,
            "h_up",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": inter}),
            rows * inter * 2,
            contraction=up_sh,
        ),
        4: TensorSpec(
            4, "y", Space.DM, "bf16", FrozenMapping({"Rows": rows, "N": inter}), rows * inter * 2
        ),
    }
    ops = (
        Op("blk.norm", "norm", OpRole.NORM, (0,), (1,)),
        Op("blk.up_proj", "proj", OpRole.PROJ, (1, 2), (3,), shape=up_sh),
        Op("blk.post_act", "act", OpRole.ACT, (3,), (4,)),
    )
    return Program(name, (0, 2), (4,), ops, FrozenMapping(ts), chips_hint=chips)


def find_core_cli() -> str | None:
    cand = (
        os.environ.get("FURIOSA_OPT_CORE_BIN")
        or shutil.which("furiosa-opt-core")
        or "/root/ys/targets/furiosa-opt-core/release/furiosa-opt-core"
    )
    return cand if Path(cand).is_file() else None


def test_padding_truncation_class_cap_and_alias_tile_bounds() -> None:
    """Padding truncation, non-Chip class_sizes cap, live DM clamp, and Alias tiles bound bytes."""
    trunc_sh = parse_mapping_shape(
        {
            "region": "Sram",
            "mappings": {
                "Chip": sym("Chips", 4),
                "Cluster": {"Stride": {"inner": sym("R", 1024), "stride": 512}},
                "Partitioning": {"Padding": {"inner": bcast(1), "padding": 256, "kind": "Zero"}},
                "InSlice": bcast(1),
                "Access": {"Padding": {"inner": sym("V", 129280), "padding": 8, "kind": "Zero"}},
            },
        }
    )
    assert effective_sym_extents(trunc_sh.mappings["Access"]) == {"V": 8}
    assert make_tensor_spec(0, "trunc", trunc_sh, "bf16").nbytes == 2 * 8 * 2

    env_sh = parse_mapping_shape(
        {
            "region": "Dram",
            "mappings": {
                "Chip": sym("Chips", 4),
                "InSlice": pair(
                    {
                        "Padding": {
                            "inner": {"Resize": {"inner": sym("Ly", 43), "resize": 1}},
                            "padding": 43,
                            "kind": "Zero",
                        }
                    },
                    pair(sym("Tr", 64), sym("D", 4096)),
                ),
            },
        }
    )
    assert make_tensor_spec(1, "env", env_sh, "bf16").nbytes == 64 * 4096 * 2

    pair_pad = parse_mapping_shape(
        {
            "region": "Dram",
            "mappings": {
                "Chip": sym("Chips", 4),
                "InSlice": pair(
                    {
                        "Padding": {
                            "inner": pair(
                                pair(sym("Cr", 2), sym("Xr", 2048)),
                                {"Stride": {"inner": sym("Rq", 80), "stride": 16}},
                            ),
                            "padding": 52,
                            "kind": "Zero",
                        }
                    },
                    {"Modulo": {"inner": sym("Rq", 80), "modulo": 16}},
                ),
            },
        }
    )
    assert make_tensor_spec(2, "pair_pad", pair_pad, "bf16").nbytes == 832 * 2

    padded_dm = parse_mapping_shape(
        {
            "region": "Sram",
            "mappings": {
                "Chip": sym("Chips", 4),
                "Cluster": sym("Cr", 2),
                "Partitioning": pair(sym("Xr", 2048), sym("Do", 32)),
                "InSlice": pair(
                    {
                        "Padding": {
                            "inner": {"Resize": {"inner": sym("K6", 6), "resize": 1}},
                            "padding": 6,
                            "kind": "Zero",
                        }
                    },
                    pair(sym("Rq", 80), sym("Di", 128)),
                ),
            },
        }
    )
    assert clamped_dm_nbytes(padded_dm, "bf16") == 2 * 256 * (80 * 128 * 2)
    assert clamped_dm_nbytes(padded_dm, "bf16") <= DM_MAX_CHIP_BYTES

    s_big = {
        "region": "Dram",
        "mappings": {"Chip": bcast(1), "InSlice": pair(sym("Rows", 1024), sym("Cols", 512))},
    }
    s_dm_big = {
        "region": "Sram",
        "mappings": {
            "Chip": bcast(1),
            "Cluster": bcast(2),
            "Partitioning": bcast(64),
            "InSlice": pair(sym("Rows", 1024), sym("Cols", 512)),
        },
    }
    raw = {
        "functions": {
            "alias_dma": {
                "params": [
                    {"Tensor": {"decl": {"var": 0, "shape": s_big, "element_type": "Bfloat16"}}}
                ],
                "constants": {"0": {"Int": {"I64": 0}}},
                "body": [
                    stmt(
                        {
                            "Alias": {
                                "var": 1,
                                "src": 0,
                                "tiles": [
                                    {
                                        "index": sym("Rows", 1024),
                                        "start": {"Var": 0},
                                        "len": 64,
                                        "target": {
                                            "class": "InSlice",
                                            "mapping": pair(
                                                {
                                                    "Resize": {
                                                        "inner": sym("Rows", 1024),
                                                        "resize": 64,
                                                    }
                                                },
                                                sym("Cols", 512),
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_shape": s_big,
                                        "output_shape": s_dm_big,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 1,
                                    "output": {"Fresh": {"result": 2}},
                                }
                            }
                        }
                    ),
                    stmt({"Return": {"values": [2]}}),
                ],
            }
        },
        "launches": [["alias_dma", {"chip": 1}]],
    }
    prog = load_visa_json(raw)
    assert prog.all_ops()[0].attrs["transfer_nbytes"] == 64 * 512 * 2


def test_multicell_four_cell_leaf_branch_gate_and_core_cli_roundtrip() -> None:
    """Four-cell crossover gates on drain penalty and emits a leaf-local BranchStmt without dup."""
    m = Machine(chips=4)
    cells = [
        step_cell("c16", 16),
        step_cell("c1664", 1664),
        step_cell("c1792", 1792),
        step_cell("c2048", 2048),
    ]
    doms = [populate_all(c, m, chips=4).pruned for c in cells]

    # Drain penalty exceeding gain rejects the branch and keeps a single-function schedule.
    gated = prove_multicell_optimal(
        cells, doms, m, max_plans=32, max_expansions=64, max_regimes=2, branch_drain_us=1000.0
    )
    assert gated.verified and len(gated.regimes) == 1 and gated.branch is None
    single_spec = build_multicell_schedule(cells[-1], gated, doms[-1], chips=4)
    assert not any(isinstance(s, BranchStmt) for s in single_spec.stmts)
    assert not any(p.name == "live_rows" for p in single_spec.params)

    one = prove_multicell_optimal(cells, doms, m, max_plans=32, max_expansions=64, max_regimes=1)
    two = prove_multicell_optimal(cells, doms, m, max_plans=32, max_expansions=64, max_regimes=2)
    assert two.verified and two.branch is not None
    br = two.branch
    assert len(two.regimes) == 2
    assert br.cond == f"live_rows <= {br.threshold_rows}"
    assert br.diff_ops and "blk.post_act" not in br.diff_ops
    assert br.evidence.constraint in (
        HardwareConstraint.SRAM,
        HardwareConstraint.TRF,
        HardwareConstraint.PCIE,
        HardwareConstraint.COLLECT_FLIT,
    )
    assert br.evidence.net_gain_us > 0.0
    assert br.evidence.drain_penalty_us == pytest.approx(m.branch_exit_drain_us)
    assert one.weighted_ub_us - (
        br.evidence.two_regime_ub_us + br.evidence.drain_penalty_us
    ) == pytest.approx(br.evidence.net_gain_us)
    assert two.weighted_ub_us < one.weighted_ub_us

    raw_json = emit_multicell_schedule(cells[-1], two, doms[-1], low_domains=doms[0], chips=4)
    spec = parse_schedule_json(raw_json)
    branches = [s for s in spec.stmts if isinstance(s, BranchStmt)]
    assert len(branches) == 1
    assert branches[0].cond == br.cond
    assert any(p.name == "live_rows" and p.ty == "usize" for p in spec.params)
    top_runs = [s.path for s in spec.stmts if isinstance(s, RunStmt)]
    assert top_runs.count("blk.post_act") == 1
    assert not any(
        isinstance(s, RunStmt) and s.path == "blk.post_act" for s in branches[0].then_body
    )
    assert not any(
        isinstance(s, RunStmt) and s.path == "blk.post_act" for s in branches[0].else_body
    )

    if (core_cli := find_core_cli()) is not None:
        rs = emit_rust_via_core_cli(spec, core_cli=core_cli)
        assert rs.startswith("// @generated by furiosa-opt-core")
        assert f"if live_rows <= {br.threshold_rows} {{" in rs
        assert "} else {" in rs
        assert rs.count("model.blk.post_act.forward(") == 1
        assert rs.count("model.blk.up_proj.forward(") == 2

    # Folded program preserves a single outer loop around the leaf-local BranchStmt.
    base = cells[-1]
    folded = Program(
        "folded_step",
        base.inputs,
        base.outputs,
        (Fold("layers", "l", 4, (0,), (0,), (4,), (4,), base.nodes),),
        base.tensors,
        chips_hint=4,
    )
    for cur in (
        build_multicell_schedule(folded, two, doms[-1], low_domains=doms[0], chips=4),
        build_multicell_schedule(folded, two, doms[-1], chips=4),
    ):
        loops = [s for s in cur.stmts if isinstance(s, ForStmt)]
        assert len(loops) == 1 and loops[0].bound == "4"
        inner_br = [s for s in loops[0].body if isinstance(s, BranchStmt)]
        assert len(inner_br) == 1 and inner_br[0].cond == br.cond


def test_branch_constraint_classifies_collect_flit_pcie_and_sram() -> None:
    """branch_constraint maps differing leaf physics to collect-flit, PCIe, and SRAM."""
    m = Machine(chips=4)
    op = Op("comm.ar", "allreduce", OpRole.PCIE, (0,), (1,))
    dm_t = ShapeTemplate(Space.DM)
    c_small = make_candidate(
        "ar_1hop",
        op,
        (dm_t,),
        (dm_t,),
        (Step("ar", Engine.COLLECTIVE, 4.0, (), (0,), 32768),),
        topo="1hop",
    )
    c_ring = make_candidate(
        "ar_ring",
        op,
        (dm_t,),
        (dm_t,),
        (Step("ar", Engine.COLLECTIVE, 40.0, (), (0,), 4_000_000),),
        topo="ring",
    )
    c_pcie_lo = make_candidate(
        "pcie_a",
        op,
        (dm_t,),
        (dm_t,),
        (Step("p", Engine.COLLECTIVE, 30.0, (), (0,), 2_000_000),),
        topo="ring",
    )
    c_pcie_hi = make_candidate(
        "pcie_b",
        op,
        (dm_t,),
        (dm_t,),
        (Step("p", Engine.COLLECTIVE, 60.0, (), (0,), 8_000_000),),
        topo="ring",
    )
    assert (
        branch_constraint(
            ("comm.ar",),
            {"comm.ar": (c_small,)},
            {"comm.ar": (c_ring,)},
            {"comm.ar": "ar_1hop"},
            {"comm.ar": "ar_ring"},
            m,
            single_infeasible=False,
        )
        == HardwareConstraint.COLLECT_FLIT
    )
    assert (
        branch_constraint(
            ("comm.ar",),
            {"comm.ar": (c_pcie_lo,)},
            {"comm.ar": (c_pcie_hi,)},
            {"comm.ar": "pcie_a"},
            {"comm.ar": "pcie_b"},
            m,
            single_infeasible=False,
        )
        == HardwareConstraint.PCIE
    )
    assert (
        branch_constraint(
            ("comm.ar",),
            {"comm.ar": (c_small,)},
            {"comm.ar": (c_ring,)},
            {"comm.ar": "ar_1hop"},
            {"comm.ar": "ar_ring"},
            m,
            single_infeasible=True,
        )
        == HardwareConstraint.SRAM
    )
