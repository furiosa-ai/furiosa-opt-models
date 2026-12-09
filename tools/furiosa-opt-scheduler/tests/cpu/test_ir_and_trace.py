"""Unit tests for FrozenMapping, StrEnum, vISA/SSA, RLIR audit (S1/S4/B10/B12), trace (B9)."""

from __future__ import annotations

from pathlib import Path

import pytest

from furiosa_opt_scheduler.ir.program import (
    Branch,
    ContractionShape,
    Fold,
    FrozenMapping,
    OpRole,
    Space,
)
from furiosa_opt_scheduler.ir.rlir import (
    audit_rlir,
    load_rlir,
    resolve_trip_weights,
    rlir_to_program,
)
from furiosa_opt_scheduler.ir.ssa import infer_contraction_shape
from furiosa_opt_scheduler.ir.trace import load_trace
from furiosa_opt_scheduler.ir.visa import dump_ssa_json, load_program, load_ssa_json
from furiosa_opt_scheduler.machine.spec import Machine

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_frozen_mapping_raises_type_error_on_mutation() -> None:
    fm = FrozenMapping({"a": 1, "b": 2})
    assert fm["a"] == 1
    assert len(fm) == 2
    with pytest.raises(TypeError):
        fm["a"] = 3  # type: ignore[index]
    assert str(Space.DM) == "DM"


def test_visa_fixtures_and_ssa_round_trip() -> None:
    """Both real vISA fixtures preserve metadata, hierarchy, and lossless SSA round-trip."""
    mm = load_program(FIXTURES / "matmul_4096.visa.json")
    assert mm.source_kind == "visa"
    assert mm.chips_hint == 1
    mm_proj = [op for op in mm.all_ops() if op.role == OpRole.PROJ]
    assert len(mm_proj) == 1
    assert mm_proj[0].shape is not None
    assert (mm_proj[0].shape.m, mm_proj[0].shape.k, mm_proj[0].shape.n) == (4096, 4096, 4096)

    mm_reloaded = load_ssa_json(dump_ssa_json(mm))
    assert mm_reloaded.name == mm.name
    assert mm_reloaded.chips_hint == mm.chips_hint == 1
    assert mm_reloaded.nodes == mm.nodes

    lb = load_program(FIXTURES / "loop_branch_kernel.visa.json")
    assert lb.source_kind == "visa"
    assert lb.chips_hint == 4
    assert lb.has_hierarchy()
    assert lb.contains_branch()
    assert any(isinstance(n, Fold) for n in lb.nodes)
    assert any(isinstance(n, Branch) for n in lb.nodes)
    lb_proj = [op for op in lb.all_ops() if op.role == OpRole.PROJ]
    assert len(lb_proj) == 1
    assert lb_proj[0].shape == ContractionShape(64, 512, 256, 1, False, False, False, False)
    assert any(
        op.effectful and op.attrs.get("output_binding") == "write_view" for op in lb.all_ops()
    )

    lb_reloaded = load_ssa_json(dump_ssa_json(lb))
    assert lb_reloaded.name == lb.name
    assert lb_reloaded.chips_hint == lb.chips_hint == 4
    assert lb_reloaded.has_hierarchy()
    assert lb_reloaded.contains_branch()
    assert lb_reloaded.nodes == lb.nodes


def test_contraction_shape_prefers_explicit_metadata_over_axis_inference() -> None:
    """Explicit attrs or shape metadata takes precedence over positional axis inference."""
    doc = {
        "schema": "seq-ssa/1",
        "name": "meta_priority",
        "chips_hint": 2,
        "inputs": [{"id": 0, "name": "x"}, {"id": 1, "name": "w"}],
        "outputs": [2],
        "tensor_specs": {
            "0": {"space": "DM", "dtype": "bf16", "axes": {"Rows": 8, "Hidden": 16}, "bytes": 256},
            "1": {
                "space": "TRF",
                "dtype": "bf16",
                "axes": {"Hidden": 16, "Out": 32},
                "bytes": 1024,
            },
            "2": {"space": "DM", "dtype": "bf16", "axes": {"Rows": 8, "Out": 32}, "bytes": 512},
        },
        "nodes": [
            {
                "kind": "op",
                "op": "tu",
                "module_path": "p.tu_0",
                "role": "proj",
                "inputs": [0, 1],
                "outputs": [2],
                "attrs": {"contraction": {"m": 64, "k": 512, "n": 256, "sharded": False}},
            }
        ],
    }
    prog = load_ssa_json(doc)
    assert prog.chips_hint == 2
    op = prog.all_ops()[0]
    assert op.shape == ContractionShape(64, 512, 256, 1, False, False, False, False)
    direct = infer_contraction_shape(OpRole.PROJ, (0, 1), (2,), prog.tensors, op.attrs)
    assert direct == ContractionShape(64, 512, 256, 1, False, False, False, False)


def test_rlir_bcast1_s1_only_on_dram_to_sram_factor_ge_16() -> None:
    raw = {
        "schema": "rlir-structure/v2",
        "commands": [
            {
                "path": "root/0",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 10000,
                "source": ["mod.rs:10"],
                "detail": "SwitchConfig::CustomBroadcast anonymbroadcast=32",
            },
            {
                "path": "root/1",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 20000,
                "source": ["mod.rs:20"],
                "detail": "DmaCommand: sram -> dram anonymbroadcast=32",
            },
            {
                "path": "root/2",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 15000,
                "source": ["mod.rs:30"],
                "detail": "DmaCommand: dram -> sram anonymbroadcast(7)_1=2:0",
            },
            {
                "path": "root/3",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 30000,
                "source": ["mod.rs:40"],
                "detail": "DmaCommand: dram -> sram anonymbroadcast=16",
            },
        ],
    }
    aud = audit_rlir(load_rlir(raw), Machine())
    # Strictly only root/3 is a dram->sram DmaCommand with factor >= 16!
    assert len(aud.bcast1_candidates) == 1
    assert aud.bcast1_candidates[0].path == "root/3"
    assert aud.bcast1_candidates[0].source == "mod.rs:40"
    assert aud.bcast1_candidates[0].us == pytest.approx(30.0)


def test_rlir_symbolic_trip_counts_no_dead_arm_inflation_s4_b12() -> None:
    raw = {
        "schema": "rlir-structure/v2",
        "commands": [
            {
                "path": "root/10/then/0",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 5000,
                "source": ["grouped/gate_up.rs:62"],
                "detail": "TuExec operation_unit: Some(Op) trips=10",
            },
            {
                "path": "root/10/else/0",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 5000,
                "source": ["grouped/gate_up.rs:62"],
                "detail": "TuExec operation_unit: Some(Op) trips=10",
            },
            {
                "path": "root/20/0",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 2000,
                "source": ["prefix.rs:19"],
                "detail": "TuExec operation_unit: None, pass_op: Some(Base)",
            },
        ],
    }
    g = load_rlir(raw)
    w, _ = resolve_trip_weights(g, trip_counts={"grouped/gate_up.rs": 120.0})
    # Active arm gets 120 (not 120*10=1200!), dead else arm stays 0.0 (B12).
    assert w["root/10/then/0"] == 120.0
    assert w["root/10/else/0"] == 0.0

    # B10: TuExec with operation_unit -> PROJ, pass_op -> VE.
    prog = rlir_to_program(g)
    roles = {op.name: op.role for op in prog.all_ops()}
    assert roles["root/10/then/0"] == OpRole.PROJ
    assert roles["root/20/0"] == OpRole.VE


def test_trace_streaming_launch_cell_and_lost_hits_b9() -> None:
    tr0 = load_trace(FIXTURES / "decoder_layer.trace.tsv", launch=0, clock_ghz=1.0)
    assert tr0.selected_call == 0
    assert tr0.selected_cell == "prefill_64"
    assert tr0.lost_hits == 0
    assert not tr0.truncated

    tr1 = load_trace(FIXTURES / "decoder_layer.trace.tsv", cell="decode_128", clock_ghz=1.0)
    assert tr1.selected_call == 1
    assert tr1.task_us == pytest.approx(22.0)

    tr2 = load_trace(FIXTURES / "decoder_layer.trace.tsv", launch=2, clock_ghz=1.0)
    assert tr2.truncated
    assert tr2.lost_hits == 98

    # Truncated trace must NOT silently zero out unrecorded RLIR paths!
    rlir = load_rlir(FIXTURES / "decoder_layer.rlir.json")
    w, warns = resolve_trip_weights(rlir, trace=tr2)
    assert w["root/3"] == 1.0
    assert any("truncated" in msg for msg in warns)


def test_trace_multi_lane_tid_maps_to_cluster_id_b13(tmp_path: Path) -> None:
    tsv = tmp_path / "multilane.tsv"
    tsv.write_text(
        "call\ttid\tbegin\tdur\tname\tindex\tkernel\tkind\trecorded\tattempted\n"
        "1\t0\t1000\t10000\tTask\t\tk::f\ttask\t2\t2\n"
        "1\t3\t1000\t4000\tDMA\t0\tk::f\tdma\t\t\n"
        "1\t11\t2000\t5000\tDMA\t1\tk::f\tdma\t\t\n",
        encoding="utf-8",
    )
    tr = load_trace(tsv, launch=1, clock_ghz=1.0)
    assert set(tr.cluster_union_us.keys()) == {0, 1}
    assert tr.cluster_union_us[0] == pytest.approx(4.0)
    assert tr.cluster_union_us[1] == pytest.approx(5.0)
