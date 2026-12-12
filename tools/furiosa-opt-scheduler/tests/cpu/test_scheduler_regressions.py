"""Regression contracts for hierarchical SRAM liveness repair, bridges, GDN, and parsers."""

from __future__ import annotations

from pathlib import Path

import pytest

from furiosa_opt_scheduler.api import SearchSpec, Source, load, solve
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
from furiosa_opt_scheduler.ir.rlir import audit_rlir, load_rlir, resolve_trip_weights
from furiosa_opt_scheduler.ir.trace import load_trace
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.solver.repair import repair_sram_liveness
from furiosa_opt_scheduler.search.space.ops import populate_all


def test_liveness_repair_shrinks_working_set_without_spilling_entire_fold() -> None:
    """Repairing a peak caused by working or input DM pages preserves DM/b2 on peer ops."""
    rows, dim = 1024, 2560
    act_b = rows * dim * 2
    sh_sq = ContractionShape(rows, dim, dim)
    sh_narrow = ContractionShape(rows, dim, 128)
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "K": dim}), act_b),
        1: TensorSpec(
            1,
            "w_pre",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": dim, "N": dim}),
            dim * dim * 2,
            weight_bytes=dim * dim * 2,
        ),
        2: TensorSpec(
            2,
            "c0",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": dim}),
            act_b,
            contraction=sh_sq,
        ),
        3: TensorSpec(
            3,
            "w_g",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": dim, "N": 128}),
            dim * 128 * 2,
            weight_bytes=dim * 128 * 2,
        ),
        4: TensorSpec(
            4,
            "w_dn",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": dim, "N": dim}),
            dim * dim * 2,
            weight_bytes=dim * dim * 2,
        ),
        5: TensorSpec(
            5,
            "w_up",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": dim, "N": dim}),
            dim * dim * 2,
            weight_bytes=dim * dim * 2,
        ),
        6: TensorSpec(6, "n0", Space.DM, "bf16", FrozenMapping({"Rows": rows, "K": dim}), act_b),
        7: TensorSpec(
            7,
            "g0",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": 128}),
            rows * 128 * 2,
            contraction=sh_narrow,
        ),
        8: TensorSpec(
            8,
            "d0",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": dim}),
            act_b,
            contraction=sh_sq,
        ),
        9: TensorSpec(9, "a0", Space.DM, "bf16", FrozenMapping({"Rows": rows, "K": dim}), act_b),
        10: TensorSpec(
            10,
            "u0",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": dim}),
            act_b,
            contraction=sh_sq,
        ),
        11: TensorSpec(11, "c1", Space.DM, "bf16", FrozenMapping({"Rows": rows, "N": dim}), act_b),
        12: TensorSpec(12, "ci", Space.DM, "bf16", FrozenMapping({"Rows": rows, "N": dim}), act_b),
        13: TensorSpec(13, "y", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "N": dim}), act_b),
    }
    pre = Op("pre_proj", "proj", OpRole.PROJ, (0, 1), (2,), shape=sh_sq)
    body = (
        Op("blk.norm", "norm", OpRole.NORM, (12,), (6,)),
        Op("blk.gates", "proj", OpRole.PROJ, (6, 3), (7,), shape=sh_narrow),
        Op("blk.down", "proj", OpRole.PROJ, (6, 4), (8,), shape=sh_sq),
        Op("blk.act", "act", OpRole.ACT, (8,), (9,)),
        Op("blk.up", "proj", OpRole.PROJ, (9, 5), (10,), shape=sh_sq),
        Op("blk.mix", "add", OpRole.ADD, (12, 10), (11,)),
    )
    fold = Fold("layers", "L", 4, (2,), (12,), (11,), (13,), body, max_back_edge_pages=4)
    prog = Program("hier_repair", (0, 1, 3, 4, 5), (13,), (pre, fold), FrozenMapping(ts))
    m = Machine(chips=1, sram_pages=16)
    pack = populate_all(prog, m, chips=1)

    # Construct a schedule whose peak exceeds 16 strictly because blk.gates picks a high-work tile
    # with HBM output (out_pg=0), while peer ops stay DM-resident and double-buffered.
    high_work_gate = max(
        (c for c in pack.pruned["blk.gates"] if c.out_cuts[0].space == Space.HBM),
        key=lambda c: c.sram_pages,
    )
    assert high_work_gate.sram_pages >= 10
    dm_b2_down = min(
        (
            c
            for c in pack.pruned["blk.down"]
            if "_b2_" in c.name and c.loop_mode == "sequential" and c.out_cuts[0].space == Space.DM
        ),
        key=lambda c: c.cp_us(),
    )
    dm_b2_up = min(
        (
            c
            for c in pack.pruned["blk.up"]
            if "_b2_" in c.name and c.loop_mode == "sequential" and c.in_cuts[0].space == Space.DM
        ),
        key=lambda c: c.cp_us(),
    )
    dm_pre = min(
        (
            c
            for c in pack.pruned["pre_proj"]
            if c.loop_mode == "sequential" and c.out_cuts[0].space == Space.DM
        ),
        key=lambda c: c.cp_us(),
    )
    chosen = {
        "pre_proj": dm_pre.name,
        "blk.norm": "norm_dm",
        "blk.gates": high_work_gate.name,
        "blk.down": dm_b2_down.name,
        "blk.act": "act_dm",
        "blk.up": dm_b2_up.name,
        "blk.mix": "add_dm",
    }
    bad = replay_program_primal(prog, chosen, pack.pruned, m)
    assert bad.peak_sram > m.sram_pages

    repaired = repair_sram_liveness(
        prog, prog.all_ops(), chosen, tuple(o.name for o in prog.all_ops()), pack.pruned, m, None
    )
    assert repaired is not None, "peak-working-set SRAM violation must be repaired"
    rep_chosen, _ = repaired
    assert "_b2_" in rep_chosen["blk.down"] or "_b2_" in rep_chosen["blk.up"]

    sol = solve(prog, SearchSpec(m))
    assert sol.verdict.verified
    assert any("_dm" in name for name in sol.chosen.values())


def test_static_hbm_weight_exempt_from_runtime_collective_bridge() -> None:
    """Multi-chip static HBM weights are pre-sharded offline without runtime PCIe bridges."""
    rows, k, n = 1, 5120, 17408
    w_bytes = k * n
    a_bytes = rows * k * 2
    o_bytes = rows * n * 2
    sh = ContractionShape(rows, k, n, fp8=True, sharded=False)
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "K": k}), a_bytes),
        1: TensorSpec(
            1,
            "w_gate_up",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": k, "N": n}),
            w_bytes,
            weight_bytes=w_bytes,
            fp8=True,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": n}),
            o_bytes,
            contraction=sh,
        ),
    }
    prog = Program(
        "narrow_proj_tp2",
        (0, 1),
        (2,),
        (Op("mlp_proj", "proj", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
        chips_hint=2,
    )
    m = Machine(chips=2)
    sol = solve(prog, SearchSpec(machine=m, chips=2))
    assert sol.verdict.verified
    assert sol.upper_bound_us < 200.0, f"phantom weight collective priced U={sol.upper_bound_us} us"
    assert sol.lower_bound_us <= sol.upper_bound_us + 1e-4


def test_ssa_defaults_missing_bytes_and_selects_4d_state_tensor() -> None:
    """Missing tensor_specs bytes defaults to prod(axes)*dtype_bytes; recurrence picks 4D state."""
    raw = {
        "schema": "seq-ssa/1",
        "name": "recurrent_prefill_p256",
        "counts": {"B": 256},
        "inputs": [
            {"id": 0, "name": "qkv", "ty": "Tensor<bf16, [256, 5120]>"},
            {"id": 1, "name": "state", "ty": "Tensor<bf16, [1, 24, 128, 128]>"},
        ],
        "outputs": [2, 3],
        "nodes": [
            {
                "kind": "op",
                "op": "wy_recurrence",
                "module_path": "rec.wy",
                "role": "wy",
                "inputs": [0, 1],
                "outputs": [2, 3],
                "ty_out": [
                    "Tensor<bf16, [256, 3072]>",
                    "Tensor<bf16, [1, 24, 128, 128]>",
                ],
            }
        ],
        "tensor_specs": {
            "0": {"axes": {"Rows": 256, "QKV": 5120}, "dtype": "bf16", "space": "DM"},
            "1": {"axes": {"Slot": 1, "V": 24, "K": 128, "D": 128}, "dtype": "bf16", "space": "DM"},
            "2": {"axes": {"Rows": 256, "O": 3072}, "dtype": "bf16", "space": "DM"},
            "3": {"axes": {"Slot": 1, "V": 24, "K": 128, "D": 128}, "dtype": "bf16", "space": "DM"},
        },
    }
    prog = load(Source(data=raw))
    assert isinstance(prog, Program)
    assert prog.tensors[1].nbytes == 1 * 24 * 128 * 128 * 2
    assert prog.tensors[0].nbytes == 256 * 5120 * 2
    sol = solve(prog, SearchSpec())
    assert sol.verdict.verified
    assert sol.chosen["rec.wy"] == "wy_chunk_dm"


def test_recurrent_state_decode_pipelines_dma_and_compute() -> None:
    """Double-buffered 4D HBM state decode overlaps compute inside wave gather/store DMA."""
    for rows, lo_us, hi_us in ((32, 50.0, 72.0), (128, 210.0, 260.0)):
        st_b = rows * 24 * 128 * 128 * 2
        qkv_b = rows * 5120 * 2
        out_b = rows * 3072 * 2
        ts = {
            0: TensorSpec(
                0,
                "state_in",
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": rows, "V": 24, "K": 128, "D": 128}),
                st_b,
            ),
            1: TensorSpec(
                1, "qkv", Space.DM, "bf16", FrozenMapping({"Rows": rows, "QKV": 5120}), qkv_b
            ),
            2: TensorSpec(
                2, "out", Space.DM, "bf16", FrozenMapping({"Rows": rows, "O": 3072}), out_b
            ),
            3: TensorSpec(
                3,
                "state_out",
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": rows, "V": 24, "K": 128, "D": 128}),
                st_b,
            ),
        }
        prog = Program(
            f"recurrent_state_b{rows}",
            (0, 1),
            (2, 3),
            (Op("rec.step", "wy", OpRole.WY, (0, 1), (2, 3)),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec())
        assert sol.verdict.verified
        assert lo_us <= sol.upper_bound_us <= hi_us, (
            f"B={rows}: expected [{lo_us}, {hi_us}] us, got {sol.upper_bound_us:.2f} us"
        )


def test_trace_2ghz_clock_and_rlir_trace_mismatch_static_fallback(tmp_path: Path) -> None:
    """Default 2 GHz tick scaling avoids 2x inflation; 0%-match trace falls back to static RLIR."""
    tsv = tmp_path / "rngd_2ghz.tsv"
    tsv.write_text(
        "call\ttid\tbegin\tdur\tname\tindex\tkernel\tkind\trecorded\tattempted\n"
        "1\t0\t0\t292337640\tTask\t\tk::step\ttask\t1\t1\n"
        "1\t0\t0\t20000\tDMA\t999\tk::step\tdma\t\t\n",
        encoding="utf-8",
    )
    tr_default = load_trace(tsv, launch=1)
    assert tr_default.task_us == pytest.approx(146_168.82)
    assert tr_default.cluster_union_us[0] == pytest.approx(10.0)

    tr_1ghz = load_trace(tsv, launch=1, clock_ghz=1.0)
    assert tr_1ghz.task_us == pytest.approx(292_337.64)

    rlir = load_rlir(
        {
            "schema": "rlir-structure/v3",
            "commands": [
                {
                    "path": "root/0",
                    "kind": "DmaCommand",
                    "context": "dma",
                    "begin": 0,
                    "end": 5000,
                    "detail": "DmaCommand: dram -> sram",
                },
                {
                    "path": "root/1",
                    "kind": "RenegadeCommand",
                    "context": "main",
                    "begin": 5000,
                    "end": 15000,
                    "detail": "TuExec operation_unit: Some(Op)",
                },
            ],
        }
    )
    aud = audit_rlir(rlir, Machine(), trace=tr_default)
    assert any("trace_mismatch" in w for w in aud.warnings)
    assert aud.schedule_us >= 10.0


def test_rlir_v3_visa_metadata_source_and_bounded_unrolled_trip_counts() -> None:
    """v3 VisaOperatorMetadata paths parse past char 160 and trip counts do not over-multiply."""
    pad = "x" * 220
    cmds = [
        {
            "path": "root/10",
            "kind": "loop",
            "context": "main",
            "begin": 0,
            "end": 0,
            "detail": "LoopInterface { limit: 4 }",
        },
        {
            "path": "root/10/2/then/0",
            "kind": "RenegadeCommand",
            "context": "main",
            "begin": 0,
            "end": 1000,
            "detail": (
                f'{pad} VisaOperatorMetadata {{ description: "--> ops/experts/route.rs:12:5\\n" }}'
            ),
        },
    ]
    for sub_i in (20, 22, 24, 26):
        cmds.append(
            {
                "path": f"root/10/2/then/{sub_i}",
                "kind": "loop",
                "context": "main",
                "begin": 0,
                "end": 0,
                "detail": "LoopInterface { limit: 1 }",
            }
        )
        cmds.append(
            {
                "path": f"root/10/2/then/{sub_i}/2/then/0",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 2000,
                "detail": (
                    f"{pad} VisaOperatorMetadata {{ "
                    'description: "--> ops/experts/gate_up.rs:64:9\\n" }'
                ),
            }
        )
    g = load_rlir({"schema": "rlir-structure/v3", "commands": cmds})
    gu_cmds = [c for c in g.commands if c.path.endswith("/2/then/0") and "/20/" in c.path]
    assert gu_cmds and any("ops/experts/gate_up.rs" in s for s in gu_cmds[0].source)

    w_src, _ = resolve_trip_weights(g, trip_counts={"experts/gate_up.rs": 16.0})
    gu_weights = [w_src[f"root/10/2/then/{sub_i}/2/then/0"] for sub_i in (20, 22, 24, 26)]
    assert sum(gu_weights) == pytest.approx(16.0)

    w_sc, _ = resolve_trip_weights(g, trip_counts={"root/10/2/then": 16.0})
    assert w_sc["root/10/2/then/0"] == pytest.approx(16.0)
    assert w_sc["root/10/2/then/20/2/then/0"] == pytest.approx(1.0)
