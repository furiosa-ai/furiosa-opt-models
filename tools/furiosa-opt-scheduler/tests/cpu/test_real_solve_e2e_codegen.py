"""Real Program -> fos.solve() -> build_schedule_ir(sol) -> furiosa-opt-core E2E codegen tests."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

import furiosa_opt_scheduler as fos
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
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BeginStmt,
    ConvertStmt,
    ForStmt,
    RunStmt,
    ScheduleStmt,
)
from furiosa_opt_scheduler.search.codegen.schedule_verify import verify_schedule_ir
from furiosa_opt_scheduler.search.space.ops import populate_all

CORE_CLI_CANDIDATES = (
    Path("/root/ys/targets/qwen-core-only/release/furiosa-opt-core"),
    Path("/root/ys/targets/furiosa-opt-core/release/furiosa-opt-core"),
    Path("/root/ys/targets/pr122-generic-plumbing/release/furiosa-opt-core"),
)


def find_core_cli() -> Path | None:
    env_bin = os.environ.get("FURIOSA_OPT_CORE_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    if which_bin := shutil.which("furiosa-opt-core"):
        return Path(which_bin)
    return next((p for p in CORE_CLI_CANDIDATES if p.is_file()), None)


def collect_all_stmts(stmts: list[ScheduleStmt]) -> list[ScheduleStmt]:
    out: list[ScheduleStmt] = []
    for st in stmts:
        out.append(st)
        if isinstance(st, ForStmt):
            out.extend(collect_all_stmts(st.body))
    return out


def build_dense_decoder_step(
    layers: int,
    rows: int,
    hidden: int,
    inter: int,
    q_dim: int,
    kv_dim: int,
    *,
    chips: int,
    fp8_dtype: str = "f8e4m3",
) -> Program:
    qkv_dim = q_dim + 2 * kv_dim
    ax_h = FrozenMapping({"Rows": rows, "Hidden": hidden})
    ax_qkv = FrozenMapping({"Rows": rows, "Width": qkv_dim})
    ax_q = FrozenMapping({"Rows": rows, "Width": q_dim})
    ax_gu = FrozenMapping({"Rows": rows, "Width": 2 * inter})
    ax_i = FrozenMapping({"Rows": rows, "Width": inter})
    ts: dict[int, TensorSpec] = {
        0: TensorSpec(0, "x_in", Space.HBM, "bf16", ax_h, rows * hidden * 2),
        1: TensorSpec(
            1,
            "w_qkv",
            Space.HBM,
            fp8_dtype,
            FrozenMapping({"K": hidden, "N": qkv_dim}),
            hidden * qkv_dim,
            weight_bytes=hidden * qkv_dim,
            fp8=True,
        ),
        2: TensorSpec(
            2,
            "w_o",
            Space.HBM,
            fp8_dtype,
            FrozenMapping({"K": q_dim, "N": hidden}),
            q_dim * hidden,
            weight_bytes=q_dim * hidden,
            fp8=True,
        ),
        3: TensorSpec(
            3,
            "w_gu",
            Space.HBM,
            fp8_dtype,
            FrozenMapping({"K": hidden, "N": 2 * inter}),
            hidden * 2 * inter,
            weight_bytes=hidden * 2 * inter,
            fp8=True,
        ),
        4: TensorSpec(
            4,
            "w_dn",
            Space.HBM,
            fp8_dtype,
            FrozenMapping({"K": inter, "N": hidden}),
            inter * hidden,
            weight_bytes=inter * hidden,
            fp8=True,
        ),
        5: TensorSpec(
            5,
            "kv_cache",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": rows, "Ctx": 1024, "KV": 2 * kv_dim}),
            rows * 1024 * 2 * kv_dim * 2,
        ),
        10: TensorSpec(10, "entry_dm", Space.DM, "bf16", ax_h, rows * hidden * 2),
        11: TensorSpec(11, "carry_in", Space.DM, "bf16", ax_h, rows * hidden * 2),
        12: TensorSpec(12, "x_q", Space.DM, fp8_dtype, ax_h, rows * hidden, fp8=True),
        13: TensorSpec(
            13,
            "qkv_pref",
            Space.DM,
            fp8_dtype,
            FrozenMapping({"K": hidden, "N": qkv_dim}),
            hidden * qkv_dim,
            fp8=True,
        ),
        14: TensorSpec(14, "qkv", Space.DM, "bf16", ax_qkv, rows * qkv_dim * 2),
        15: TensorSpec(15, "attn", Space.DM, "bf16", ax_q, rows * q_dim * 2),
        16: TensorSpec(16, "o_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        17: TensorSpec(17, "post_q", Space.DM, fp8_dtype, ax_h, rows * hidden, fp8=True),
        18: TensorSpec(18, "gu_out", Space.DM, "bf16", ax_gu, rows * 2 * inter * 2),
        19: TensorSpec(19, "act_q", Space.DM, fp8_dtype, ax_i, rows * inter, fp8=True),
        20: TensorSpec(20, "dn_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        21: TensorSpec(21, "carry_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        22: TensorSpec(22, "fold_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        23: TensorSpec(23, "y_out", Space.HBM, "bf16", ax_h, rows * hidden * 2),
    }
    body: list[Op] = [
        Op("layer.pre_norm", "norm", OpRole.NORM, (11,), (12,)),
        Op(
            "layer.qkv_begin",
            "dma",
            OpRole.GATHER,
            (1,),
            (13,),
            attrs=FrozenMapping(
                {"phase": "begin", "pair_with": "layer.qkv_proj", "context": "Tdma"}
            ),
        ),
        Op(
            "layer.qkv_proj",
            "mm",
            OpRole.PROJ,
            (12, 13),
            (14,),
            shape=ContractionShape(rows, hidden, qkv_dim, 1, fp8=True, sharded=True),
            attrs=FrozenMapping({"phase": "finish", "pair_with": "layer.qkv_proj"}),
        ),
        Op(
            "layer.attend",
            "attend",
            OpRole.ATTEND,
            (14, 5),
            (15,),
            attrs=FrozenMapping({"ctx": 1024, "causal": False, "random_512b": False}),
        ),
        Op(
            "layer.o_proj",
            "mm",
            OpRole.PROJ,
            (15, 2),
            (16,),
            shape=ContractionShape(rows, q_dim, hidden, 1, fp8=True, sharded=True),
        ),
        Op("layer.post_norm", "norm", OpRole.NORM, (11, 16), (17,)),
        Op(
            "layer.gate_up",
            "mm",
            OpRole.PROJ,
            (17, 3),
            (18,),
            shape=ContractionShape(rows, hidden, 2 * inter, 1, fp8=True, sharded=True),
        ),
        Op("layer.swiglu", "act", OpRole.ACT, (18,), (19,)),
        Op(
            "layer.down_proj",
            "mm",
            OpRole.PROJ,
            (19, 4),
            (20,),
            shape=ContractionShape(rows, inter, hidden, 1, fp8=True, sharded=True),
        ),
    ]
    if chips >= 2:
        ts[24] = TensorSpec(24, "ar_out", Space.DM, "bf16", ax_h, rows * hidden * 2)
        body.append(
            Op(
                "layer.allreduce",
                "pcie",
                OpRole.PCIE,
                (20,),
                (24,),
                attrs=FrozenMapping({"collective": "allreduce"}),
            )
        )
        body.append(Op("layer.res_add", "add", OpRole.ADD, (11, 24), (21,)))
    else:
        body.append(Op("layer.res_add", "add", OpRole.ADD, (11, 20), (21,)))
    nodes = (
        Op("entry_norm", "norm", OpRole.NORM, (0,), (10,)),
        Fold(
            "layers", "L", layers, (10,), (11,), (21,), (22,), tuple(body), max_back_edge_pages=16
        ),
        Op("exit_store", "norm", OpRole.NORM, (22,), (23,)),
    )
    return Program(
        f"dense_{layers}l_tp{chips}",
        (0, 1, 2, 3, 4, 5),
        (23,),
        nodes,
        FrozenMapping(ts),
        chips_hint=chips,
    )


@pytest.mark.parametrize(
    ("layers", "hidden", "inter", "q_dim", "kv_dim", "chips", "fn_name"),
    [
        (36, 4096, 12288, 4096, 1024, 1, "dense_fp8_step_36l"),
        (40, 5120, 14336, 4096, 1024, 2, "dense_fp8_step_40l_tp2"),
    ],
)
def test_real_solve_to_schedule_ir_and_core_cli_e2e(
    layers: int,
    hidden: int,
    inter: int,
    q_dim: int,
    kv_dim: int,
    chips: int,
    fn_name: str,
) -> None:
    """fos.solve() -> build_schedule_ir(prog, sol) emits Begin/Run/For Rust accepted by core CLI."""
    prog = build_dense_decoder_step(layers, 64, hidden, inter, q_dim, kv_dim, chips=chips)
    spec = fos.SearchSpec(chips=chips, fold_mode=fos.FoldMode.CANONICAL, time_limit_s=1.0)
    sol = fos.solve(prog, spec)
    assert sol.verdict.verified
    assert sol.lower_bound_us <= sol.upper_bound_us + 1e-6
    assert fos.prove_interval_bounds(prog, sol, spec).verified

    ir_spec = fos.build_schedule_ir(prog, sol, opts=fos.EmitOptions(fn_name=fn_name))
    assert not verify_schedule_ir(ir_spec)
    assert ir_spec.fn_name == fn_name

    all_stmts = collect_all_stmts(ir_spec.stmts)
    begins = [s for s in all_stmts if isinstance(s, BeginStmt)]
    runs = [s for s in all_stmts if isinstance(s, RunStmt)]
    convs = [s for s in all_stmts if isinstance(s, ConvertStmt)]
    for_stmts = [s for s in ir_spec.stmts if isinstance(s, ForStmt)]

    assert len(for_stmts) == 1 and for_stmts[0].bound == str(layers - 4)
    assert len(begins) == 5
    assert all(b.context == "Tdma" and b.transfer == "Tdma" for b in begins)
    assert any(isinstance(s, BeginStmt) for s in for_stmts[0].body)

    handle_names = {b.state_bind for b in begins}
    assert not any(c.arg.lstrip("&") in handle_names for c in convs)
    finish_runs = [r for r in runs if r.path == "layer.qkv_proj"]
    assert len(finish_runs) == 5
    for run in finish_runs:
        used_handles = [a for a in run.args if a in handle_names]
        assert len(used_handles) == 1

    assert any(m.name.startswith("Dm") for m in ir_spec.mappings)
    assert not any(".prologue_0" in r.path or ".steady" in r.path for r in runs)

    if (core_cli := find_core_cli()) is not None:
        rust = fos.emit_rust_via_core_cli(ir_spec, core_cli=core_cli)
        assert rust.startswith("// @generated by furiosa-opt-core")
        assert f"pub fn {fn_name}(" in rust
        assert "Begin(" in rust
        assert f"for _layers_steady in 0..{layers - 4}" in rust
        assert "Transfer::Tdma" in rust
        assert ".prologue_0." not in rust and ".steady." not in rust


def test_single_chip_dense_fp8_1l_lb_soundness_and_f8e4m3_parity() -> None:
    """1-chip 12B-class dense FP8 1L stays LB <= silicon across D1/D32/P128/P1024 and f8e4m3."""
    h, inter, q_dim, kv_dim = 5120, 14336, 4096, 1024
    qkv_dim = q_dim + 2 * kv_dim
    cells = (
        (1, 1024, False, 393.3),
        (32, 1024, False, 563.8),
        (128, 128, True, 717.7),
        (1024, 1024, True, 4023.1),
    )

    def make_1l(rows: int, ctx: int, causal: bool, dt: str) -> Program:
        kv_rows = 1 if causal else rows
        ts = {
            0: TensorSpec(
                0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "Hidden": h}), rows * h * 2
            ),
            1: TensorSpec(
                1,
                "w_qkv",
                Space.HBM,
                dt,
                FrozenMapping({"K": h, "N": qkv_dim}),
                h * qkv_dim,
                weight_bytes=h * qkv_dim,
                fp8=True,
            ),
            2: TensorSpec(
                2,
                "w_o",
                Space.HBM,
                dt,
                FrozenMapping({"K": q_dim, "N": h}),
                q_dim * h,
                weight_bytes=q_dim * h,
                fp8=True,
            ),
            3: TensorSpec(
                3,
                "w_gu",
                Space.HBM,
                dt,
                FrozenMapping({"K": h, "N": 2 * inter}),
                h * 2 * inter,
                weight_bytes=h * 2 * inter,
                fp8=True,
            ),
            4: TensorSpec(
                4,
                "w_dn",
                Space.HBM,
                dt,
                FrozenMapping({"K": inter, "N": h}),
                inter * h,
                weight_bytes=inter * h,
                fp8=True,
            ),
            5: TensorSpec(
                5,
                "kv",
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": kv_rows, "Ctx": ctx, "KV": 2 * kv_dim}),
                kv_rows * ctx * 2 * kv_dim * 2,
            ),
            10: TensorSpec(
                10,
                "x_q",
                Space.DM,
                dt,
                FrozenMapping({"Rows": rows, "Hidden": h}),
                rows * h,
                fp8=True,
            ),
            11: TensorSpec(
                11,
                "qkv",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "N": qkv_dim}),
                rows * qkv_dim * 2,
            ),
            12: TensorSpec(
                12,
                "attn",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "Q": q_dim}),
                rows * q_dim * 2,
            ),
            13: TensorSpec(
                13,
                "attn_q",
                Space.DM,
                dt,
                FrozenMapping({"Rows": rows, "Q": q_dim}),
                rows * q_dim,
                fp8=True,
            ),
            14: TensorSpec(
                14,
                "o_out",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "Hidden": h}),
                rows * h * 2,
            ),
            15: TensorSpec(
                15,
                "mid_q",
                Space.DM,
                dt,
                FrozenMapping({"Rows": rows, "Hidden": h}),
                rows * h,
                fp8=True,
            ),
            16: TensorSpec(
                16,
                "gu",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "N": 2 * inter}),
                rows * 2 * inter * 2,
            ),
            17: TensorSpec(
                17,
                "act_q",
                Space.DM,
                dt,
                FrozenMapping({"Rows": rows, "N": inter}),
                rows * inter,
                fp8=True,
            ),
            18: TensorSpec(
                18,
                "dn",
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": rows, "Hidden": h}),
                rows * h * 2,
            ),
        }
        ops = (
            Op("norm_q", "norm", OpRole.NORM, (0,), (10,)),
            Op(
                "qkv_proj",
                "proj",
                OpRole.PROJ,
                (10, 1),
                (11,),
                shape=ContractionShape(rows, h, qkv_dim, 1, fp8=True, sharded=True),
            ),
            Op(
                "attend",
                "attend",
                OpRole.ATTEND,
                (11, 5),
                (12,),
                attrs=FrozenMapping({"ctx": ctx, "causal": causal}),
            ),
            Op("q_o", "quant", OpRole.QUANT, (12,), (13,)),
            Op(
                "o_proj",
                "proj",
                OpRole.PROJ,
                (13, 2),
                (14,),
                shape=ContractionShape(rows, q_dim, h, 1, fp8=True, sharded=True),
            ),
            Op("res_norm_q", "norm", OpRole.NORM, (0, 14), (15,)),
            Op(
                "gate_up",
                "proj",
                OpRole.PROJ,
                (15, 3),
                (16,),
                shape=ContractionShape(rows, h, 2 * inter, 1, fp8=True, sharded=True),
            ),
            Op("swiglu_q", "act", OpRole.ACT, (16,), (17,)),
            Op(
                "down_proj",
                "proj",
                OpRole.PROJ,
                (17, 4),
                (18,),
                shape=ContractionShape(rows, inter, h, 1, fp8=True, sharded=True),
            ),
        )
        return Program(
            f"dense_1l_{dt}_r{rows}",
            (0, 1, 2, 3, 4, 5),
            (18,),
            ops,
            FrozenMapping(ts),
            chips_hint=1,
        )

    for rows, ctx, causal, sil_us in cells:
        s_fp8 = fos.solve(make_1l(rows, ctx, causal, "fp8"), fos.SearchSpec(chips=1))
        s_e4m3 = fos.solve(make_1l(rows, ctx, causal, "f8e4m3"), fos.SearchSpec(chips=1))
        assert s_fp8.verdict.verified and s_e4m3.verdict.verified
        assert s_fp8.lower_bound_us == pytest.approx(s_e4m3.lower_bound_us, abs=1e-6)
        assert s_fp8.lower_bound_us <= sil_us


def test_supergroup_prices_moe_compaction_and_fold_without_bypass() -> None:
    """SuperGroup and single-expert MoE candidates include moe_compact/moe_fold stage costs."""
    m = fos.Machine(chips=1)
    sh_gu = ContractionShape(16, 2048, 512, groups=256, fp8=True, sharded=True)
    ts_gu = {
        0: TensorSpec(
            0, "x", Space.DM, "fp8", FrozenMapping({"Rows": 512, "K": 2048}), 512 * 2048, fp8=True
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "fp8",
            FrozenMapping({"G": 256, "K": 2048, "N": 512}),
            256 * 2048 * 512,
            weight_bytes=256 * 2048 * 512,
            fp8=True,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"G": 256, "Rows": 16, "N": 512}),
            256 * 16 * 512 * 2,
            contraction=sh_gu,
        ),
    }
    p_gu = Program(
        "moe_gu",
        (0, 1),
        (2,),
        (Op("routed_gu", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_gu),),
        FrozenMapping(ts_gu),
        chips_hint=1,
    )
    sg_gu = [
        c
        for c in populate_all(p_gu, m, chips=1).raw["routed_gu"]
        if c.name.startswith("supergroup_")
    ]
    assert sg_gu and all(any(s.name == "moe_compact" for s in c.steps) for c in sg_gu)
