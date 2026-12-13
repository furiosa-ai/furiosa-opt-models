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
    BranchStmt,
    ConvertStmt,
    ForStmt,
    RunStmt,
    ScheduleIr,
    ScheduleMapping,
    ScheduleParam,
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
        elif isinstance(st, BranchStmt):
            out.extend(collect_all_stmts(st.then_body))
            out.extend(collect_all_stmts(st.else_body))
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


@pytest.mark.parametrize(
    ("layers", "hidden", "inter", "q_dim", "kv_dim", "chips", "fold_mode", "fn_name"),
    [
        (36, 4096, 12288, 4096, 1024, 1, fos.FoldMode.CANONICAL, "rolled_fp8_step_36l_canon"),
        (40, 5120, 14336, 4096, 1024, 2, fos.FoldMode.SINGLE, "rolled_fp8_step_40l_single"),
    ],
)
def test_rolled_decoder_multi_arg_mut_state_and_shifted_prefetch_e2e(
    layers: int,
    hidden: int,
    inter: int,
    q_dim: int,
    kv_dim: int,
    chips: int,
    fold_mode: fos.FoldMode,
    fn_name: str,
) -> None:
    """Zero-hand-ScheduleIr E2E: multi-arg, &mut state refs, and cross-iter Begin/Finish shift."""
    prog = build_dense_decoder_step(layers, 64, hidden, inter, q_dim, kv_dim, chips=chips)
    spec = fos.SearchSpec(chips=chips, fold_mode=fold_mode, time_limit_s=1.0)
    sol = fos.solve(prog, spec)
    assert sol.verdict.verified

    opts = fos.EmitOptions(
        fn_name=fn_name,
        model_type="StepModel",
        state_type="KvRows",
        result_type="BlockRows",
        param_types={"x_in": "&BlockRows"},
        extra_params=(
            ScheduleParam(name="rotation", ty="&AttnRotation"),
            ScheduleParam(name="cache", ty="&AttnBlocks"),
            ScheduleParam(name="pages", ty="&AttnPages"),
            ScheduleParam(name="kv_state", ty="&mut KvRows"),
            ScheduleParam(name="live_n", ty="usize"),
        ),
        op_bindings={
            "*": fos.OpBinding(extra_args=("live_n",), begin_args=("live_n",)),
            "layer.attend": fos.OpBinding(
                extra_args=("rotation", "cache", "pages"), state_expr="&mut *kv_state"
            ),
            "layer.o_proj": fos.OpBinding(state_expr="&mut *state"),
        },
        shift_fold_prefetch=True,
    )
    ir_spec = fos.build_schedule_ir(prog, sol, opts=opts)
    assert not verify_schedule_ir(ir_spec)
    assert ir_spec.fn_name == fn_name
    assert ir_spec.model_type == "StepModel"
    assert ir_spec.state_type == "KvRows"
    assert ir_spec.result_type == "BlockRows"
    p_by_name = {p.name: p.ty for p in ir_spec.params}
    assert p_by_name["x_in"] == "&BlockRows"
    assert p_by_name["rotation"] == "&AttnRotation"
    assert p_by_name["cache"] == "&AttnBlocks"
    assert p_by_name["pages"] == "&AttnPages"
    assert p_by_name["kv_state"] == "&mut KvRows"
    assert p_by_name["live_n"] == "usize"

    for_stmts = [s for s in ir_spec.stmts if isinstance(s, ForStmt)]
    assert len(for_stmts) == 1
    expected_trips = (layers - 5) if fold_mode == fos.FoldMode.CANONICAL else (layers - 1)
    assert for_stmts[0].bound == str(expected_trips)

    for_idx = ir_spec.stmts.index(for_stmts[0])
    pre_begins = [s for s in ir_spec.stmts[:for_idx] if isinstance(s, BeginStmt)]
    assert any(b.state_bind.startswith("mut ") and b.path == "layer.qkv_proj" for b in pre_begins)
    carry_handle = next(
        b.state_bind.removeprefix("mut ")
        for b in pre_begins
        if b.state_bind.startswith("mut ") and b.path == "layer.qkv_proj"
    )
    body = for_stmts[0].body
    fin_idx = next(
        i for i, s in enumerate(body) if isinstance(s, RunStmt) and s.path == "layer.qkv_proj"
    )
    bg_idx = next(
        i for i, s in enumerate(body) if isinstance(s, BeginStmt) and s.path == "layer.qkv_proj"
    )
    assert fin_idx < bg_idx, "shifted loop must finish iter i before prefetching iter i+1"
    fin_stmt = body[fin_idx]
    assert isinstance(fin_stmt, RunStmt) and carry_handle in fin_stmt.args
    assert "live_n" in fin_stmt.args
    next_bg = body[bg_idx]
    assert isinstance(next_bg, BeginStmt) and "live_n" in next_bg.args
    assert any(
        isinstance(s, ConvertStmt)
        and s.assign
        and s.bind == carry_handle
        and s.arg == next_bg.state_bind
        for s in body[bg_idx + 1 :]
    )

    attend_runs = [
        s
        for s in collect_all_stmts(ir_spec.stmts)
        if isinstance(s, RunStmt) and s.path == "layer.attend"
    ]
    assert attend_runs
    for ar in attend_runs:
        assert ar.state_expr == "&mut *kv_state"
        assert ["rotation", "cache", "pages", "live_n"] == ar.args[-4:]

    o_runs = [
        s
        for s in collect_all_stmts(ir_spec.stmts)
        if isinstance(s, RunStmt) and s.path == "layer.o_proj"
    ]
    assert o_runs and all(r.state_expr == "&mut *state" and "live_n" in r.args for r in o_runs)

    core_cli = find_core_cli()
    assert core_cli is not None, "furiosa-opt-core CLI binary must be available for E2E check"
    rust = fos.emit_rust_via_core_cli(ir_spec, core_cli=core_cli)
    assert rust.startswith("// @generated by furiosa-opt-core")
    assert f"pub fn {fn_name}(" in rust
    assert "rotation: &AttnRotation" in rust
    assert "kv_state: &mut KvRows" in rust
    assert "&mut *kv_state" in rust
    assert "for _layers" in rust and f"0..{expected_trips}" in rust
    assert "let (_" in rust and f"mut {carry_handle}" in rust
    assert f"{carry_handle} = {next_bg.state_bind};" in rust


def test_explicit_fold_carry_handle_lowering_and_core_cli() -> None:
    """Explicit Fold carry-handle Begin/Finish across iterations lowers cleanly to core CLI."""
    ax_h = FrozenMapping({"Rows": 64, "Hidden": 4096})
    ax_w = FrozenMapping({"K": 4096, "N": 4096})
    ts = {
        0: TensorSpec(0, "x_in", Space.DM, "bf16", ax_h, 64 * 4096 * 2),
        1: TensorSpec(
            1, "w_proj", Space.HBM, "f8e4m3", ax_w, 4096 * 4096, weight_bytes=4096 * 4096, fp8=True
        ),
        2: TensorSpec(2, "slab0", Space.DM, "f8e4m3", ax_w, 4096 * 4096, fp8=True),
        3: TensorSpec(3, "x_c", Space.DM, "bf16", ax_h, 64 * 4096 * 2),
        4: TensorSpec(4, "slab_c", Space.DM, "f8e4m3", ax_w, 4096 * 4096, fp8=True),
        5: TensorSpec(5, "x_next", Space.DM, "bf16", ax_h, 64 * 4096 * 2),
        6: TensorSpec(6, "slab_next", Space.DM, "f8e4m3", ax_w, 4096 * 4096, fp8=True),
        7: TensorSpec(7, "x_end", Space.DM, "bf16", ax_h, 64 * 4096 * 2),
        8: TensorSpec(8, "slab_end", Space.DM, "f8e4m3", ax_w, 4096 * 4096, fp8=True),
        9: TensorSpec(9, "y_out", Space.DM, "bf16", ax_h, 64 * 4096 * 2),
    }
    body = (
        Op(
            "layer.proj",
            "mm",
            OpRole.PROJ,
            (3, 4),
            (5,),
            shape=ContractionShape(64, 4096, 4096, 1, fp8=True, sharded=True),
            attrs=FrozenMapping(
                {"phase": "finish", "pair_with": "layer.proj", "state_expr": "&mut *state"}
            ),
        ),
        Op(
            "layer.proj_next",
            "dma",
            OpRole.GATHER,
            (1,),
            (6,),
            attrs=FrozenMapping({"phase": "begin", "pair_with": "layer.proj", "context": "Tdma"}),
        ),
    )
    prog = Program(
        "explicit_carry_slab",
        (0, 1),
        (9,),
        (
            Op(
                "prologue.proj_begin",
                "dma",
                OpRole.GATHER,
                (1,),
                (2,),
                attrs=FrozenMapping(
                    {"phase": "begin", "pair_with": "layer.proj", "context": "Tdma"}
                ),
            ),
            Fold("layers", "L", 8, (0, 2), (3, 4), (5, 6), (7, 8), body, max_back_edge_pages=16),
            Op(
                "epilogue.proj",
                "mm",
                OpRole.PROJ,
                (7, 8),
                (9,),
                shape=ContractionShape(64, 4096, 4096, 1, fp8=True, sharded=True),
                attrs=FrozenMapping({"phase": "finish", "pair_with": "layer.proj"}),
            ),
        ),
        FrozenMapping(ts),
        chips_hint=1,
    )
    sol = fos.solve(prog, fos.SearchSpec(chips=1, time_limit_s=1.0))
    assert sol.verdict.verified
    ir_spec = fos.build_schedule_ir(prog, sol, opts=fos.EmitOptions(fn_name="explicit_carry_slab"))
    assert not verify_schedule_ir(ir_spec)
    core_cli = find_core_cli()
    assert core_cli is not None
    rust = fos.emit_rust_via_core_cli(ir_spec, core_cli=core_cli)
    assert "pub fn explicit_carry_slab(" in rust and "for _layers in 0..8" in rust


def test_non_256_multiple_hbm_store_and_cross_cluster_stos_gcd_laws() -> None:
    """Strict gcd(bytes, 256) governs HBM burst writes and cross-cluster StoS re-tiling."""
    from furiosa_opt_scheduler.ir.program import AxisCut, ShapeTemplate
    from furiosa_opt_scheduler.machine import laws
    from furiosa_opt_scheduler.search.space import translayout

    m = fos.Machine(chips=1)
    assert laws.store(m, 786_432, 384) > laws.store(m, 786_432, 768) * 10.0
    assert laws.store(m, 786_432, 384) == pytest.approx(laws.store(m, 786_432, 128))
    assert laws.store(m, 786_432, 768) == pytest.approx(laws.store(m, 786_432, 256))

    dm_384 = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 1024), ("Width", 6144)),
        (AxisCut("Width", 2, "cluster"), AxisCut("Width", 16, "slice")),
        512,
        384,
        False,
        786_432,
    )
    hbm_out = ShapeTemplate(
        Space.HBM, "bf16", (("Rows", 1024), ("Width", 6144)), (), 1, 256, False, 786_432
    )
    store_opts = {o.mode: o for o in translayout.options(dm_384, hbm_out, m)}
    assert "switch_regroup_store" in store_opts
    assert store_opts["switch_regroup_store"].total_us < store_opts["dma_store"].total_us

    src_192 = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 128), ("Width", 6144)),
        (AxisCut("Width", 2, "cluster"), AxisCut("Width", 16, "slice")),
        512,
        192,
        False,
        1_572_864,
    )
    dst_256 = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 128), ("Width", 6144)),
        (AxisCut("Rows", 2, "cluster"), AxisCut("Width", 16, "slice")),
        512,
        256,
        False,
        1_572_864,
    )
    xc_opts = {o.mode: o for o in translayout.options(src_192, dst_256, m)}
    assert xc_opts["sram_tdma"].total_us == pytest.approx(40.57, abs=0.2)
    assert xc_opts["hbm_repack"].total_us < xc_opts["sram_tdma"].total_us * 0.5


def test_opaque_dm_leaves_folds_converts_and_core_cli_accepts() -> None:
    """EmitOptions(opaque_dm_leaves=True) folds all ConvertStmts and core CLI accepts verbatim."""
    from furiosa_opt_scheduler.cli_gates import EmitOpts

    assert EmitOpts(opaque_dm_leaves=True).to_emit_options().opaque_dm_leaves is True

    prog = build_dense_decoder_step(36, 64, 4096, 12288, 4096, 1024, chips=1)
    spec = fos.SearchSpec(chips=1, fold_mode=fos.FoldMode.CANONICAL, time_limit_s=1.0)
    sol = fos.solve(prog, spec)
    assert sol.verdict.verified

    base_ir = fos.build_schedule_ir(prog, sol, opts=fos.EmitOptions(fn_name="opaque_dm_36l"))
    base_all = collect_all_stmts(base_ir.stmts)
    assert any(isinstance(s, ConvertStmt) for s in base_all)

    folded_ir = fos.build_schedule_ir(
        prog,
        sol,
        opts=fos.EmitOptions(
            fn_name="opaque_dm_36l",
            input_type="&Live<Spread<Hidden, Rows>, Rows>",
            opaque_dm_leaves=True,
        ),
    )
    assert not verify_schedule_ir(folded_ir)
    folded_all = collect_all_stmts(folded_ir.stmts)
    assert not any(isinstance(s, ConvertStmt) for s in folded_all)
    assert not any("&&" in arg for s in folded_all if isinstance(s, RunStmt) for arg in s.args)

    base_runs = [s for s in base_all if isinstance(s, RunStmt)]
    fold_runs = [s for s in folded_all if isinstance(s, RunStmt)]
    assert len(fold_runs) == len(base_runs)
    for br, fr in zip(base_runs, fold_runs, strict=True):
        assert (fr.path, fr.context, fr.transfer, fr.quantization) == (
            br.path,
            br.context,
            br.transfer,
            br.quantization,
        )
    assert len([s for s in folded_all if isinstance(s, BeginStmt)]) == len(
        [s for s in base_all if isinstance(s, BeginStmt)]
    )

    core_cli = find_core_cli()
    assert core_cli is not None, "furiosa-opt-core CLI binary must be available for E2E check"
    rust = fos.emit_rust_via_core_cli(folded_ir, core_cli=core_cli)
    assert rust.startswith("// @generated by furiosa-opt-core")
    assert "pub fn opaque_dm_36l(" in rust
    assert "Convert::" not in rust
    assert "for _layers_steady in 0..32" in rust


def test_rolled_40l_indexed_cache_tuple_carry_native_core_cli_e2e() -> None:
    """Rolled 40-layer FP8 step with indexed paths/caches and tuple carry emits via core CLI."""
    from furiosa_opt_scheduler.cli_gates import EmitOpts

    assert EmitOpts(result_expr="(carry.0, carry.1)").to_emit_options().result_expr == (
        "(carry.0, carry.1)"
    )

    rows, hidden, qkv_dim = 64, 5120, 6144
    ax_h = FrozenMapping({"Rows": rows, "Hidden": hidden})
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", ax_h, rows * hidden * 2),
        10: TensorSpec(10, "entry_q", Space.DM, "f8e4m3", ax_h, rows * hidden, fp8=True),
        11: TensorSpec(11, "layer0_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        12: TensorSpec(12, "carry_in", Space.DM, "bf16", ax_h, rows * hidden * 2),
        13: TensorSpec(13, "carry_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        14: TensorSpec(14, "final_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
    }
    prog = Program(
        "rolled_fp8_step_40l",
        (0,),
        (14,),
        (
            Op("entry_norm", "norm", OpRole.NORM, (0,), (10,)),
            Op(
                "layer_0",
                "mm",
                OpRole.PROJ,
                (0, 10),
                (11,),
                shape=ContractionShape(rows, hidden, qkv_dim, 1, fp8=True, sharded=True),
            ),
            Fold(
                "layer",
                "L",
                39,
                (11,),
                (12,),
                (13,),
                (14,),
                (
                    Op(
                        "layer_body",
                        "mm",
                        OpRole.PROJ,
                        (12,),
                        (13,),
                        shape=ContractionShape(rows, hidden, qkv_dim, 1, fp8=True, sharded=True),
                    ),
                ),
                max_back_edge_pages=16,
            ),
        ),
        FrozenMapping(ts),
        chips_hint=1,
    )
    sol = fos.solve(prog, fos.SearchSpec(chips=1, time_limit_s=1.0))
    assert sol.verdict.verified

    opts = fos.EmitOptions(
        fn_name="rolled_fp8_step_40l",
        model_type="Step40L",
        state_type="()",
        input_type="&BlockRows",
        result_type="(BlockRows, KvRows)",
        result_expr="(carry.0.0, carry.1)",
        extra_params=(
            ScheduleParam(name="rotation", ty="&AttnRotation"),
            ScheduleParam(name="caches", ty="&[AttnBlocks; 40]"),
            ScheduleParam(name="pages", ty="&AttnPages"),
            ScheduleParam(name="live", ty="&Value"),
        ),
        op_bindings={
            "entry_norm": fos.OpBinding(
                bind_result="entry_q",
                state_expr="&mut *state",
                arg_overrides=("x", "live"),
            ),
            "layer_0": fos.OpBinding(
                path_override="layers[0]",
                bind_result="mut carry",
                state_expr="&mut *state",
                arg_overrides=("x", "&entry_q", "rotation", "&caches[0]", "pages", "live"),
            ),
            "layer_body": fos.OpBinding(
                path_override="model.layers[layer + 1]",
                bind_result="carry",
                state_expr="&mut *state",
                arg_overrides=(
                    "&carry.0.0",
                    "&carry.0.1",
                    "rotation",
                    "&caches[layer + 1]",
                    "pages",
                    "live",
                ),
            ),
        },
        opaque_dm_leaves=True,
    )
    ir_spec = fos.build_schedule_ir(prog, sol, opts=opts)
    assert not verify_schedule_ir(ir_spec)
    all_stmts = collect_all_stmts(ir_spec.stmts)
    assert not any(isinstance(s, ConvertStmt) for s in all_stmts)
    assert not ir_spec.mappings

    for_stmts = [s for s in ir_spec.stmts if isinstance(s, ForStmt)]
    assert len(for_stmts) == 1
    assert for_stmts[0].var == "layer" and for_stmts[0].bound == "39"
    body_run = for_stmts[0].body[0]
    assert isinstance(body_run, RunStmt)
    assert body_run.path == "layers[layer + 1]"
    assert body_run.bind == "carry" and body_run.assign is True
    assert ir_spec.result == "(carry.0.0, carry.1)"

    core_cli = find_core_cli()
    assert core_cli is not None, "furiosa-opt-core CLI binary must be available for E2E check"
    rust = fos.emit_rust_via_core_cli(ir_spec, core_cli=core_cli)
    assert rust.startswith("// @generated by furiosa-opt-core")
    assert "pub fn rolled_fp8_step_40l(" in rust
    assert "caches: &[AttnBlocks; 40]" in rust
    assert ") -> (BlockRows, KvRows) {" in rust
    assert "let entry_q = model.entry_norm.forward(" in rust
    assert "let mut carry = model.layers[0].forward(" in rust
    assert "for layer in 0..39 {" in rust
    assert "carry = model.layers[layer + 1].forward(" in rust
    assert "(&carry.0.0, &carry.0.1, rotation, &caches[layer + 1], pages, live)" in rust
    assert "    (carry.0.0, carry.1)" in rust
    assert "Convert::" not in rust


def test_indexed_state_loop_var_rename_and_verifier_soundness() -> None:
    """Verify &mut caches[layer] state_expr, explicit loop_vars rename, and bad path rejection."""
    rows, hidden, qkv_dim = 32, 4096, 4096
    ax_h = FrozenMapping({"Rows": rows, "Hidden": hidden})
    ax_w = FrozenMapping({"K": hidden, "N": qkv_dim})
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", ax_h, rows * hidden * 2),
        1: TensorSpec(
            1,
            "w_blk",
            Space.HBM,
            "f8e4m3",
            ax_w,
            hidden * qkv_dim,
            weight_bytes=hidden * qkv_dim,
            fp8=True,
        ),
        2: TensorSpec(2, "c_in", Space.DM, "bf16", ax_h, rows * hidden * 2),
        3: TensorSpec(3, "c_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        4: TensorSpec(4, "y_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
    }
    prog = Program(
        "indexed_state_loop",
        (0, 1),
        (4,),
        (
            Fold(
                "blocks",
                "L",
                40,
                (0,),
                (2,),
                (3,),
                (4,),
                (
                    Op(
                        "blk",
                        "mm",
                        OpRole.PROJ,
                        (2, 1),
                        (3,),
                        shape=ContractionShape(rows, hidden, qkv_dim, 1, fp8=True, sharded=True),
                    ),
                ),
                max_back_edge_pages=16,
            ),
        ),
        FrozenMapping(ts),
        chips_hint=1,
    )
    sol = fos.solve(prog, fos.SearchSpec(chips=1, time_limit_s=1.0))
    assert sol.verdict.verified

    good_opts = fos.EmitOptions(
        fn_name="indexed_state_40l",
        model_type="StepModel",
        state_type="()",
        input_type="&BlockRows",
        result_type="BlockRows",
        result_expr="blocks_acc",
        extra_params=(ScheduleParam(name="caches", ty="&mut [AttnBlocks; 40]"),),
        loop_vars={"*": "layer"},
        op_bindings={
            "blk": fos.OpBinding(
                path_override="layers[layer]",
                state_expr="&mut caches[layer]",
                arg_overrides=("&blocks_acc.0", "&blocks_acc.1"),
            )
        },
        opaque_dm_leaves=True,
    )
    good_ir = fos.build_schedule_ir(prog, sol, opts=good_opts)
    assert not verify_schedule_ir(good_ir)
    core_cli = find_core_cli()
    assert core_cli is not None
    rust = fos.emit_rust_via_core_cli(good_ir, core_cli=core_cli)
    assert "for layer in 0..40 {" in rust
    assert "model.layers[layer].forward(" in rust
    assert "&mut caches[layer]" in rust
    assert "(&blocks_acc.0, &blocks_acc.1)" in rust

    from dataclasses import replace

    bad_idx = replace(
        good_opts,
        op_bindings={
            "blk": fos.OpBinding(
                path_override="layers[missing_idx]",
                state_expr="&mut caches[layer]",
            )
        },
    )
    with pytest.raises(fos.SsaError, match="undefined index variable 'missing_idx'"):
        fos.build_schedule_ir(prog, sol, opts=bad_idx)

    bad_br = replace(
        good_opts,
        op_bindings={"blk": fos.OpBinding(path_override="layers[layer")},
    )
    with pytest.raises(fos.SsaError, match="unbalanced brackets"):
        fos.build_schedule_ir(prog, sol, opts=bad_br)

    bad_res = replace(good_opts, result_expr="(blocks_acc.0, nope.1)")
    with pytest.raises(fos.SsaError, match="undefined variable 'nope'"):
        fos.build_schedule_ir(prog, sol, opts=bad_res)

    from furiosa_opt_scheduler.search.codegen.convert_fold import fold_opaque_dm_converts
    from furiosa_opt_scheduler.search.codegen.schedule_ir import ScheduleIr

    with_carry_conv = ScheduleIr(
        fn_name="carry_fold",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="&T")],
        mappings=[],
        stmts=[
            RunStmt(
                bind="init",
                path="layers[0]",
                context="Main",
                transfer="Noop",
                quantization="Fp8",
                state_expr="&mut *state",
                args=["x"],
            ),
            ConvertStmt(bind="mut acc", from_map="A", to_map="A", transfer="Noop", arg="init"),
            ForStmt(
                var="layer",
                bound="39",
                body=[
                    RunStmt(
                        bind="step_out",
                        path="layers[layer + 1]",
                        context="Main",
                        transfer="Noop",
                        quantization="Fp8",
                        state_expr="&mut *state",
                        args=["&acc.0", "&acc.1"],
                    ),
                    ConvertStmt(
                        bind="acc",
                        assign=True,
                        from_map="A",
                        to_map="A",
                        transfer="Noop",
                        arg="step_out",
                    ),
                ],
            ),
        ],
        result="(acc.0, acc.1)",
    )
    folded = fold_opaque_dm_converts(with_carry_conv)
    assert not verify_schedule_ir(folded)
    assert not any(isinstance(s, ConvertStmt) for s in collect_all_stmts(folded.stmts))
    assert isinstance(folded.stmts[0], RunStmt) and folded.stmts[0].bind == "mut init"
    assert isinstance(folded.stmts[1], ForStmt)
    assert isinstance(folded.stmts[1].body[0], RunStmt)
    assert folded.stmts[1].body[0].bind == "init" and folded.stmts[1].body[0].assign is True
    assert folded.result == "(init.0, init.1)"


def test_rolled_fp8_layer_with_prepend_begin_prefetch_zero_convert_cli_e2e() -> None:
    """Full FP8 layer with Begin(()) prefetch + tuple unpack + positional args emits via core."""
    rows, hidden, q_dim, kv_dim, inter = 64, 4096, 4096, 1024, 12288
    qkv_dim = q_dim + 2 * kv_dim
    ax_h = FrozenMapping({"Rows": rows, "Hidden": hidden})
    ax_qkv = FrozenMapping({"Rows": rows, "Width": qkv_dim})
    ax_q = FrozenMapping({"Rows": rows, "Width": q_dim})
    ax_gu = FrozenMapping({"Rows": rows, "Width": 2 * inter})
    ax_i = FrozenMapping({"Rows": rows, "Width": inter})
    ts = {
        0: TensorSpec(0, "norm_q", Space.DM, "f8e4m3", ax_h, rows * hidden, fp8=True),
        5: TensorSpec(5, "qkv_out", Space.DM, "bf16", ax_qkv, rows * qkv_dim * 2),
        6: TensorSpec(6, "attn_out", Space.DM, "bf16", ax_q, rows * q_dim * 2),
        7: TensorSpec(7, "quant_out", Space.DM, "f8e4m3", ax_q, rows * q_dim, fp8=True),
        8: TensorSpec(8, "o_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
        9: TensorSpec(9, "post_out", Space.DM, "f8e4m3", ax_h, rows * hidden, fp8=True),
        10: TensorSpec(10, "gu_out", Space.DM, "bf16", ax_gu, rows * 2 * inter * 2),
        11: TensorSpec(11, "act_out", Space.DM, "f8e4m3", ax_i, rows * inter, fp8=True),
        12: TensorSpec(12, "dn_out", Space.DM, "bf16", ax_h, rows * hidden * 2),
    }
    ops = (
        Op(
            "qkv_proj",
            "mm",
            OpRole.PROJ,
            (0,),
            (5,),
            shape=ContractionShape(rows, hidden, qkv_dim, 1, fp8=True, sharded=True),
        ),
        Op(
            "attend",
            "attend",
            OpRole.ATTEND,
            (5,),
            (6,),
            attrs=FrozenMapping({"ctx": 1024, "causal": False, "random_512b": False}),
        ),
        Op("quant_o", "quant", OpRole.QUANT, (6,), (7,)),
        Op(
            "o_proj",
            "mm",
            OpRole.PROJ,
            (7,),
            (8,),
            shape=ContractionShape(rows, q_dim, hidden, 1, fp8=True, sharded=True),
        ),
        Op("post_norm", "norm", OpRole.NORM, (8,), (9,)),
        Op(
            "gate_up",
            "mm",
            OpRole.PROJ,
            (9,),
            (10,),
            shape=ContractionShape(rows, hidden, 2 * inter, 1, fp8=True, sharded=True),
        ),
        Op("swiglu", "act", OpRole.ACT, (10,), (11,)),
        Op(
            "down_proj",
            "mm",
            OpRole.PROJ,
            (11,),
            (12,),
            shape=ContractionShape(rows, inter, hidden, 1, fp8=True, sharded=True),
        ),
    )
    prog = Program("fp8_layer", (0,), (12,), ops, FrozenMapping(ts), chips_hint=1)
    sol = fos.solve(prog, fos.SearchSpec(chips=1, order_mode="fixed", time_limit_s=1.0))
    assert sol.verdict.verified

    post_begin = BeginStmt(
        bind="post_w",
        state_bind="_post_s",
        path="post_norm",
        context="Tdma",
        transfer="Tdma",
        args=[],
    )
    opts = fos.EmitOptions(
        fn_name="rolled_fp8_layer",
        model_type="Fp8LayerModel",
        state_type="AttnState",
        input_type="&NormQ",
        result_type="(PostRes, DownOut, NextQkv)",
        result_expr="(post.0, dn_qkv.0, dn_qkv.1)",
        extra_params=(
            ScheduleParam(name="qkv_slab", ty="QkvSlab"),
            ScheduleParam(name="live_n", ty="usize"),
        ),
        op_bindings={
            "qkv_proj": fos.OpBinding(arg_overrides=("qkv_slab", "norm_q", "live_n")),
            "attend": fos.OpBinding(bind_result="attend", state_expr="&mut *state"),
            "quant_o": fos.OpBinding(arg_overrides=("&attend.0", "&attend.1", "live_n")),
            "o_proj": fos.OpBinding(arg_overrides=("&quant_o", "live_n")),
            "post_norm": fos.OpBinding(
                bind_result="post", arg_overrides=("&o_proj", "post_w", "live_n")
            ),
            "gate_up": fos.OpBinding(bind_result="mut gu_dn", arg_overrides=("&post.1", "live_n")),
            "swiglu": fos.OpBinding(arg_overrides=("&gu_dn.0", "live_n")),
            "down_proj": fos.OpBinding(
                bind_result="dn_qkv", arg_overrides=("&swiglu", "&mut gu_dn.1", "live_n")
            ),
        },
        prepend_begins={"quant_o": (post_begin,)},
        opaque_dm_leaves=True,
    )
    ir_spec = fos.build_schedule_ir(prog, sol, opts=opts)
    assert not verify_schedule_ir(ir_spec)
    all_stmts = collect_all_stmts(ir_spec.stmts)
    assert not any(isinstance(s, ConvertStmt) for s in all_stmts)
    assert not ir_spec.mappings

    begin_idx = next(i for i, s in enumerate(ir_spec.stmts) if isinstance(s, BeginStmt))
    quant_idx = next(
        i for i, s in enumerate(ir_spec.stmts) if isinstance(s, RunStmt) and s.path == "quant_o"
    )
    assert begin_idx == quant_idx - 1

    core_cli = find_core_cli()
    assert core_cli is not None, "furiosa-opt-core CLI binary must be available for E2E check"
    rust = fos.emit_rust_via_core_cli(ir_spec, core_cli=core_cli)
    assert rust.startswith("// @generated by furiosa-opt-core")
    assert "pub fn rolled_fp8_layer(" in rust
    assert ") -> (PostRes, DownOut, NextQkv) {" in rust
    assert "let (post_w, _post_s) = model.post_norm.forward(" in rust
    assert "Begin(())" in rust
    assert rust.index("Begin(())") < rust.index("model.quant_o.forward(")
    assert "(qkv_slab, norm_q, live_n)" in rust
    assert "(&attend.0, &attend.1, live_n)" in rust
    assert "let mut gu_dn = model.gate_up.forward(" in rust
    assert "(&swiglu, &mut gu_dn.1, live_n)" in rust
    assert "    (post.0, dn_qkv.0, dn_qkv.1)" in rust
    assert "Convert::" not in rust

    from dataclasses import replace

    bad_opts = replace(
        opts,
        prepend_begins={
            "quant_o": (
                BeginStmt(
                    bind="post_w",
                    state_bind="_post_s",
                    path="post_norm",
                    context="Tdma",
                    transfer="Tdma",
                    args=["missing_var"],
                ),
            )
        },
    )
    with pytest.raises(fos.SsaError, match="undefined variable 'missing_var'"):
        fos.build_schedule_ir(prog, sol, opts=bad_opts)


def test_opaque_dm_leaves_folds_nested_for_branch_noop_converts_cli_e2e() -> None:
    """Nested For/Branch self-identity Noop converts fold to 0 maps; real carries stay."""
    from furiosa_opt_scheduler.search.codegen.convert_fold import fold_opaque_dm_converts

    m0 = ScheduleMapping(
        name="MapZero", sequence="1", chip="1", cluster="1", slice="1", in_slice="1"
    )
    m1 = ScheduleMapping(
        name="MapOne", sequence="1", chip="1", cluster="2", slice="16", in_slice="64"
    )
    nested = ScheduleIr(
        fn_name="nested_for_branch_fold",
        model_type="StepModel",
        state_type="StepState",
        result_type="StepOut",
        params=[
            ScheduleParam(name="x", ty="&StepIn"),
            ScheduleParam(name="use_fast", ty="bool"),
        ],
        mappings=[m0, m1],
        stmts=[
            RunStmt(
                bind="init_a",
                path="entry_a",
                context="Main",
                transfer="Noop",
                quantization="Fp8",
                state_expr="&mut *state",
                args=["x"],
            ),
            RunStmt(
                bind="init_b",
                path="entry_b",
                context="Main",
                transfer="Noop",
                quantization="Fp8",
                state_expr="&mut *state",
                args=["x"],
            ),
            ConvertStmt(
                bind="mut acc_a",
                from_map="MapZero",
                to_map="MapZero",
                transfer="Noop",
                arg="init_a",
            ),
            ConvertStmt(
                bind="mut acc_b",
                from_map="MapZero",
                to_map="MapZero",
                transfer="Noop",
                arg="init_b",
            ),
            ConvertStmt(
                bind="mut inv_slot", from_map="MapZero", to_map="MapZero", transfer="Noop", arg="x"
            ),
            ForStmt(
                var="layer",
                bound="4",
                body=[
                    ConvertStmt(
                        bind="in_a",
                        from_map="MapZero",
                        to_map="MapOne",
                        transfer="Tdma",
                        arg="acc_a",
                    ),
                    ConvertStmt(
                        bind="mut br_out",
                        from_map="MapOne",
                        to_map="MapOne",
                        transfer="Noop",
                        arg="in_a",
                    ),
                    BranchStmt(
                        cond="use_fast",
                        then_body=[
                            ConvertStmt(
                                bind="t_in",
                                from_map="MapOne",
                                to_map="MapOne",
                                transfer="Noop",
                                arg="br_out",
                            ),
                            RunStmt(
                                bind="fast_a",
                                path="fast_block",
                                context="Main",
                                transfer="Noop",
                                quantization="Fp8",
                                state_expr="&mut *state",
                                args=["&t_in", "&inv_slot"],
                            ),
                            ConvertStmt(
                                bind="br_out",
                                assign=True,
                                from_map="MapOne",
                                to_map="MapOne",
                                transfer="Noop",
                                arg="fast_a",
                            ),
                            ConvertStmt(
                                bind="inv_slot",
                                assign=True,
                                from_map="MapZero",
                                to_map="MapZero",
                                transfer="Noop",
                                arg="x",
                            ),
                        ],
                        else_body=[
                            ConvertStmt(
                                bind="e_in",
                                from_map="MapOne",
                                to_map="MapOne",
                                transfer="Noop",
                                arg="br_out",
                            ),
                            RunStmt(
                                bind="slow_a",
                                path="slow_block",
                                context="Main",
                                transfer="Noop",
                                quantization="Fp8",
                                state_expr="&mut *state",
                                args=["&e_in", "&inv_slot"],
                            ),
                            ConvertStmt(
                                bind="br_out",
                                assign=True,
                                from_map="MapOne",
                                to_map="MapOne",
                                transfer="Noop",
                                arg="slow_a",
                            ),
                            ConvertStmt(
                                bind="inv_slot",
                                assign=True,
                                from_map="MapZero",
                                to_map="MapZero",
                                transfer="Noop",
                                arg="inv_slot",
                            ),
                        ],
                    ),
                    RunStmt(
                        bind="next_b",
                        path="tail_b",
                        context="Main",
                        transfer="Noop",
                        quantization="Fp8",
                        state_expr="&mut *state",
                        args=["&acc_b", "&br_out"],
                    ),
                    ConvertStmt(
                        bind="acc_a",
                        assign=True,
                        from_map="MapOne",
                        to_map="MapZero",
                        transfer="Tdma",
                        arg="br_out",
                    ),
                    ConvertStmt(
                        bind="acc_b",
                        assign=True,
                        from_map="MapZero",
                        to_map="MapZero",
                        transfer="Noop",
                        arg="next_b",
                    ),
                    ConvertStmt(
                        bind="inv_slot",
                        assign=True,
                        from_map="MapZero",
                        to_map="MapZero",
                        transfer="Noop",
                        arg="inv_slot",
                    ),
                ],
            ),
        ],
        result="(acc_a, acc_b)",
    )
    folded = fold_opaque_dm_converts(nested)
    assert not verify_schedule_ir(folded)
    assert not any(isinstance(s, ConvertStmt) for s in collect_all_stmts(folded.stmts))
    assert not folded.mappings

    core_cli = find_core_cli()
    assert core_cli is not None, "furiosa-opt-core CLI binary must be available for E2E check"
    rust = fos.emit_rust_via_core_cli(folded, core_cli=core_cli)
    assert rust.startswith("// @generated by furiosa-opt-core")
    assert "pub fn nested_for_branch_fold(" in rust
    assert "is_legal_convert" not in rust
    assert "impl Mapping for" not in rust
    assert "init_a = model.fast_block.forward(" in rust
    assert "init_a = model.slow_block.forward(" in rust
    assert "init_b = model.tail_b.forward(" in rust

    preserved = ScheduleIr(
        fn_name="preserve_real_carry",
        model_type="StepModel",
        state_type="StepState",
        result_type="StepOut",
        params=[
            ScheduleParam(name="x", ty="&StepIn"),
            ScheduleParam(name="alt", ty="&StepIn"),
            ScheduleParam(name="cond", ty="bool"),
        ],
        mappings=[m0],
        stmts=[
            RunStmt(
                bind="shared",
                path="entry",
                context="Main",
                transfer="Noop",
                quantization="Fp8",
                state_expr="&mut *state",
                args=["x"],
            ),
            ConvertStmt(
                bind="mut j", from_map="MapZero", to_map="MapZero", transfer="Noop", arg="shared"
            ),
            BranchStmt(
                cond="cond",
                then_body=[
                    RunStmt(
                        bind="upd",
                        path="branch_op",
                        context="Main",
                        transfer="Noop",
                        quantization="Fp8",
                        state_expr="&mut *state",
                        args=["&shared"],
                    ),
                    ConvertStmt(
                        bind="j",
                        assign=True,
                        from_map="MapZero",
                        to_map="MapZero",
                        transfer="Noop",
                        arg="upd",
                    ),
                ],
                else_body=[
                    ConvertStmt(
                        bind="j",
                        assign=True,
                        from_map="MapZero",
                        to_map="MapZero",
                        transfer="Noop",
                        arg="shared",
                    ),
                ],
            ),
            ConvertStmt(
                bind="mut carry", from_map="MapZero", to_map="MapZero", transfer="Noop", arg="x"
            ),
            ForStmt(
                var="_k",
                bound="2",
                body=[
                    ConvertStmt(
                        bind="carry",
                        assign=True,
                        from_map="MapZero",
                        to_map="MapZero",
                        transfer="Noop",
                        arg="alt",
                    ),
                ],
            ),
            RunStmt(
                bind="out",
                path="combine",
                context="Main",
                transfer="Noop",
                quantization="Fp8",
                state_expr="&mut *state",
                args=["&shared", "&j", "&carry"],
            ),
        ],
        result="out",
    )
    folded_p = fold_opaque_dm_converts(preserved)
    assert not verify_schedule_ir(folded_p)
    for_stmts = [s for s in folded_p.stmts if isinstance(s, ForStmt)]
    assert len(for_stmts) == 1
    assert any(
        isinstance(s, ConvertStmt) and s.assign is True and s.bind == "carry" and s.arg == "alt"
        for s in for_stmts[0].body
    )
    rust_p = fos.emit_rust_via_core_cli(folded_p, core_cli=core_cli)
    assert "pub fn preserve_real_carry(" in rust_p
    assert "carry = alt;" in rust_p
