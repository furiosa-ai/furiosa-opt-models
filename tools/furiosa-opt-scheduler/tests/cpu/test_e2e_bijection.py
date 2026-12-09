"""End-to-end Rust <-> Python proofs for schema parity, solve->emit->rustc, and Trace bijection."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from furiosa_opt_scheduler.cli import main as cli_main
from furiosa_opt_scheduler.search.codegen.algebra import (
    ConvertStmt,
    EachStmt,
    Engine,
    Mapping,
    MemoryLevel,
    Method,
    ParamBinding,
    Quantization,
    RunStmt,
    ScheduleBlock,
    SequenceMapping,
    Transfer,
)
from furiosa_opt_scheduler.search.codegen.bijection import (
    parse_block,
    parse_json_object,
    verify_rust_schema,
    verify_trace_bijection,
)
from furiosa_opt_scheduler.search.codegen.lower import typecheck_schedule
from furiosa_opt_scheduler.search.codegen.rust_emit import emit_tagless_schedule

REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
BANNED_NAMES = ("OpSchedule", "RegimeRow", "SpaceMap", "UnrollPolicy")

M_HBM_IO = Mapping(MemoryLevel.Hbm, 1, 1, 4, 32, SequenceMapping(64, 1), 0)
M_DM_ACT = Mapping(MemoryLevel.Dm, 1, 2, 4, 32, SequenceMapping(64, 2), 6)
M_TRF_PROJ = Mapping(MemoryLevel.Trf, 1, 2, 4, 64, SequenceMapping(64, 2), 8)
M_DM_ATTN = Mapping(MemoryLevel.Dm, 1, 2, 4, 16, SequenceMapping(64, 2), 4)
M_DM_MOE = Mapping(MemoryLevel.Dm, 4, 2, 4, 32, SequenceMapping(64, 2), 8)
M_DM_DIFF = Mapping(MemoryLevel.Dm, 1, 2, 4, 32, SequenceMapping(128, 2), 10)
M_TRF_NVFP4 = Mapping(MemoryLevel.Trf, 1, 2, 4, 64, SequenceMapping(128, 3), 6)

MAIN_BF16 = Method(Engine.Main, Quantization.Bf16)
MAIN_FP8 = Method(Engine.Main, Quantization.Fp8)
MAIN_NVFP4 = Method(Engine.Main, Quantization.Nvfp4)
SUB_BF16 = Method(Engine.Sub, Quantization.Bf16)
PDMA_BF16 = Method(Engine.Pdma, Quantization.Bf16)


@dataclass(frozen=True, slots=True)
class ProbeEnv:
    probe_bin: Path
    models_rlib: Path
    deps_dir: Path


@pytest.fixture(scope="session")
def probe_env() -> ProbeEnv:
    env = {**os.environ, "RUSTFLAGS": '-Znext-solver=globally --cfg backend="npu"'}
    cmd = [
        "cargo",
        "build",
        "-p",
        "furiosa-opt-models",
        "--lib",
        "--example",
        "schedule_probe",
        "--message-format=json",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.fail(f"cargo build schedule_probe failed:\n{proc.stderr}")
    probe_bin: Path | None = None
    models_rlib: Path | None = None
    for line in proc.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        target = msg.get("target", {})
        if target.get("name") == "schedule_probe" and msg.get("executable"):
            probe_bin = Path(msg["executable"])
        if target.get("name") == "furiosa_opt_models" and "lib" in target.get("kind", []):
            rlibs = [Path(f) for f in msg.get("filenames", []) if f.endswith(".rlib")]
            models_rlib = rlibs[0] if rlibs else None
    assert probe_bin is not None and probe_bin.is_file()
    assert models_rlib is not None and models_rlib.is_file()
    deps_dir = models_rlib.parent / "deps"
    assert deps_dir.is_dir()
    return ProbeEnv(probe_bin=probe_bin, models_rlib=models_rlib, deps_dir=deps_dir)


def _run_probe(probe_bin: Path, *args: str) -> str:
    proc = subprocess.run(
        [str(probe_bin), *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"schedule_probe {args} failed: {proc.stderr}"
    return proc.stdout


def _compile_emitted_rust(env: ProbeEnv, rs_path: Path, out_rlib: Path) -> None:
    cmd = [
        "rustc",
        "--edition=2024",
        "--crate-type=lib",
        "-Znext-solver=globally",
        "-L",
        f"dependency={env.deps_dir}",
        "--extern",
        f"furiosa_opt_models={env.models_rlib}",
        "-o",
        str(out_rlib),
        str(rs_path),
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"rustc failed on {rs_path}:\n{proc.stderr}"


def _build_family_block(
    fn_name: str,
    head: tuple[str, Mapping, Method],
    loop_spec: tuple[str, int, tuple[tuple[str, Mapping, Method] | tuple[Mapping, Transfer], ...]],
    tail: tuple[str, Mapping, Method],
) -> ScheduleBlock:
    loop_axis, loop_count, loop_steps = loop_spec
    stmts: list[RunStmt | ConvertStmt | EachStmt] = [
        RunStmt("v0", head[0], head[1], head[2], ("x",))
    ]
    body_stmts: list[RunStmt | ConvertStmt] = []
    cur, nid = "v2", 3
    for step in loop_steps:
        bind, nid = f"v{nid}", nid + 1
        if len(step) == 2:
            body_stmts.append(ConvertStmt(bind, step[0], step[1], cur))
        else:
            body_stmts.append(RunStmt(bind, step[0], step[1], step[2], (cur,)))
        cur = bind
    each_bind, conv_bind, tail_bind = f"v{nid}", f"v{nid + 1}", f"v{nid + 2}"
    body_blk = ScheduleBlock(loop_axis, (), tuple(body_stmts), cur)
    stmts.append(EachStmt(each_bind, loop_axis, loop_count, "v0", "i1", "v2", body_blk))
    stmts.append(ConvertStmt(conv_bind, M_HBM_IO, Transfer.Tdma, each_bind))
    stmts.append(RunStmt(tail_bind, tail[0], tail[1], tail[2], (conv_bind,)))
    return ScheduleBlock(fn_name, (ParamBinding("x", M_HBM_IO),), tuple(stmts), tail_bind)


EXPECTED_FAMILIES: dict[str, ScheduleBlock] = {
    "dense_decoder": _build_family_block(
        "dense_decoder",
        ("rms_norm", M_DM_ACT, SUB_BF16),
        (
            "layers",
            32,
            (
                ("qkv_proj", M_TRF_PROJ, MAIN_FP8),
                (M_DM_ATTN, Transfer.Switch),
                ("gqa_attend", M_DM_ATTN, MAIN_BF16),
                (M_DM_ACT, Transfer.Switch),
                ("out_proj", M_DM_ACT, MAIN_FP8),
                ("swiglu_mlp", M_DM_ACT, MAIN_FP8),
            ),
        ),
        ("lm_head", M_HBM_IO, MAIN_BF16),
    ),
    "hybrid_recurrent_moe": _build_family_block(
        "hybrid_recurrent_moe",
        ("rms_norm", M_DM_ACT, SUB_BF16),
        (
            "hybrid_layers",
            24,
            (
                ("gdn_recurrence", M_DM_ATTN, MAIN_BF16),
                (M_DM_ACT, Transfer.Switch),
                ("gqa_attend", M_DM_ACT, MAIN_BF16),
                ("hc_mix", M_DM_ACT, SUB_BF16),
                ("moe_route", M_DM_ACT, SUB_BF16),
                (M_DM_MOE, Transfer.Pdma),
                ("moe_experts", M_DM_MOE, MAIN_FP8),
                (M_DM_ACT, Transfer.Pdma),
            ),
        ),
        ("lm_head", M_HBM_IO, MAIN_FP8),
    ),
    "compressed_latent_moe": _build_family_block(
        "compressed_latent_moe",
        ("rms_norm", M_DM_ACT, SUB_BF16),
        (
            "mla_layers",
            32,
            (
                ("kv_compress", M_TRF_PROJ, MAIN_FP8),
                (M_DM_ATTN, Transfer.Switch),
                ("mla_attend", M_DM_ATTN, MAIN_BF16),
                ("mhc_residual", M_DM_ACT, SUB_BF16),
                (M_DM_MOE, Transfer.Pdma),
                ("moe_dispatch", M_DM_MOE, PDMA_BF16),
                ("moe_combine", M_DM_ACT, MAIN_FP8),
            ),
        ),
        ("lm_head", M_HBM_IO, MAIN_FP8),
    ),
    "adaptive_diffusion_block": _build_family_block(
        "adaptive_diffusion_block",
        ("ada_layer_norm", M_DM_DIFF, SUB_BF16),
        (
            "diffusion_blocks",
            16,
            (
                ("self_attn", M_DM_ATTN, MAIN_BF16),
                (M_DM_DIFF, Transfer.Switch),
                ("cross_attn", M_DM_DIFF, MAIN_BF16),
                ("gated_ffn", M_DM_DIFF, MAIN_FP8),
            ),
        ),
        ("final_proj", M_HBM_IO, MAIN_BF16),
    ),
    "nvfp4_decoder": _build_family_block(
        "nvfp4_decoder",
        ("rms_norm", M_DM_ACT, SUB_BF16),
        (
            "nvfp4_layers",
            32,
            (
                ("qkv_nvfp4", M_TRF_NVFP4, MAIN_NVFP4),
                (M_DM_ATTN, Transfer.Switch),
                ("gqa_attend", M_DM_ATTN, MAIN_BF16),
                (M_DM_ACT, Transfer.Switch),
                ("out_nvfp4", M_DM_ACT, MAIN_NVFP4),
                ("swiglu_nvfp4", M_DM_ACT, MAIN_NVFP4),
            ),
        ),
        ("lm_head_fp8", M_HBM_IO, MAIN_FP8),
    ),
}


def test_proof1_rust_schema_matches_python_single_source_of_truth(probe_env: ProbeEnv) -> None:
    """Proof 1: Rust schedule::algebra::schema_json() matches Python SCHEMA_MANIFEST 100%."""
    rust_schema = _run_probe(probe_env.probe_bin, "--schema")
    res = verify_rust_schema(rust_schema)
    assert res.matched is True, res.reason
    assert not res.missing_types and not res.extra_types and not res.diffs

    drifted = json.loads(rust_schema)
    drifted["Transfer"] = ["Noop", "Switch", "Tdma", "Pdma", "DriftedBus"]
    bad = verify_rust_schema(json.dumps(drifted))
    assert bad.matched is False and any(d.type_name == "Transfer" for d in bad.diffs)


def test_proof2_visa_solve_emit_and_real_rustc_compile(
    probe_env: ProbeEnv, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Proof 2: real --dump-visa fixtures solve, emit tagless-final Rust, and compile via rustc."""
    mm_visa, mm_rs = str(FIXTURES / "matmul_4096.visa.json"), tmp_path / "matmul_4096.rs"
    assert cli_main(["solve", mm_visa, "--exact", "--emit-schedule", str(mm_rs), "--json"]) == 0
    mm_out = json.loads(capsys.readouterr().out)
    assert mm_out["verified"] is True and mm_out["lower_bound_us"] > 0.0
    mm_src = mm_rs.read_text(encoding="utf-8")
    assert all(banned not in mm_src for banned in BANNED_NAMES)
    _compile_emitted_rust(probe_env, mm_rs, tmp_path / "libmatmul_4096.rlib")

    raw_lb = json.loads((FIXTURES / "loop_branch_kernel.visa.json").read_text(encoding="utf-8"))
    fn_lb = raw_lb["functions"]["kernel::loop_branch_moe"]
    fn_lb["params"][2]["Tensor"]["decl"]["shape"]["region"] = "Dram"
    lb_visa, lb_rs = tmp_path / "loop_branch_dram.visa.json", tmp_path / "loop_branch_moe.rs"
    lb_visa.write_text(json.dumps(raw_lb), encoding="utf-8")
    lb_cmd = [
        "solve",
        str(lb_visa),
        "--exact",
        "--chips",
        "4",
        "--emit-schedule",
        str(lb_rs),
        "--json",
    ]
    assert cli_main(lb_cmd) == 0
    lb_out = json.loads(capsys.readouterr().out)
    assert lb_out["verified"] is True and lb_out["lower_bound_us"] > 0.0
    lb_src = lb_rs.read_text(encoding="utf-8")
    assert 's.each("for_10", 4,' in lb_src and all(banned not in lb_src for banned in BANNED_NAMES)
    _compile_emitted_rust(probe_env, lb_rs, tmp_path / "libloop_branch_moe.rlib")


def test_proof3_five_model_families_trace_bijection_and_red_checks(probe_env: ProbeEnv) -> None:
    """Proof 3: Trace(emit(ast)) == ast across all 5 families, and drift fails loudly."""
    listed = tuple(_run_probe(probe_env.probe_bin, "--list").splitlines())
    assert listed == tuple(EXPECTED_FAMILIES.keys())

    traced_by_family: dict[str, str] = {}
    for family, expected in EXPECTED_FAMILIES.items():
        assert typecheck_schedule(expected) == expected
        traced_json = _run_probe(probe_env.probe_bin, "--trace", family)
        traced_by_family[family] = traced_json
        parsed = parse_block(parse_json_object(traced_json, family), "root")
        assert typecheck_schedule(parsed) == expected
        res = verify_trace_bijection(expected, traced_json)
        assert res.matched is True and res.mismatch_path == "", f"{family}: {res.reason}"
        assert all(banned not in emit_tagless_schedule(expected) for banned in BANNED_NAMES)

    mut_map = json.loads(traced_by_family["dense_decoder"])
    mut_map["stmts"][1]["body"]["stmts"][0]["mapping"]["slice_factor"] = 16
    bad_map = verify_trace_bijection(EXPECTED_FAMILIES["dense_decoder"], json.dumps(mut_map))
    assert bad_map.matched is False and "mapping" in bad_map.mismatch_path

    drop_conv = json.loads(traced_by_family["hybrid_recurrent_moe"])
    del drop_conv["stmts"][1]["body"]["stmts"][1]
    bad_conv = verify_trace_bijection(
        EXPECTED_FAMILIES["hybrid_recurrent_moe"], json.dumps(drop_conv)
    )
    assert bad_conv.matched is False and "stmts" in bad_conv.mismatch_path

    mut_meth = json.loads(traced_by_family["nvfp4_decoder"])
    mut_meth["stmts"][1]["body"]["stmts"][0]["method"]["quantization"] = "Bf16"
    bad_meth = verify_trace_bijection(EXPECTED_FAMILIES["nvfp4_decoder"], json.dumps(mut_meth))
    assert bad_meth.matched is False and "method" in bad_meth.mismatch_path


def test_proof4_real_module_bridge_trace_bijection_and_red_checks(
    probe_env: ProbeEnv, tmp_path: Path
) -> None:
    """Proof 4: Scheduled + TransferStep over real Module ops reifies identically to AST."""
    expected = ScheduleBlock(
        "catalog_bridge",
        (ParamBinding("x", M_HBM_IO),),
        (
            EachStmt(
                "v5",
                "layers",
                2,
                "x",
                "i0",
                "v1",
                ScheduleBlock(
                    "layers",
                    (),
                    (
                        RunStmt("v2", "rms_residual_proj", M_DM_ACT, MAIN_BF16, ("v1",)),
                        RunStmt("v3", "out_proj", M_TRF_PROJ, MAIN_FP8, ("v2",)),
                        ConvertStmt("v4", M_HBM_IO, Transfer.Tdma, "v3"),
                    ),
                    "v4",
                ),
            ),
        ),
        "v5",
    )
    assert typecheck_schedule(expected) == expected

    traced_json = _run_probe(probe_env.probe_bin, "--trace-bridge")
    parsed = parse_block(parse_json_object(traced_json, "catalog_bridge"), "root")
    assert typecheck_schedule(parsed) == expected
    res = verify_trace_bijection(expected, traced_json)
    assert res.matched is True and res.mismatch_path == "", res.reason

    emitted = emit_tagless_schedule(expected)
    assert all(banned not in emitted for banned in BANNED_NAMES)
    rs_path = tmp_path / "catalog_bridge.rs"
    rs_path.write_text(emitted, encoding="utf-8")
    _compile_emitted_rust(probe_env, rs_path, tmp_path / "libcatalog_bridge.rlib")

    mut_transfer = json.loads(traced_json)
    mut_transfer["stmts"][0]["body"]["stmts"][2]["transfer"] = "Switch"
    bad = verify_trace_bijection(expected, json.dumps(mut_transfer))
    assert bad.matched is False and "transfer" in bad.mismatch_path
