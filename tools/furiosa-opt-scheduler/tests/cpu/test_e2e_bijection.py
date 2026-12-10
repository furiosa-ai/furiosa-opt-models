"""End-to-end Rust <-> Python proofs for ScheduleIr -> furiosa-opt-core and real catalog blocks."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from furiosa_opt_scheduler import api
from furiosa_opt_scheduler.cli import main as cli_main
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    emit_rust_via_core_cli,
    parse_schedule_json,
)
from furiosa_opt_scheduler.search.proof.cert import certificate_from_json

REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SCHEDULE_DIR = REPO_ROOT / "crates/furiosa-opt-models/src/schedule"
CATALOG_RS = SCHEDULE_DIR / "generated/catalog.rs"
DEEPSEEK_V4_RS = REPO_ROOT / "crates/furiosa-opt-models/src/models/decoder/attention/deepseek_v4.rs"

EXPECTED_SCHEMA: dict[str, list[str]] = {
    "Context": ["Main", "Sub", "Tdma", "Pdma"],
    "Quantization": ["Bf16", "Fp8", "Nvfp4"],
    "Transfer": ["Noop", "Switch", "Tdma", "Pdma", "Hbm"],
    "Mapping": ["Sequence", "Chip", "Cluster", "Slice", "InSlice"],
    "Method": ["context", "transfer", "quantization"],
}

EXPECTED_CATALOG_FAMILIES: tuple[str, ...] = (
    "dense_bf16_decoder",
    "dense_fp8_tp2_decoder",
    "nvfp4_sandwich_decoder",
    "audio_snake_codec",
    "hybrid_gated_delta_decoder",
    "hybrid_hyper_moe_tp4",
    "hybrid_grouped_moe_tp2",
    "compressed_latent_hyper_moe",
    "adaptive_diffusion_block",
    "sparse_moe_decoder",
)

BANNED_SCHEDULE_TOKENS: tuple[str, ...] = (
    "trait Schedule",
    "trait Order",
    "Val<",
    "OpSchedule",
    "RegimeRow",
    "SpaceMap",
    "UnrollPolicy",
    "MemoryLevel",
    "SequenceMapping",
    "enum Engine",
    "struct Scheduled",
    "struct TransferStep",
    "struct Leaf<",
)


@dataclass(frozen=True, slots=True)
class ProbeEnv:
    probe_bin: Path
    core_bin: Path
    core_rlib: Path
    models_rlib: Path
    deps_dir: Path


@pytest.fixture(scope="session")
def probe_env() -> ProbeEnv:
    env = {**os.environ, "RUSTFLAGS": '-Znext-solver=globally --cfg backend="npu"'}
    cmd = [
        "cargo",
        "build",
        "-p",
        "furiosa-opt-core",
        "-p",
        "furiosa-opt-models",
        "--lib",
        "--bins",
        "--example",
        "schedule_probe",
        "--message-format=json",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.fail(f"cargo build workspace artifacts failed:\n{proc.stderr}")
    probe_bin: Path | None = None
    core_bin: Path | None = None
    core_rlib: Path | None = None
    models_rlib: Path | None = None
    for line in proc.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        target = msg.get("target", {})
        name = target.get("name")
        kinds = target.get("kind", [])
        if name == "schedule_probe" and msg.get("executable"):
            probe_bin = Path(msg["executable"])
        if (
            name in ("furiosa-opt-core", "furiosa_opt_core")
            and "bin" in kinds
            and msg.get("executable")
        ):
            core_bin = Path(msg["executable"])
        if name in ("furiosa-opt-core", "furiosa_opt_core") and "lib" in kinds:
            rlibs = [Path(f) for f in msg.get("filenames", []) if f.endswith(".rlib")]
            core_rlib = rlibs[0] if rlibs else None
        if name in ("furiosa-opt-models", "furiosa_opt_models") and "lib" in kinds:
            rlibs = [Path(f) for f in msg.get("filenames", []) if f.endswith(".rlib")]
            models_rlib = rlibs[0] if rlibs else None
    assert probe_bin is not None and probe_bin.is_file()
    assert core_bin is not None and core_bin.is_file()
    assert core_rlib is not None and core_rlib.is_file()
    assert models_rlib is not None and models_rlib.is_file()
    deps_dir = models_rlib.parent / "deps"
    assert deps_dir.is_dir()
    return ProbeEnv(
        probe_bin=probe_bin,
        core_bin=core_bin,
        core_rlib=core_rlib,
        models_rlib=models_rlib,
        deps_dir=deps_dir,
    )


def _run_bin(bin_path: Path, *args: str, stdin: str | None = None) -> str:
    proc = subprocess.run(
        [str(bin_path), *args],
        cwd=REPO_ROOT,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{bin_path.name} {args} failed:\n{proc.stderr}"
    return proc.stdout


def _compile_plain_rust(env: ProbeEnv, rs_path: Path, out_rlib: Path) -> None:
    cmd = [
        "rustc",
        "--edition=2024",
        "--crate-type=lib",
        "-D",
        "warnings",
        "-Znext-solver=globally",
        "--cfg",
        'backend="npu"',
        "-L",
        f"dependency={env.deps_dir}",
        "--extern",
        f"furiosa_opt_core={env.core_rlib}",
        "--extern",
        f"furiosa_opt_models={env.models_rlib}",
        "-o",
        str(out_rlib),
        str(rs_path),
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"rustc failed on {rs_path}:\n{proc.stderr}"


def _rust_pure_loc(lines: list[str]) -> int:
    return sum(1 for line in lines if (s := line.strip()) and not s.startswith("//"))


def _extract_fn_pure_loc(src: str, fn_name: str) -> int:
    lines = src.splitlines()
    marker = f"pub fn {fn_name}<"
    start = next((i for i, line in enumerate(lines) if line.startswith(marker)), None)
    assert start is not None, f"missing catalog function `{fn_name}` in {CATALOG_RS}"
    depth = 0
    seen_brace = False
    end = start
    for idx in range(start, len(lines)):
        depth += lines[idx].count("{") - lines[idx].count("}")
        if lines[idx].count("{") > 0:
            seen_brace = True
        if seen_brace and depth == 0:
            end = idx + 1
            break
    assert seen_brace and depth == 0, f"unclosed function `{fn_name}` in {CATALOG_RS}"
    return _rust_pure_loc(lines[start:end])


def test_proof1_minimal_two_concept_schema_and_no_edsl_bloat(probe_env: ProbeEnv) -> None:
    """Proof 1: Rust schedule::algebra and furiosa-opt-core export only the two-concept schema."""
    assert json.loads(_run_bin(probe_env.probe_bin, "--schema")) == EXPECTED_SCHEMA
    assert json.loads(_run_bin(probe_env.core_bin, "--schema")) == EXPECTED_SCHEMA

    for rs_file in SCHEDULE_DIR.rglob("*.rs"):
        text = rs_file.read_text(encoding="utf-8")
        for token in BANNED_SCHEDULE_TOKENS:
            assert token not in text, f"banned token `{token}` found in {rs_file}"

    for deleted in ("tagless.rs", "trace.rs", "bridge.rs"):
        assert not (SCHEDULE_DIR / deleted).exists(), f"{deleted} must remain deleted"


def test_proof2_visa_fixtures_solve_and_schedule_ir_pipes_to_core_cli(
    probe_env: ProbeEnv, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Proof 2: real --dump-visa fixtures solve -> ScheduleIr -> furiosa-opt-core -> TCB + IV."""
    for fixture_name in ("matmul_4096.visa.json", "loop_branch_kernel.visa.json"):
        visa_path = FIXTURES / fixture_name
        sched_path = tmp_path / f"{visa_path.stem}.schedule.json"
        cert_path = tmp_path / f"{visa_path.stem}.cert.json"

        rc = cli_main(
            [
                "solve",
                str(visa_path),
                "--exact",
                "--emit-schedule",
                str(sched_path),
                "--emit-cert",
                str(cert_path),
                "--json",
            ]
        )
        assert rc == 0
        solve_out = json.loads(capsys.readouterr().out)
        assert solve_out["verified"] is True and solve_out["lower_bound_us"] > 0.0

        sched_ir = parse_schedule_json(sched_path.read_text(encoding="utf-8"))
        emitted_rust = emit_rust_via_core_cli(sched_ir, cli_path=probe_env.core_bin)
        assert "impl Mapping for " in emitted_rust
        assert ".forward(device, Method::<{" in emitted_rust
        assert "Val<" not in emitted_rust and "Leaf<" not in emitted_rust

        reloaded_prog = api.load(api.Source(visa_path))
        cert = certificate_from_json(cert_path.read_text(encoding="utf-8"))
        spec = api.SearchSpec()
        tcb_verdict = api.verify(reloaded_prog, cert, spec)
        assert tcb_verdict.verified is True

        sol = api.solve(reloaded_prog, spec)
        iv_bound = api.prove_interval_bounds(reloaded_prog, sol, spec)
        assert iv_bound.verified is True
        assert iv_bound.l_phys_us <= iv_bound.nominal_lb_us <= iv_bound.nominal_ub_us
        assert iv_bound.nominal_ub_us <= iv_bound.u_phys_us


def test_proof3_ten_catalog_families_and_deepseek_v4_under_loc_ceiling(
    probe_env: ProbeEnv,
) -> None:
    """Proof 3: all 10 catalog families and DeepSeek-V4 catalog stay compact plain Rust."""
    listed = tuple(_run_bin(probe_env.probe_bin, "--list-catalog").splitlines())
    assert listed == EXPECTED_CATALOG_FAMILIES

    catalog_src = CATALOG_RS.read_text(encoding="utf-8")
    assert "for _ in 0.." in catalog_src
    assert ".forward(device," in catalog_src
    assert _rust_pure_loc(catalog_src.splitlines()) <= 240

    for family in EXPECTED_CATALOG_FAMILIES:
        fn_loc = _extract_fn_pure_loc(catalog_src, family)
        assert 0 < fn_loc < 40, f"{family} pure LOC {fn_loc} must be compact plain Rust"

    assert DEEPSEEK_V4_RS.is_file()
    assert len(DEEPSEEK_V4_RS.read_text(encoding="utf-8").splitlines()) < 500


def test_proof4_furiosa_opt_core_cli_emits_schema_and_plain_rust(probe_env: ProbeEnv) -> None:
    """Proof 4: furiosa-opt-core CLI accepts both ScheduleSpec and ScheduleIr JSON."""
    assert json.loads(_run_bin(probe_env.core_bin, "--schema")) == EXPECTED_SCHEMA

    payload = json.dumps(
        {
            "fn_name": "cli_step",
            "model_type": "Model",
            "state_type": "State",
            "params": [{"name": "x", "ty": "H"}],
            "mappings": [
                {
                    "name": "DmAct",
                    "sequence": "1",
                    "chip": "1",
                    "cluster": "2",
                    "slice": "256",
                    "in_slice": "256",
                }
            ],
            "stmts": [
                {
                    "kind": "Run",
                    "bind": "y",
                    "path": "attn",
                    "context": "Main",
                    "transfer": "Noop",
                    "quantization": "Fp8",
                    "state_expr": "state",
                    "args": ["x"],
                }
            ],
            "result": "y",
        }
    )
    out_default = _run_bin(probe_env.core_bin, stdin=payload)
    out_subcmd = _run_bin(probe_env.core_bin, "schedule-rust", stdin=payload)
    assert out_default == out_subcmd
    assert "impl Mapping for DmAct" in out_default
    assert "Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>" in out_default


def test_proof5_vertical_slice_real_catalog_block_zero_dummy_leaf(
    probe_env: ProbeEnv, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Proof 5: Full vertical slice on real catalog leaves -> rustc -D warnings -> TCB + IV."""
    visa_path = FIXTURES / "matmul_4096.visa.json"
    sched_path = tmp_path / "vertical_slice.schedule.json"
    cert_path = tmp_path / "vertical_slice.cert.json"

    rc = cli_main(
        [
            "solve",
            str(visa_path),
            "--exact",
            "--emit-schedule",
            str(sched_path),
            "--emit-cert",
            str(cert_path),
            "--json",
        ]
    )
    assert rc == 0
    solve_out = json.loads(capsys.readouterr().out)
    assert solve_out["verified"] is True

    sched_ir = parse_schedule_json(sched_path.read_text(encoding="utf-8"))
    tu_op = next(op for op in sched_ir.ops if op.context == "Main" and op.quantization == "Fp8")
    dma_op = next(op for op in sched_ir.ops if op.context == "Tdma")

    catalog_spec = {
        "fn_name": "transformer_mlp_block",
        "model_type": "CatalogBlock",
        "state_type": "()",
        "result_type": "HbmHidden",
        "params": [{"name": "x", "ty": "&HbmHidden"}],
        "mappings": [
            {
                "name": "HbmHiddenMap",
                "sequence": str(dma_op.mapping.tile_rows),
                "chip": str(dma_op.mapping.chip),
                "cluster": "1",
                "slice": "1",
                "in_slice": "64",
            },
            {
                "name": "DmContractionMap",
                "sequence": str(tu_op.mapping.tile_rows),
                "chip": str(tu_op.mapping.chip),
                "cluster": str(tu_op.mapping.cluster),
                "slice": str(tu_op.mapping.pe * tu_op.mapping.slice_factor),
                "in_slice": str(max(1, tu_op.mapping.sram_pages) * 64),
            },
        ],
        "stmts": [
            {
                "kind": "Run",
                "bind": "normed",
                "path": "norm",
                "context": "Sub",
                "transfer": "Noop",
                "quantization": "Bf16",
                "state_expr": "state",
                "args": ["x"],
            },
            {
                "kind": "Convert",
                "bind": "staged",
                "from_map": "HbmHiddenMap",
                "to_map": "DmContractionMap",
                "transfer": dma_op.transfer,
                "arg": "&normed",
            },
            {
                "kind": "Run",
                "bind": "up_out",
                "path": "up",
                "context": tu_op.context,
                "transfer": tu_op.transfer,
                "quantization": tu_op.quantization,
                "state_expr": "state",
                "args": ["staged"],
            },
            {
                "kind": "Run",
                "bind": "act_out",
                "path": "act",
                "context": "Sub",
                "transfer": "Noop",
                "quantization": "Bf16",
                "state_expr": "state",
                "args": ["&up_out"],
            },
            {
                "kind": "Run",
                "bind": "down_out",
                "path": "down",
                "context": tu_op.context,
                "transfer": tu_op.transfer,
                "quantization": tu_op.quantization,
                "state_expr": "state",
                "args": ["&act_out"],
            },
            {
                "kind": "Run",
                "bind": "residual",
                "path": "add",
                "context": "Sub",
                "transfer": "Noop",
                "quantization": "Bf16",
                "state_expr": "state",
                "args": ["x", "&down_out"],
            },
            {
                "kind": "Convert",
                "bind": "to_hbm",
                "from_map": "DmContractionMap",
                "to_map": "HbmHiddenMap",
                "transfer": "Tdma",
                "arg": "residual",
            },
            {
                "kind": "Run",
                "bind": "synced",
                "path": "sync",
                "context": "Pdma",
                "transfer": "Pdma",
                "quantization": "Bf16",
                "state_expr": "state",
                "args": ["to_hbm"],
            },
        ],
        "result": "synced",
    }

    emitted_rust = _run_bin(probe_env.core_bin, stdin=json.dumps(catalog_spec))
    assert "impl Mapping for HbmHiddenMap" in emitted_rust
    assert "impl Mapping for DmContractionMap" in emitted_rust
    assert "is_legal_convert::<HbmHiddenMap, DmContractionMap>" in emitted_rust
    assert "model.up.forward(device, Method::<{ Context::Main }" in emitted_rust
    assert "Val<" not in emitted_rust and "Leaf<" not in emitted_rust

    real_crate = tmp_path / "vertical_slice_real_catalog.rs"
    real_crate.write_text(
        f"""
{emitted_rust}

use furiosa_opt_models::ops::collective::AllReduce;
use furiosa_opt_models::ops::linear::Linear;
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::activation::Silu;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::tensor::form::grouped::Grouped;
use furiosa_opt_models::tensor::parallel::{{Chip, Parallel}};

axes![Rows = 256, Hidden = 2048, Inter = 4096];

pub type HbmHidden = HbmTensor<bf16, Chip, m![Rows, Hidden]>;

pub struct CatalogBlock {{
    pub norm: RmsNorm<Hidden>,
    pub up: Linear<Hidden, Inter, Chip, Grouped<Hidden, Inter, Chip>>,
    pub act: Silu,
    pub down: Linear<Inter, Hidden, Chip, Grouped<Inter, Hidden, Chip>>,
    pub add: Add,
    pub sync: AllReduce<Parallel<1>>,
}}
""",
        encoding="utf-8",
    )
    _compile_plain_rust(probe_env, real_crate, tmp_path / "libvertical_slice_real_catalog.rlib")

    reloaded = api.load(api.Source(visa_path))
    cert = certificate_from_json(cert_path.read_text(encoding="utf-8"))
    spec = api.SearchSpec()
    tcb = api.verify(reloaded, cert, spec)
    iv = api.prove_interval_bounds(reloaded, api.solve(reloaded, spec), spec)
    assert tcb.verified is True
    assert iv.verified is True
