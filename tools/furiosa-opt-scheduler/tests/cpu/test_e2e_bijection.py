"""End-to-end Rust <-> Python proofs for minimal two-concept schema, plain-Rust schedules, and rustc."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from furiosa_opt_scheduler.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SCHEDULE_DIR = REPO_ROOT / "crates/furiosa-opt-models/src/schedule"
CATALOG_RS = SCHEDULE_DIR / "generated/catalog.rs"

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


def _compile_plain_rust(env: ProbeEnv, rs_path: Path, out_rlib: Path) -> None:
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
    """Proof 1: Rust schedule::algebra::schema_json() exports only the minimal two-concept schema."""
    raw = _run_probe(probe_env.probe_bin, "--schema")
    parsed = json.loads(raw)
    assert parsed == EXPECTED_SCHEMA

    for rs_file in SCHEDULE_DIR.rglob("*.rs"):
        text = rs_file.read_text(encoding="utf-8")
        for token in BANNED_SCHEDULE_TOKENS:
            assert token not in text, f"banned token `{token}` found in {rs_file}"

    for deleted in ("tagless.rs", "trace.rs", "bridge.rs"):
        assert not (SCHEDULE_DIR / deleted).exists(), f"{deleted} must remain deleted"


def test_proof2_visa_fixtures_solve_and_plain_rust_schedule_compiles(
    probe_env: ProbeEnv, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Proof 2: VISA fixtures solve cleanly and plain-Rust Module+Mapping+Method schedules compile."""
    mm_visa = str(FIXTURES / "matmul_4096.visa.json")
    assert cli_main(["solve", mm_visa, "--exact", "--json"]) == 0
    mm_out = json.loads(capsys.readouterr().out)
    assert mm_out["verified"] is True and mm_out["lower_bound_us"] > 0.0

    plain_rs = tmp_path / "plain_schedule.rs"
    plain_rs.write_text(
        """
use furiosa_opt_models::Module;
use furiosa_opt_models::ops::index::convert::Convert;
use furiosa_opt_models::schedule::generated::{DmAct, DmAttn, HbmIo, MainBf16, MainFp8, SubBf16, TdmaTransfer};
use furiosa_opt_models::schedule::{Context, Method, Transfer};

pub fn run_plain_layers<H, N, A, M, S>(
    device: &mut impl Sized,
    _unused: (&N, &A, &M, &S),
    x: H,
) -> (H, Context, Transfer)
where
    N: for<'s> Module<H, SubBf16, &'s mut (), Output = H>,
    A: for<'s> Module<H, MainBf16, &'s mut (), Output = H>,
    M: for<'s> Module<H, MainFp8, &'s mut (), Output = H>,
    S: for<'s> Module<H, TdmaTransfer, &'s mut (), Output = H>,
{
    let _ = device;
    let _ = Convert::<DmAttn, DmAct, { Transfer::Switch }>::new();
    let _ = Convert::<DmAct, HbmIo, { Transfer::Tdma }>::new();
    let _ = Method::<{ Context::Main }>;
    (x, MainFp8::context(), TdmaTransfer::transfer())
}
""",
        encoding="utf-8",
    )
    _compile_plain_rust(probe_env, plain_rs, tmp_path / "libplain_schedule.rlib")


def test_proof3_ten_catalog_families_are_plain_rust_and_under_loc_ceiling(
    probe_env: ProbeEnv,
) -> None:
    """Proof 3: all 10 catalog families use plain Rust Module::forward loops and stay compact."""
    listed = tuple(_run_probe(probe_env.probe_bin, "--list-catalog").splitlines())
    assert listed == EXPECTED_CATALOG_FAMILIES

    catalog_src = CATALOG_RS.read_text(encoding="utf-8")
    assert "for _ in 0.." in catalog_src
    assert ".forward(device," in catalog_src
    assert _rust_pure_loc(catalog_src.splitlines()) <= 240

    for family in EXPECTED_CATALOG_FAMILIES:
        fn_loc = _extract_fn_pure_loc(catalog_src, family)
        assert 0 < fn_loc < 40, f"{family} pure LOC {fn_loc} must be compact plain Rust"


def test_proof4_furiosa_opt_emit_cli_emits_schema_and_plain_rust() -> None:
    """Proof 4: furiosa-opt-emit CLI exports the exact closed schema and emits plain ANF Rust."""
    schema_proc = subprocess.run(
        ["cargo", "run", "-q", "-p", "furiosa-opt-core", "--bin", "furiosa-opt-emit", "--", "--schema"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert schema_proc.returncode == 0, schema_proc.stderr
    assert json.loads(schema_proc.stdout) == EXPECTED_SCHEMA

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
    emit_proc = subprocess.run(
        ["cargo", "run", "-q", "-p", "furiosa-opt-core", "--bin", "furiosa-opt-emit"],
        cwd=REPO_ROOT,
        input=payload,
        capture_output=True,
        text=True,
        check=False,
    )
    assert emit_proc.returncode == 0, emit_proc.stderr
    assert "impl Mapping for DmAct" in emit_proc.stdout
    assert "Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>" in emit_proc.stdout
