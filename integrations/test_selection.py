"""Change-surface gating, static Rust impact graph, and inventory contracts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Final, cast

import pytest
from integrations.selection import (
    INVENTORY_PATH,
    MODELS_SRC_PREFIX,
    REPO_ROOT,
    RustGraph,
    changed_files,
    load_inventory,
    parse_models,
    select,
)

pytestmark = pytest.mark.cpu

_BINARY_RE: Final = re.compile(r"binary\(=([a-z0-9_]+)\)")
_TEST_RE: Final = re.compile(r"test\(=([a-z0-9_]+)\)")


@pytest.fixture(scope="module")
def graph() -> RustGraph:
    return RustGraph.from_root(REPO_ROOT / MODELS_SRC_PREFIX)


def _balanced_parens(expression: str) -> bool:
    depth = 0
    for ch in expression:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def test_nightly_enables_all_surfaces_and_models(graph: RustGraph) -> None:
    """Nightly enables every check, selects all 13 models, and keeps all Rust tests."""
    inventory = load_inventory()
    plan = select("nightly", inventory=inventory, graph=graph)
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (True, True, True, True, True, True)
    assert plan.models == tuple(entry.id for entry in inventory.models)
    assert len(plan.models) == 13
    assert plan.rust_exclude == ""
    assert "Qwen/Qwen3-4B" in plan.served
    assert "Qwen/Qwen3-4B-Instruct-2507" not in plan.served
    assert "Qwen/Qwen3-4B-Thinking-2507" not in plan.served
    assert "Qwen/Qwen3-Embedding-0.6B" in plan.served
    assert len(plan.served) == 11
    assert len(plan.forward_models) == 8
    assert plan.forward_filter.startswith("test(/_forward$/) & (")
    assert plan.vllm_targets == ("integrations/furiosa-opt-vllm/tests",)


def test_docs_only_skips_all_build_test_and_bench_surfaces(graph: RustGraph) -> None:
    """Pure documentation diffs disable clippy, builds, device suites, and benchmarks."""
    plan = select(
        "pr",
        changed=[
            "README.md",
            "integrations/furiosa-opt-vllm/README.md",
            "docs/design/ci.md",
            "docs/models/qwen3-8b.md",
            "docs/theme/macros.py",
            "docs/assets/furiosa.svg",
            "mkdocs.yml",
            "lychee.toml",
            "LICENSE",
            "NOTICE",
        ],
        graph=graph,
    )
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (False, False, False, False, False, False)
    assert plan.models == ()
    assert plan.models_csv == ""
    assert plan.served == ()
    assert plan.forward_models == ()
    assert plan.forward_filter == ""
    assert plan.rust_exclude == ""
    assert plan.vllm_targets == ()


def test_vllm_only_runs_python_build_and_vllm_without_rust_or_sglang(graph: RustGraph) -> None:
    """A diff confined to the vLLM plugin skips Rust and SGLang while testing all vLLM models."""
    plan = select(
        "pr",
        changed=["integrations/furiosa-opt-vllm/furiosa_opt_vllm/platform.py"],
        graph=graph,
    )
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (False, False, True, False, True, False)
    assert len(plan.models) == 13
    assert len(plan.served) == 8
    assert plan.forward_models == ()
    assert plan.forward_filter == ""
    assert plan.rust_exclude == ""
    assert plan.vllm_targets == ("integrations/furiosa-opt-vllm/tests",)


def test_sglang_only_runs_python_build_and_sglang_without_rust_or_vllm(graph: RustGraph) -> None:
    """A diff confined to the SGLang plugin skips Rust, vLLM, and serving benchmarks."""
    plan = select(
        "pr",
        changed=["integrations/furiosa-opt-sglang/furiosa_opt_sglang/platform.py"],
        graph=graph,
    )
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (False, False, True, False, False, True)
    assert len(plan.models) == 13
    assert plan.served == ()
    assert plan.forward_models == ()
    assert plan.forward_filter == ""
    assert plan.rust_exclude == ""
    assert plan.vllm_targets == ()


@pytest.mark.parametrize(
    "changed",
    [
        ["crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs"],
        ["crates/furiosa-opt-models/src/ops/linear/nvfp4/tiled/qkv.rs"],
        ["crates/furiosa-opt-models/src/ops/linear/nvfp4/tiled/mlp/mod.rs"],
        ["crates/furiosa-opt-models/src/schedule/decoder/nvfp4/mod.rs"],
        ["crates/furiosa-opt-models/src/schedule/decoder/nvfp4/prefetch.rs"],
        ["crates/furiosa-opt-engine/tests/llama31_nvfp4.rs"],
    ],
)
def test_nvfp4_only_selects_only_nvfp4_and_excludes_other_models(
    changed: list[str], graph: RustGraph
) -> None:
    """A diff confined to NVFP4 runs only Llama 3.1 NVFP4 and excludes the other 12 models."""
    inventory = load_inventory()
    plan = select("pr", changed=changed, inventory=inventory, graph=graph)
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (True, True, True, True, True, True)
    assert plan.models == ("nvidia/Llama-3.1-8B-Instruct-NVFP4",)
    assert plan.served == ("nvidia/Llama-3.1-8B-Instruct-NVFP4",)
    assert plan.forward_models == ("nvidia/Llama-3.1-8B-Instruct-NVFP4",)
    assert plan.forward_filter == "test(/_forward$/) & (test(=llama31_8b_nvfp4_forward))"
    assert plan.vllm_targets == ("integrations/furiosa-opt-vllm/tests",)
    assert "llama31_nvfp4" not in plan.rust_exclude
    for entry in inventory.models:
        if entry.id != "nvidia/Llama-3.1-8B-Instruct-NVFP4":
            for expr in entry.rust_tests:
                assert expr in plan.rust_exclude


def test_subset_served_models_select_exact_family(graph: RustGraph) -> None:
    """Family-scoped files select only the models that depend on them and deduplicate serving."""
    qwen_py = select(
        "pr",
        changed=["crates/furiosa-opt-python/src/model/qwen3.rs"],
        graph=graph,
    )
    assert len(qwen_py.models) == 9
    assert all(model.startswith("Qwen/Qwen3-") for model in qwen_py.models)
    assert qwen_py.served == (
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
    )
    assert "qwen3_" not in qwen_py.rust_exclude
    assert "binary(=llama31_nvfp4)" in qwen_py.rust_exclude

    llama_root = select(
        "pr",
        changed=["crates/furiosa-opt-models/src/models/decoder/attention/llama.rs"],
        graph=graph,
    )
    assert llama_root.models == (
        "nvidia/Llama-3.1-8B-Instruct-NVFP4",
        "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic",
        "NousResearch/Meta-Llama-3-8B",
        "mistralai/Mistral-7B-v0.3",
    )
    assert "test(=qwen3_0_6b_continues_the_prompt)" in llama_root.rust_exclude

    mistral_py = select(
        "pr",
        changed=["crates/furiosa-opt-python/src/model/mistral.rs"],
        graph=graph,
    )
    assert mistral_py.models == ("mistralai/Mistral-7B-v0.3",)
    assert mistral_py.forward_filter == "test(/_forward$/) & (test(=mistral_7b_v0_3_forward))"


@pytest.mark.parametrize(
    "changed",
    [
        ["crates/furiosa-opt-models/src/models/diffusion/flux/mod.rs"],
        ["crates/furiosa-opt-models/src/models/decoder/recurrent/mamba.rs"],
        ["crates/furiosa-opt-models/src/models/decoder/hybrid/bamba.rs"],
        ["crates/furiosa-opt-models/src/models/encoder/bge_m3.rs"],
        ["crates/furiosa-opt-models/src/models/encoder_decoder/whisper/mod.rs"],
        ["crates/furiosa-opt-models/src/models/vision_language/llava/mod.rs"],
        ["crates/furiosa-opt-models/src/models/decoder/attention/deepseek_v2.rs"],
        ["crates/furiosa-opt-engine/tests/flux.rs"],
        ["crates/furiosa-opt-engine/tests/mamba.rs"],
    ],
)
def test_non_served_models_run_only_rust_and_exclude_served_tests(
    changed: list[str], graph: RustGraph
) -> None:
    """Non-served Rust models skip Python builds and framework suites and exclude served tests."""
    inventory = load_inventory()
    plan = select("pr", changed=changed, inventory=inventory, graph=graph)
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (True, True, False, True, False, False)
    assert plan.models == ()
    assert plan.served == ()
    assert plan.forward_models == ()
    assert plan.forward_filter == ""
    assert plan.vllm_targets == ()
    assert plan.rust_exclude.startswith("not (")
    for entry in inventory.models:
        for expr in entry.rust_tests:
            assert expr in plan.rust_exclude


@pytest.mark.parametrize(
    ("changed", "expected_targets"),
    [
        (
            ["crates/furiosa-opt-models/src/models/diffusion/minimax_h3/packing.rs"],
            (
                "integrations/furiosa-opt-vllm/tests/test_minimax_h3.py",
                "integrations/furiosa-opt-vllm/tests/test_omni.py",
                "integrations/furiosa-opt-vllm/tests/test_teacache.py",
            ),
        ),
        (
            ["crates/furiosa-opt-engine/src/diffusion/minimax_h3/pipeline.rs"],
            (
                "integrations/furiosa-opt-vllm/tests/test_minimax_h3.py",
                "integrations/furiosa-opt-vllm/tests/test_omni.py",
                "integrations/furiosa-opt-vllm/tests/test_teacache.py",
            ),
        ),
        (
            ["crates/furiosa-opt-models/src/models/decoder/attention/gemma4.rs"],
            ("integrations/furiosa-opt-vllm/tests/test_multimodal.py",),
        ),
        (
            ["crates/furiosa-opt-models/src/models/vision_language/gemma4_unified.rs"],
            ("integrations/furiosa-opt-vllm/tests/test_multimodal.py",),
        ),
        (
            ["crates/furiosa-opt-engine/src/vision_language/gemma4_unified.rs"],
            ("integrations/furiosa-opt-vllm/tests/test_multimodal.py",),
        ),
    ],
)
def test_h3_and_gemma4_enable_targeted_vllm_without_sglang_or_text_models(
    changed: list[str], expected_targets: tuple[str, ...], graph: RustGraph
) -> None:
    """H3 and Gemma4 diffs run Rust plus targeted vLLM suites without SGLang or text models."""
    plan = select("pr", changed=changed, graph=graph)
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (True, True, True, True, True, False)
    assert plan.models == ()
    assert plan.served == ()
    assert plan.forward_models == ()
    assert plan.forward_filter == ""
    assert plan.vllm_targets == expected_targets
    assert plan.rust_exclude.startswith("not (")


@pytest.mark.parametrize(
    "changed",
    [
        None,
        ["crates/furiosa-opt-models/src/ops/attention/full/paged/gqa/items/mod.rs"],
        ["crates/furiosa-opt-models/src/ops/attention/full/paged/gqa/items/packed/plan.rs"],
        ["crates/furiosa-opt-models/src/ops/pointwise/add.rs"],
        ["crates/furiosa-opt-models/src/schedule/decoder/mod.rs"],
        ["crates/furiosa-opt-engine/src/decoder/mod.rs"],
        ["Cargo.lock"],
        ["docs/models/inventory.json"],
        ["docs/serving/index.md"],
        [".github/workflows/test.yml"],
    ],
)
def test_shared_core_and_missing_base_enable_all_surfaces_and_models(
    changed: list[str] | None, graph: RustGraph
) -> None:
    """Shared core files and missing base SHAs fail closed to all surfaces and all 13 models."""
    plan = select("pr", changed=changed, graph=graph)
    assert (
        plan.clippy,
        plan.build_rust,
        plan.build_python,
        plan.run_rust,
        plan.run_vllm,
        plan.run_sglang,
    ) == (True, True, True, True, True, True)
    assert len(plan.models) == 13
    assert len(plan.served) == 8
    assert len(plan.forward_models) == 8
    assert plan.rust_exclude == ""
    assert plan.vllm_targets == ("integrations/furiosa-opt-vllm/tests",)


def test_union_combines_independent_surfaces_cleanly(graph: RustGraph) -> None:
    """Docs plus one model keep that model alone; H3 plus Gemma4 union their vLLM targets."""
    docs_plus_nvfp4 = select(
        "pr",
        changed=[
            "README.md",
            "crates/furiosa-opt-models/src/ops/linear/nvfp4/tiled/qkv.rs",
        ],
        graph=graph,
    )
    assert docs_plus_nvfp4.models == ("nvidia/Llama-3.1-8B-Instruct-NVFP4",)

    h3_plus_gemma4 = select(
        "pr",
        changed=[
            "crates/furiosa-opt-models/src/models/diffusion/minimax_h3/packing.rs",
            "crates/furiosa-opt-models/src/models/decoder/attention/gemma4.rs",
        ],
        graph=graph,
    )
    assert h3_plus_gemma4.run_vllm is True
    assert h3_plus_gemma4.run_sglang is False
    assert set(h3_plus_gemma4.vllm_targets) == {
        "integrations/furiosa-opt-vllm/tests/test_minimax_h3.py",
        "integrations/furiosa-opt-vllm/tests/test_omni.py",
        "integrations/furiosa-opt-vllm/tests/test_teacache.py",
        "integrations/furiosa-opt-vllm/tests/test_multimodal.py",
    }


def test_rust_graph_ignores_cfg_test_and_comments(tmp_path: Path) -> None:
    """Comments and `#[cfg(test)]` blocks never introduce false production dependency edges."""
    _ = (tmp_path / "lib.rs").write_text("pub mod a;\npub mod b;\n")
    _ = (tmp_path / "a.rs").write_text("pub struct A;\n")
    _ = (tmp_path / "b.rs").write_text(
        "\n".join(
            [
                "// use crate::a::A;",
                "/* use crate::a::A; */",
                "#[cfg(test)]",
                "mod tests {",
                "    use crate::a::A;",
                "    fn t() { let _ = A; }",
                "}",
                "pub struct B;",
                "",
            ]
        )
    )
    synthetic = RustGraph.from_root(tmp_path)
    assert synthetic.closure("a") == frozenset({"a"})
    assert synthetic.closure("b") == frozenset({"b"})


def test_inventory_metadata_matches_repo_and_omits_model_scope(graph: RustGraph) -> None:
    """Every inventory row omits `scope` and points to real Rust modules, paths, and tests."""
    raw = cast("dict[str, object]", json.loads(INVENTORY_PATH.read_text()))
    for row in cast("list[dict[str, object]]", raw["models"]):
        assert "scope" not in row, f"{row['id']} still carries per-model scope"

    inventory = load_inventory()
    tests_dir = REPO_ROOT / "crates/furiosa-opt-engine/tests"
    for entry in inventory.models:
        assert graph.has_module(entry.rust_module), (
            f"{entry.id}: missing module {entry.rust_module}"
        )
        assert entry.paths, f"{entry.id} has no paths"
        for prefix in entry.paths:
            target = REPO_ROOT / prefix.rstrip("/")
            assert target.exists(), f"{entry.id}: missing path {prefix}"
            if prefix.endswith("/"):
                assert target.is_dir(), f"{entry.id}: trailing-slash path is not a dir: {prefix}"
        assert entry.rust_tests, f"{entry.id} is missing rust_tests"
        for expr in entry.rust_tests:
            assert _balanced_parens(expr), expr
            binaries = [match.group(1) for match in _BINARY_RE.finditer(expr)]
            assert len(binaries) == 1, f"{entry.id}: expected one binary matcher in {expr!r}"
            source = tests_dir / f"{binaries[0]}.rs"
            assert source.is_file(), f"{entry.id}: missing test source {source}"
            body = source.read_text()
            for match in _TEST_RE.finditer(expr):
                test_name = match.group(1)
                assert test_name in body, f"{entry.id}: {test_name} not found in {source}"


def test_parse_models_validates_entries() -> None:
    """`parse_models` deduplicates valid IDs and rejects blank entries or unknown checkpoints."""
    known = frozenset({"Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"})
    assert parse_models("", known=known) is None
    assert parse_models("Qwen/Qwen3-0.6B, Qwen/Qwen3-0.6B, Qwen/Qwen3-8B", known=known) == (
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-8B",
    )
    with pytest.raises(ValueError, match="empty entry"):
        _ = parse_models("Qwen/Qwen3-0.6B,,Qwen/Qwen3-8B", known=known)
    with pytest.raises(ValueError, match="unknown inventory models"):
        _ = parse_models("Qwen/Unknown", known=known)


def test_cli_outputs_valid_json_for_changed_files_and_git_diff(tmp_path: Path) -> None:
    """`python -m integrations.selection` works with `--changed-file` and with `--base`/`--head`."""
    direct = subprocess.run(
        [
            sys.executable,
            "-m",
            "integrations.selection",
            "--scope",
            "pr",
            "--changed-file",
            "crates/furiosa-opt-models/src/ops/linear/nvfp4/tiled/qkv.rs",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct.returncode == 0, direct.stderr
    payload = cast("dict[str, object]", json.loads(direct.stdout))
    assert payload["clippy"] is True
    assert payload["build_rust"] is True
    assert payload["build_python"] is True
    assert payload["run_rust"] is True
    assert payload["run_vllm"] is True
    assert payload["run_sglang"] is True
    assert payload["models"] == ["nvidia/Llama-3.1-8B-Instruct-NVFP4"]
    assert payload["served"] == ["nvidia/Llama-3.1-8B-Instruct-NVFP4"]

    git_env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    _ = subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    tracked = tmp_path / "crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs"
    tracked.parent.mkdir(parents=True)
    _ = tracked.write_text("v1\n")
    _ = subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    _ = subprocess.run(
        ["git", "commit", "-m", "base"], cwd=tmp_path, env=git_env, check=True, capture_output=True
    )
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()
    _ = tracked.write_text("v2\n")
    _ = subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    _ = subprocess.run(
        ["git", "commit", "-m", "head"], cwd=tmp_path, env=git_env, check=True, capture_output=True
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()

    assert changed_files(base, head, repo=tmp_path) == [
        "crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs"
    ]
