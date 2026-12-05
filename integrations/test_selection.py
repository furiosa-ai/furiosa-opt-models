"""Changed-model selection, inventory path metadata, and nextest filter contracts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Final, cast

import pytest
from integrations.selection import REPO_ROOT, load_inventory, parse_models, select

pytestmark = pytest.mark.cpu

_BINARY_RE: Final = re.compile(r"binary\(=([a-z0-9_]+)\)")
_TEST_RE: Final = re.compile(r"test\(=([a-z0-9_]+)\)")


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


def test_nightly_selects_all_models_and_disables_rust_exclude() -> None:
    """Nightly runs every model, deduplicates same-task serving, and keeps all Rust tests."""
    inventory = load_inventory()
    plan = select("nightly", inventory=inventory)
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


def test_pr_default_selects_only_pr_scope_models() -> None:
    """PR scope without changed files selects default PR rows and excludes nightly Rust tests."""
    plan = select("pr")
    assert plan.models == ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B")
    assert plan.models_csv == "Qwen/Qwen3-0.6B,Qwen/Qwen3-8B"
    assert plan.served == ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B")
    assert plan.forward_models == ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B")
    assert plan.forward_filter == (
        "test(/_forward$/) & (test(=qwen3_0_6b_forward) | test(=qwen3_8b_forward))"
    )
    assert "binary(=llama31_nvfp4)" in plan.rust_exclude
    assert "test(=qwen3_1_7b_continues_the_prompt)" in plan.rust_exclude
    assert "test(=qwen3_4b_continues_the_prompt)" in plan.rust_exclude
    assert "test(=qwen3_0_6b_continues_the_prompt)" not in plan.rust_exclude
    assert "test(=qwen3_8b_continues_the_prompt)" not in plan.rust_exclude
    assert "binary(=qwen3_load)" not in plan.rust_exclude
    assert "binary(=qwen3_lora)" not in plan.rust_exclude


@pytest.mark.parametrize(
    "changed",
    [
        ["crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs"],
        ["crates/furiosa-opt-models/src/ops/linear/nvfp4/tiled/mlp/mod.rs"],
        ["crates/furiosa-opt-models/src/schedule/decoder/nvfp4/prefetch.rs"],
        ["crates/furiosa-opt-engine/tests/llama31_nvfp4.rs"],
    ],
)
def test_model_only_nvfp4_change_selects_only_nvfp4(changed: list[str]) -> None:
    """A diff confined to NVFP4 paths runs only Llama 3.1 NVFP4 across test and bench."""
    plan = select("pr", changed=changed)
    assert plan.models == ("nvidia/Llama-3.1-8B-Instruct-NVFP4",)
    assert plan.served == ("nvidia/Llama-3.1-8B-Instruct-NVFP4",)
    assert plan.forward_models == ("nvidia/Llama-3.1-8B-Instruct-NVFP4",)
    assert plan.forward_filter == "test(/_forward$/) & (test(=llama31_8b_nvfp4_forward))"
    assert "llama31_nvfp4" not in plan.rust_exclude
    assert "binary(=llama31_fp8)" in plan.rust_exclude
    assert "test(=qwen3_0_6b_continues_the_prompt)" in plan.rust_exclude


def test_model_only_qwen3_change_selects_qwen3_models_and_dedups_measured_as() -> None:
    """A diff confined to Qwen3 selects Qwen3 rows and deduplicates `measured_as` for serving."""
    plan = select(
        "pr",
        changed=["crates/furiosa-opt-models/src/models/decoder/attention/qwen3/mod.rs"],
    )
    assert all(model.startswith("Qwen/Qwen3-") for model in plan.models)
    assert len(plan.models) == 9
    assert plan.served == (
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
    )
    assert plan.forward_models == (
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
    )
    assert "qwen3_" not in plan.rust_exclude
    assert "binary(=llama31_nvfp4)" in plan.rust_exclude
    assert "binary(=llama31_fp8)" in plan.rust_exclude
    assert "test(=llama3_8b_continues_the_prompt)" in plan.rust_exclude


@pytest.mark.parametrize(
    ("changed", "expected_models"),
    [
        (
            ["crates/furiosa-opt-models/src/ops/pointwise/add.rs"],
            ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"),
        ),
        (
            [
                "crates/furiosa-opt-engine/src/decoder/mod.rs",
                "crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs",
            ],
            ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B", "nvidia/Llama-3.1-8B-Instruct-NVFP4"),
        ),
        (
            ["docs/serving/index.md"],
            ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"),
        ),
        (
            ["docs/models/inventory.json"],
            ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"),
        ),
    ],
)
def test_shared_change_selects_pr_defaults_union_touched(
    changed: list[str], expected_models: tuple[str, ...]
) -> None:
    """Shared code or test-driving docs select the PR default models plus any touched models."""
    plan = select("pr", changed=changed)
    assert plan.models == expected_models
    assert plan.served == expected_models


def test_docs_only_change_skips_bench_and_keeps_pr_test_gate() -> None:
    """Pure docs diffs keep PR test defaults while skipping serving and forward benchmarks."""
    plan = select(
        "pr",
        changed=["README.md", "docs/design/ci.md", "docs/models/qwen3-8b.md"],
    )
    assert plan.models == ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B")
    assert plan.served == ()
    assert plan.forward_models == ()
    assert plan.forward_filter == ""


def test_rust_exclude_expression_is_valid_and_disjoint_from_selected() -> None:
    """`rust_exclude` uses balanced nextest syntax, real tests, and keeps selected models."""
    inventory = load_inventory()
    tests_dir = REPO_ROOT / "crates/furiosa-opt-engine/tests"

    for entry in inventory.models:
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

    for changed in (
        None,
        ["crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs"],
        ["crates/furiosa-opt-models/src/models/decoder/attention/llama/fp8.rs"],
        ["crates/furiosa-opt-models/src/models/decoder/attention/qwen3/fp8.rs"],
    ):
        plan = select("pr", changed=changed, inventory=inventory)
        assert plan.rust_exclude.startswith("not (")
        assert _balanced_parens(plan.rust_exclude), plan.rust_exclude
        selected_set = frozenset(plan.models)
        for entry in inventory.models:
            if entry.id in selected_set:
                for expr in entry.rust_tests:
                    assert expr not in plan.rust_exclude


def test_every_inventory_path_prefix_exists_in_repo() -> None:
    """Every model row's `paths` entries point to real files or directories in the repository."""
    inventory = load_inventory()
    for entry in inventory.models:
        assert entry.paths, f"{entry.id} has no paths"
        for prefix in entry.paths:
            target = REPO_ROOT / prefix.rstrip("/")
            assert target.exists(), f"{entry.id}: missing path {prefix}"
            if prefix.endswith("/"):
                assert target.is_dir(), f"{entry.id}: trailing-slash path is not a dir: {prefix}"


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
            "crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct.returncode == 0, direct.stderr
    payload = cast("dict[str, object]", json.loads(direct.stdout))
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

    from integrations.selection import changed_files

    assert changed_files(base, head, repo=tmp_path) == [
        "crates/furiosa-opt-models/src/models/decoder/attention/llama/nvfp4.rs"
    ]
