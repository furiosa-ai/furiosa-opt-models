"""Fail-closed allowlist planning, git name-status diff parsing, and inventory contracts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from integrations.selection import (
    INVENTORY_PATH,
    REPO_ROOT,
    InventoryData,
    ModelEntry,
    Selection,
    changed_paths,
    is_doc_path,
    load_inventory,
    parse_models,
    parse_name_status_z,
    parse_status_entry,
    select,
)

pytestmark = pytest.mark.cpu


def _synthetic_inventory() -> InventoryData:
    return InventoryData(
        serving_scopes={
            "text": frozenset(("pr", "nightly")),
            "embedding": frozenset(("nightly",)),
        },
        models=(
            ModelEntry("org/Model-A", "ArchA", "text", None, "model_a_forward"),
            ModelEntry("org/Model-A-Instruct", "ArchA", "text", "org/Model-A", None),
            ModelEntry("org/Model-B", "ArchB", "text", None, "model_b_forward"),
            ModelEntry("org/Model-Embed", "ArchEmbed", "embedding", "org/Model-A", None),
        ),
    )


def _assert_full(plan: Selection, inventory: InventoryData, *, nightly: bool = False) -> None:
    expected_models = tuple(entry.id for entry in inventory.models)
    expected_forward = tuple(entry.id for entry in inventory.models if entry.forward is not None)
    assert plan.clippy is True
    assert plan.build_rust is True
    assert plan.build_python is True
    assert plan.run_rust is True
    assert plan.run_vllm is True
    assert plan.run_sglang is True
    assert plan.models == expected_models
    assert plan.models_csv == ",".join(expected_models)
    assert plan.forward_models == expected_forward
    assert plan.forward_models_csv == ",".join(expected_forward)
    assert plan.forward_filter.startswith("binary(=forward) & (")
    for entry in inventory.models:
        if entry.forward is not None:
            assert f"test(={entry.forward})" in plan.forward_filter
    if nightly:
        assert plan.served == ("org/Model-A", "org/Model-B", "org/Model-Embed")
    else:
        assert plan.served == ("org/Model-A", "org/Model-B")


def test_real_inventory_stays_free_of_selector_metadata_and_scopes_forward_filter() -> None:
    """`inventory.json` carries clean checkpoint metadata and `forward_filter` scopes `forward`."""
    raw = cast("dict[str, object]", json.loads(INVENTORY_PATH.read_text()))
    rows = cast("list[dict[str, object]]", raw["models"])
    assert rows
    for row in rows:
        assert isinstance(row.get("architecture"), str) and row["architecture"]
        for forbidden in ("scope", "paths", "rust_module", "rust_tests"):
            assert forbidden not in row

    inventory = load_inventory()
    plan = select("pr", None, inventory)
    assert plan.models == tuple(entry.id for entry in inventory.models)
    assert plan.forward_filter.startswith("binary(=forward) & (")
    for entry in inventory.models:
        if entry.forward is not None:
            assert f"test(={entry.forward})" in plan.forward_filter


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "./README.md",
        "docs/index.md",
        "docs/design/ci.md",
        "docs/theme/extra.css",
        "docs/theme/macros.py",
        "docs/assets/furiosa.svg",
        "mkdocs.yml",
        "lychee.toml",
        "LICENSE",
        "NOTICE",
    ],
)
def test_pure_docs_paths_skip_all_builds_and_device_suites(path: str) -> None:
    """Allowlisted pure documentation paths enable only `lint / source`."""
    inventory = _synthetic_inventory()
    assert is_doc_path(path)
    plan = select("pr", [path], inventory, event="pull_request")
    assert plan.clippy is False
    assert plan.build_rust is False
    assert plan.build_python is False
    assert plan.run_rust is False
    assert plan.run_vllm is False
    assert plan.run_sglang is False
    assert plan.models == ()
    assert plan.models_csv == ""
    assert plan.served == ()
    assert plan.forward_models == ()
    assert plan.forward_models_csv == ""
    assert plan.forward_filter == ""


def test_isolated_vllm_changes_run_vllm_and_serving_without_rust_or_sglang() -> None:
    """Files under `integrations/furiosa-opt-vllm/` (including its README) run vLLM only."""
    inventory = _synthetic_inventory()
    for path in (
        "integrations/furiosa-opt-vllm/furiosa_opt_vllm/worker.py",
        "integrations/furiosa-opt-vllm/tests/test_generation.py",
        "integrations/furiosa-opt-vllm/README.md",
    ):
        assert not is_doc_path(path)
        plan = select("pr", [path], inventory, event="pull_request")
        assert plan.clippy is False
        assert plan.build_rust is False
        assert plan.build_python is True
        assert plan.run_rust is False
        assert plan.run_vllm is True
        assert plan.run_sglang is False
        assert plan.models == tuple(entry.id for entry in inventory.models)
        assert plan.served == ("org/Model-A", "org/Model-B")
        assert plan.forward_models == ()
        assert plan.forward_filter == ""


def test_isolated_sglang_changes_run_sglang_without_rust_vllm_or_benchmarks() -> None:
    """Files under `integrations/furiosa-opt-sglang/` (including its README) run SGLang only."""
    inventory = _synthetic_inventory()
    for path in (
        "integrations/furiosa-opt-sglang/furiosa_opt_sglang/worker.py",
        "integrations/furiosa-opt-sglang/tests/test_server.py",
        "integrations/furiosa-opt-sglang/README.md",
    ):
        assert not is_doc_path(path)
        plan = select("pr", [path], inventory, event="pull_request")
        assert plan.clippy is False
        assert plan.build_rust is False
        assert plan.build_python is True
        assert plan.run_rust is False
        assert plan.run_vllm is False
        assert plan.run_sglang is True
        assert plan.models == tuple(entry.id for entry in inventory.models)
        assert plan.served == ()
        assert plan.forward_models == ()
        assert plan.forward_filter == ""


def test_union_of_vllm_sglang_and_docs_enables_both_plugins_without_rust() -> None:
    """Combining allowlisted plugin and doc paths takes the union of their surfaces."""
    inventory = _synthetic_inventory()
    plan = select(
        "pr",
        [
            "docs/index.md",
            "integrations/furiosa-opt-vllm/furiosa_opt_vllm/batch.py",
            "integrations/furiosa-opt-sglang/furiosa_opt_sglang/batch.py",
        ],
        inventory,
        event="pull_request",
    )
    assert plan.clippy is False
    assert plan.build_rust is False
    assert plan.build_python is True
    assert plan.run_rust is False
    assert plan.run_vllm is True
    assert plan.run_sglang is True
    assert plan.models == tuple(entry.id for entry in inventory.models)
    assert plan.served == ("org/Model-A", "org/Model-B")
    assert plan.forward_filter == ""


@pytest.mark.parametrize(
    "path",
    [
        "crates/furiosa-opt-models/src/lib.rs",
        "crates/furiosa-opt-models/README.md",
        "crates/furiosa-opt-engine/README.md",
        "Cargo.toml",
        "Cargo.lock",
        ".github/workflows/pr.yml",
        ".config/visible",
        "integrations/selection.py",
        "integrations/README.md",
        "pyproject.toml",
        "uv.lock",
        "docs/models/inventory.json",
        "docs/serving/index.md",
        "unknown/new_file.txt",
        "docs/../Cargo.toml",
        "/README.md",
        "",
    ],
)
def test_non_allowlisted_or_malformed_paths_fail_closed_to_full(path: str) -> None:
    """Everything outside the strict allowlist (including package READMEs) runs FULL."""
    inventory = _synthetic_inventory()
    assert not is_doc_path(path)
    _assert_full(select("pr", [path], inventory, event="pull_request"), inventory)


def test_nightly_merge_group_other_events_and_empty_diff_run_full() -> None:
    """`nightly`, `merge_group`, non-PR events, and missing/empty diffs always run FULL."""
    inventory = _synthetic_inventory()
    _assert_full(
        select("nightly", ["README.md"], inventory, event="pull_request"), inventory, nightly=True
    )
    _assert_full(select("pr", ["README.md"], inventory, event="merge_group"), inventory)
    _assert_full(select("pr", ["README.md"], inventory, event="workflow_dispatch"), inventory)
    _assert_full(select("pr", ["README.md"], inventory, event=""), inventory)
    _assert_full(select("pr", None, inventory, event="pull_request"), inventory)
    _assert_full(select("pr", (), inventory, event="pull_request"), inventory)


def test_name_status_z_captures_rename_copy_and_delete_pairs() -> None:
    """`parse_name_status_z` keeps both old and new paths on renames/copies and rejects bad data."""
    raw = (
        b"M\0README.md\0"
        b"D\0crates/furiosa-opt-models/src/old.rs\0"
        b"R100\0crates/furiosa-opt-models/src/a.rs\0docs/a.md\0"
        b"C085\0docs/b.md\0integrations/furiosa-opt-sglang/b.py\0"
    )
    assert parse_name_status_z(raw) == (
        "README.md",
        "crates/furiosa-opt-models/src/old.rs",
        "crates/furiosa-opt-models/src/a.rs",
        "docs/a.md",
        "docs/b.md",
        "integrations/furiosa-opt-sglang/b.py",
    )
    assert parse_name_status_z(b"") == ()

    for bad in (b"M\0README.md", b"U\0README.md\0", b"R100\0only_one\0", b"X\0foo\0"):
        with pytest.raises(ValueError):
            _ = parse_name_status_z(bad)


def test_parse_status_entry_handles_single_and_paired_records() -> None:
    """`--changed-status` parser accepts A/M/D/T and R/C records and rejects malformed input."""
    assert parse_status_entry("M\tREADME.md") == ("README.md",)
    assert parse_status_entry("D\tcrates/x.rs") == ("crates/x.rs",)
    assert parse_status_entry("R100\tcrates/x.rs\tdocs/x.md") == ("crates/x.rs", "docs/x.md")
    assert parse_status_entry("C090\tdocs/x.md\tintegrations/furiosa-opt-vllm/x.py") == (
        "docs/x.md",
        "integrations/furiosa-opt-vllm/x.py",
    )
    for bad in ("M\ta\tb", "R100\tonly_one", "U\tREADME.md", "invalid"):
        with pytest.raises(ValueError):
            _ = parse_status_entry(bad)


def test_changed_paths_tracks_renames_and_fails_closed_on_git_errors(tmp_path: Path) -> None:
    """Real `git diff --name-status -z` catches code->doc renames and fails closed on errors."""
    inventory = _synthetic_inventory()

    def git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return proc.stdout.strip()

    _ = git("init")
    _ = git("config", "user.email", "ci@example.com")
    _ = git("config", "user.name", "CI")
    (tmp_path / "docs").mkdir()
    (tmp_path / "crates").mkdir()
    _ = (tmp_path / "docs/index.md").write_text("hello\n")
    _ = (tmp_path / "crates/lib.rs").write_text("pub fn keep() {}\n")
    _ = git("add", ".")
    _ = git("commit", "-m", "base")
    base = git("rev-parse", "HEAD")

    # Pure docs change.
    _ = (tmp_path / "docs/index.md").write_text("hello world\n")
    _ = git("commit", "-am", "docs")
    docs_head = git("rev-parse", "HEAD")
    docs_paths = changed_paths(base, docs_head, repo=tmp_path)
    assert docs_paths == ("docs/index.md",)
    assert select("pr", docs_paths, inventory).run_rust is False

    # Rename code file to docs file: old Rust path must force FULL.
    _ = git("mv", "crates/lib.rs", "docs/lib.md")
    _ = git("commit", "-m", "rename code to doc")
    rename_head = git("rev-parse", "HEAD")
    rename_paths = changed_paths(docs_head, rename_head, repo=tmp_path)
    assert rename_paths is not None
    assert "crates/lib.rs" in rename_paths
    assert "docs/lib.md" in rename_paths
    _assert_full(select("pr", rename_paths, inventory), inventory)

    # Identical base/head -> empty diff -> FULL.
    empty = changed_paths(rename_head, rename_head, repo=tmp_path)
    assert empty == ()
    _assert_full(select("pr", empty, inventory), inventory)

    # Missing/unfetched base SHA -> git diff error -> None -> FULL.
    missing = changed_paths("0" * 40, rename_head, repo=tmp_path)
    assert missing is None
    _assert_full(select("pr", missing, inventory), inventory)


def test_cli_supports_changed_status_event_and_fail_closed_defaults(tmp_path: Path) -> None:
    """`python -m integrations.selection` respects `--event` and fails closed on bad inputs."""
    inv_path = tmp_path / "inventory.json"
    _ = inv_path.write_text(
        json.dumps(
            {
                "tasks": {
                    "text": {"serving": {"pr": [{"input": 128}], "nightly": [{"input": 128}]}}
                },
                "models": [
                    {
                        "id": "org/Model-A",
                        "architecture": "ArchA",
                        "task": "text",
                        "forward": "model_a_forward",
                    }
                ],
            }
        )
    )

    def run(*args: str) -> dict[str, object]:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "integrations.selection",
                "--inventory",
                str(inv_path),
                *args,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return cast("dict[str, object]", json.loads(proc.stdout))

    docs_plan = run("--scope", "pr", "--event", "pull_request", "--changed-status", "M\tREADME.md")
    assert docs_plan["build_rust"] is False
    assert docs_plan["build_python"] is False
    assert docs_plan["served"] == []
    assert docs_plan["forward_filter"] == ""

    rename_plan = run(
        "--scope",
        "pr",
        "--event",
        "pull_request",
        "--changed-status",
        "R100\tcrates/x.rs\tdocs/x.md",
    )
    assert rename_plan["run_rust"] is True
    assert rename_plan["forward_filter"] == "binary(=forward) & (test(=model_a_forward))"

    merge_plan = run("--scope", "pr", "--event", "merge_group", "--changed-status", "M\tREADME.md")
    assert merge_plan["run_rust"] is True

    bad_status_plan = run(
        "--scope", "pr", "--event", "pull_request", "--changed-status", "U\tREADME.md"
    )
    assert bad_status_plan["run_rust"] is True

    missing_base_plan = run("--scope", "pr", "--event", "pull_request")
    assert missing_base_plan["run_rust"] is True


def test_parse_models_validates_known_entries_and_deduplicates() -> None:
    """`parse_models` deduplicates valid IDs and rejects empty or unknown entries."""
    known = frozenset(("org/A", "org/B"))
    assert parse_models("", known=known) is None
    assert parse_models("org/B, org/A, org/B", known=known) == ("org/B", "org/A")
    with pytest.raises(ValueError, match="empty entry"):
        _ = parse_models("org/A,,org/B", known=known)
    with pytest.raises(ValueError, match="unknown inventory models"):
        _ = parse_models("org/Missing", known=known)
