"""The inventory finds each checkpoint, and the options select among its rows."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import cast

import pytest

from tests.integrations.inventory import INVENTORY, REPO_ROOT, Fixture, Inventory, Session

PROFILE: Fixture = {
    "id": "org/composite",
    "revision": "a" * 40,
    "part": {"directory": "PART", "marker": "_release"},
}


def test_local_checkpoint_selects_its_served_part(tmp_path: Path) -> None:
    """A copy of the repository or of the served part alone both resolve to the part, under the
    caller's own path, and a snapshot of another revision is refused."""
    inventory = Inventory({}, (), (PROFILE,))
    root = tmp_path / "composite"
    part = root / "PART"
    part.mkdir(parents=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": "Modular"}))
    (part / "model_index.json").write_text(json.dumps({"_release": {"partition": "part"}}))
    alias = tmp_path / "link"
    alias.symlink_to(root, target_is_directory=True)
    assert inventory.local("org/composite", root) == part
    assert inventory.local("org/composite", part) == part
    assert inventory.local("org/composite", alias) == alias / "PART"

    with pytest.raises(ValueError, match="no PART directory"):
        _ = inventory.local("org/composite", tmp_path)
    stale = tmp_path / "snapshots" / ("b" * 40)
    (stale / "PART").mkdir(parents=True)
    with pytest.raises(ValueError, match="pins revision a+"):
        _ = inventory.local("org/composite", stale)


def test_precision_witnesses_follow_the_inventory() -> None:
    """The inventory states which row stands for each precision: BF16 alone by default."""
    marked = [row for row in INVENTORY.models if row.get("precision_witness")]
    assert Session(all_models=True).precision_witnesses() == marked
    assert Session().precision_witnesses() == [row for row in marked if not row.get("quantization")]
    assert len(Session().precision_witnesses()) == 1 < len(marked)


def test_all_models_option_and_signature_selection(tmp_path: Path) -> None:
    """Default collection selects one row per signature; `--all-models` selects every row."""
    text_rows = INVENTORY.task("text")
    embed_rows = INVENTORY.task("embedding")
    assert len(Session().select(text_rows)) == 7
    assert len(Session().select(embed_rows)) == 1
    assert len(Session(all_models=True).select(text_rows)) == len(text_rows)
    assert INVENTORY.row("Qwen/Qwen3-0.6B")["revision"] == INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    assert "Qwen/Qwen3-0.6B" in INVENTORY.nonquantized()
    assert INVENTORY.quantized().isdisjoint(INVENTORY.nonquantized())

    _ = (tmp_path / "conftest.py").write_text(
        dedent(
            """
            pytest_plugins = ["tests.integrations.conftest"]
            """
        )
    )
    _ = (tmp_path / "test_signatures.py").write_text(
        dedent(
            """
            import pytest
            from tests.integrations.inventory import Session

            ROWS = [
                {"id": "a1", "architecture": "Qwen3ForCausalLM"},
                {"id": "a2", "architecture": "Qwen3ForCausalLM"},
                {"id": "b1", "architecture": "Llama", "quantization": {"weights": ["FP8"]}},
            ]

            def pytest_generate_tests(metafunc):
                selected = Session.of(metafunc.config).select(ROWS)
                metafunc.parametrize("model_id", [row["id"] for row in selected])

            def test_selected(model_id):
                assert model_id
            """
        )
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(tmp_path / "test_signatures.py"),
                "--collect-only",
                "-q",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "-p",
                "no:xdist",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    default_run = run()
    assert default_run.returncode == 0, default_run.stdout + default_run.stderr
    assert "test_selected[a1]" in default_run.stdout
    assert "test_selected[b1]" in default_run.stdout
    assert "test_selected[a2]" not in default_run.stdout

    all_run = run("--all-models")
    assert all_run.returncode == 0, all_run.stdout + all_run.stderr
    assert "test_selected[a1]" in all_run.stdout
    assert "test_selected[a2]" in all_run.stdout
    assert "test_selected[b1]" in all_run.stdout


def test_references_option_and_xdg_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--references` overrides the XDG cache default for both config and cache callers."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert Session().references == tmp_path / "xdg" / "furiosa-opt-models" / "references"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert Session().references == Path.home() / ".cache" / "furiosa-opt-models" / "references"

    _ = (tmp_path / "conftest.py").write_text(
        dedent(
            """
            pytest_plugins = ["tests.integrations.conftest"]
            """
        )
    )
    _ = (tmp_path / "test_references_cli.py").write_text(
        dedent(
            """
            import json
            import os
            from pathlib import Path
            import pytest
            from tests.integrations.inventory import Session
            from tests.integrations.greedy import GreedyCache

            def test_report(request: pytest.FixtureRequest) -> None:
                session = Session.of(request.config)
                out = Path(os.environ["RESULT_PATH"])
                _ = out.write_text(
                    json.dumps(
                        {
                            "references": str(session.references),
                            "cache": str(GreedyCache.of(session).root),
                        }
                    )
                )
            """
        )
    )

    def run(env_overrides: dict[str, str | None], *args: str) -> dict[str, str]:
        result_path = tmp_path / "result.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["RESULT_PATH"] = str(result_path)
        for key, value in env_overrides.items():
            if value is None:
                _ = env.pop(key, None)
            else:
                env[key] = value
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(tmp_path / "test_references_cli.py"),
                "-q",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "-p",
                "no:xdist",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return cast("dict[str, str]", json.loads(result_path.read_text()))

    xdg = tmp_path / "xdg"
    expected_xdg = xdg / "furiosa-opt-models" / "references"
    assert run({"XDG_CACHE_HOME": str(xdg)}) == {
        "references": str(expected_xdg),
        "cache": str(expected_xdg / "greedy-cache"),
    }

    home = tmp_path / "home"
    expected_home = home / ".cache" / "furiosa-opt-models" / "references"
    assert run({"XDG_CACHE_HOME": None, "HOME": str(home)}) == {
        "references": str(expected_home),
        "cache": str(expected_home / "greedy-cache"),
    }

    explicit = tmp_path / "private-refs"
    assert run({"XDG_CACHE_HOME": str(xdg)}, "--references", str(explicit)) == {
        "references": str(explicit),
        "cache": str(explicit / "greedy-cache"),
    }


def test_inventory_refuses_unknown_fixture_type_and_missing_snapshot(tmp_path: Path) -> None:
    """`Inventory.load` rejects unsupported fixture types and `snapshot` rejects unknown IDs."""
    bad = tmp_path / "inventory.json"
    _ = bad.write_text(
        json.dumps({"fixtures": [{"id": "org/bad", "revision": "a" * 40, "type": "space"}]})
    )
    with pytest.raises(ValueError, match="unsupported inventory type 'space'"):
        _ = Inventory.load(bad)
    with pytest.raises(KeyError, match="org/missing"):
        _ = INVENTORY.snapshot("org/missing")
