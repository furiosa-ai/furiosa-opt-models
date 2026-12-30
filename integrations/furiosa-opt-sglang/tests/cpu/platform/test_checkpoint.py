"""A checkpoint's config alone, and its files under that config, from a directory or the Hub."""

from __future__ import annotations

import json
from pathlib import Path

import huggingface_hub
import pytest

from furiosa_opt_sglang.checkpoint import Location, Source


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    _ = (tmp_path / "config.json").write_text(json.dumps({"model_type": "own", "size": 1}))
    return tmp_path


def test_reads_a_directory_under_its_overrides(directory: Path) -> None:
    source = Source(str(directory), None, {"size": 2})
    assert source.stored().configs["config.json"] == {"model_type": "own", "size": 2}
    assert source.fetch() == Location(str(directory.resolve()), {"model_type": "own", "size": 2})


def test_downloads_a_repository_at_its_revision(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config alone downloads no weight; a fetch takes binary weights where no safetensors
    are."""
    requested: list[object] = []

    def file(repo: str, name: str, *, revision: str | None, cache_dir: str | None) -> str:
        requested.append((repo, name, revision, cache_dir))
        return str(directory / name)

    def snapshot(
        repo: str, *, revision: str | None, cache_dir: str | None, allow_patterns: list[str]
    ) -> str:
        requested.append((repo, revision, cache_dir, allow_patterns[1]))
        return str(directory)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", file)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    source = Source("org/model", "main", {}, cache="/cache")
    assert source.stored().configs["config.json"] == {"model_type": "own", "size": 1}
    assert requested == [("org/model", "config.json", "main", "/cache")]
    requested.clear()
    assert source.fetch().directory == str(directory.resolve())
    assert requested == [
        ("org/model", "main", "/cache", "*.safetensors*"),
        ("org/model", "main", "/cache", "*.bin*"),
    ]
