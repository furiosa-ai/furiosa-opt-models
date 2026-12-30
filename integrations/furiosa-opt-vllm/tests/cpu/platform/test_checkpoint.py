"""A checkpoint's config alone, and its files under that config, from a directory or the Hub."""

from __future__ import annotations

import json
from pathlib import Path

import huggingface_hub
import pytest

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.checkpoint import Location, Source


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    _ = (tmp_path / "config.json").write_text(json.dumps({"model_type": "own", "size": 1}))
    return tmp_path


def test_reads_a_directory_under_its_overrides(directory: Path) -> None:
    source = Source(str(directory), None, {"size": 2})
    assert source.stored().configs["config.json"] == {"model_type": "own", "size": 2}
    assert source.fetch() == Location(str(directory), {"model_type": "own", "size": 2})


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
    assert source.fetch().directory == str(directory)
    assert requested == [
        ("org/model", "main", "/cache", "*.safetensors*"),
        ("org/model", "main", "/cache", "*.bin*"),
    ]


def test_verifies_the_config_before_a_fetch(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fetch(_: Source) -> Location:
        raise AssertionError("a refused checkpoint is fetched")

    def build(stored: engine.Checkpoint) -> None:
        raise ValueError(f"serves no {stored.configs['config.json']['model_type']}")

    monkeypatch.setattr(Source, "fetch", fetch)
    with pytest.raises(Refused, match="serves no own") as refused:
        Source(str(directory), None, {}).verify("model", build)
    assert refused.value.option == "model"
