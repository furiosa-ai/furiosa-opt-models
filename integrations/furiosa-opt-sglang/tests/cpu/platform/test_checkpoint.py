"""A checkpoint's config alone, and its files under that config, from a directory or the Hub."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file

from furiosa_opt_sglang.checkpoint import Source


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    _ = (tmp_path / "config.json").write_text(json.dumps({"model_type": "own", "size": 1}))
    return tmp_path


@pytest.fixture
def hub(directory: Path, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The requests a Hub that holds `directory` as every repository gets."""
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
    return requested


def test_reads_a_directory_under_its_overrides(directory: Path) -> None:
    source = Source(str(directory), None, {"size": 2})
    assert source.config().configs["config.json"] == {"model_type": "own", "size": 2}
    assert source.open().configs["config.json"] == {"model_type": "own", "size": 2}


def test_reopens_files_under_the_config_it_first_read(directory: Path) -> None:
    """A decoder that wakes maps its files as they are now, and keeps what their config said: a
    field changed or added since does not reach it."""
    tensor = directory / "model.safetensors"
    save_file({"first": torch.zeros(1)}, tensor)
    source = Source(str(directory), None, {})
    assert list(source.open().tensors) == ["first"]
    save_file({"second": torch.zeros(1)}, tensor)
    later = {"model_type": "other", "size": 3, "quantization_config": {"quant_method": "awq"}}
    _ = (directory / "config.json").write_text(json.dumps(later))
    reopened = source.open()
    assert list(reopened.tensors) == ["second"]
    assert reopened.configs["config.json"] == {"model_type": "own", "size": 1}


@pytest.mark.parametrize("opened", [True, False], ids=["opened", "named"])
def test_misses_a_deleted_directory_without_the_hub(
    directory: Path, hub: list[object], opened: bool
) -> None:
    """A directory that disappears is missing, not a repository of its name."""
    source = Source(str(directory), None, {})
    if opened:
        _ = source.open()
    shutil.rmtree(directory)
    with pytest.raises(OSError):
        _ = source.open()
    assert hub == []


def test_reopens_a_relative_directory_from_elsewhere(
    directory: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative path names a directory where the server started, wherever it runs later."""
    monkeypatch.chdir(directory.parent)
    source = Source(directory.name, None, {})
    _ = source.open()
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    assert source.open().configs["config.json"] == {"model_type": "own", "size": 1}
    assert source.directory == directory.resolve()


def test_downloads_a_repository_once_at_its_revision(directory: Path, hub: list[object]) -> None:
    """The config alone downloads no weight; the first open takes binary weights where no
    safetensors are, and later ones download nothing."""
    source = Source("org/model", "main", {}, cache="/cache")
    assert source.config().configs["config.json"] == {"model_type": "own", "size": 1}
    assert hub == [("org/model", "config.json", "main", "/cache")]
    hub.clear()
    _ = source.open()
    assert source.directory == directory.resolve()
    assert hub == [
        ("org/model", "main", "/cache", "*.safetensors*"),
        ("org/model", "main", "/cache", "*.bin*"),
    ]
    hub.clear()
    _ = source.open()
    assert hub == []
