"""A checkpoint's config alone, and its files under that config, from a directory or the Hub."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file

from furiosa_opt_vllm.checkpoint import Source


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    _ = (tmp_path / "config.json").write_text(json.dumps({"model_type": "own", "size": 1}))
    return tmp_path


def test_reads_a_directory_under_its_overrides(directory: Path) -> None:
    source = Source(str(directory), None, {"size": 2})
    assert source.config().configs["config.json"] == {"model_type": "own", "size": 2}
    assert source.open().configs["config.json"] == {"model_type": "own", "size": 2}


def test_reopens_files_under_the_config_it_opened(directory: Path) -> None:
    """A decoder that wakes maps its files as they are now, and keeps what their config said."""
    tensor = directory / "model.safetensors"
    save_file({"first": torch.zeros(1)}, tensor)
    source = Source(str(directory), None, {})
    assert list(source.open().tensors) == ["first"]
    save_file({"second": torch.zeros(1)}, tensor)
    _ = (directory / "config.json").write_text(json.dumps({"model_type": "other", "size": 3}))
    reopened = source.open()
    assert list(reopened.tensors) == ["second"]
    assert reopened.configs["config.json"] == {"model_type": "own", "size": 1}
    assert source.config().configs == reopened.configs


def refuse_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test on any request to the Hub."""

    def request(*_: object, **__: object) -> str:
        raise AssertionError("an opened directory is looked up on the Hub")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", request)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", request)


def test_reopens_without_fields_written_since(directory: Path) -> None:
    """The first open fixes the config: a field a later write adds, or the file's removal, reaches
    no later open."""
    source = Source(str(directory), None, {"size": 2})
    startup = source.open().configs["config.json"]
    _ = (directory / "config.json").write_text(json.dumps({"model_type": "own", "added": 7}))
    assert source.open().configs["config.json"] == startup == {"model_type": "own", "size": 2}
    (directory / "config.json").unlink()
    assert source.open().configs["config.json"] == startup


def test_reopens_a_removed_directory_with_its_own_error(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory unmounted since startup is a missing file, not the name of a repository."""
    refuse_hub(monkeypatch)
    source = Source(str(directory), None, {})
    _ = source.open()
    shutil.rmtree(directory)
    with pytest.raises(OSError):
        _ = source.open()


def test_reopens_a_relative_path_from_another_directory(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse_hub(monkeypatch)
    monkeypatch.chdir(directory.parent)
    source = Source(directory.name, None, {})
    startup = source.open()
    monkeypatch.chdir("/")
    assert source.open() == startup


def test_downloads_a_repository_at_its_revision(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config alone downloads no weight; the first open alone takes binary weights where no
    safetensors are."""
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
    assert source.config().configs["config.json"] == {"model_type": "own", "size": 1}
    assert requested == [("org/model", "config.json", "main", "/cache")]
    requested.clear()
    for _ in range(2):
        assert source.open().configs["config.json"] == {"model_type": "own", "size": 1}
    assert requested == [
        ("org/model", "main", "/cache", "*.safetensors*"),
        ("org/model", "main", "/cache", "*.bin*"),
    ]
