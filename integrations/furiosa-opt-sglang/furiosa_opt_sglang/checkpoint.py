"""Resolve a checkpoint and map it for the engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import huggingface_hub
from pydantic import JsonValue, TypeAdapter

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


@dataclass(frozen=True, slots=True)
class Location:
    """A checkpoint's local directory and the `config.json` it loads under, which every map of it
    keeps, as SGLang keeps the config it resolved at startup; None is the directory's own."""

    directory: str
    config: dict[str, JsonValue] | None

    def mapped(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now."""
        checkpoint = engine.Checkpoint.open(self.directory)
        if self.config is not None:
            checkpoint.configs["config.json"] = self.config
        return checkpoint


def configured(model: ModelConfig) -> engine.Checkpoint:
    """The checkpoint of `model`, local or on the Hub, as its config alone: no weight is mapped or
    downloaded."""
    path = Path(model.model_path) / "config.json"
    if not path.parent.is_dir():
        path = Path(
            huggingface_hub.hf_hub_download(
                model.model_path, "config.json", revision=model.revision
            )
        )
    return engine.Checkpoint({"config.json": overridden(path, model)}, {})


def located(model: ModelConfig) -> Location:
    """Where the checkpoint of `model` is, in its directory or downloaded from the Hub."""
    directory = Path(checkout(model.model_path, model.revision))
    # The checkpoint config retains head geometry that SGLang rewrites for its own kernels.
    return Location(str(directory.resolve()), overridden(directory / "config.json", model))


def overridden(config: Path, model: ModelConfig) -> dict[str, JsonValue]:
    """The file `config` with SGLang's overrides of `model`, whose field types it does not keep."""
    overrides = cast("dict[str, JsonValue] | None", model.model_override_args) or {}
    return TypeAdapter(dict[str, JsonValue]).validate_json(config.read_bytes()) | overrides


def checkout(directory: str, revision: str | None) -> str:
    """A local checkpoint directory, downloading safetensors, else binary weights, when remote."""
    if Path(directory).is_dir():
        return directory
    # Hub overloads include untyped progress and user-agent parameters.
    download = cast("Callable[..., str]", huggingface_hub.snapshot_download)

    def fetch(suffix: str) -> str:
        return download(
            directory, revision=revision, allow_patterns=["config.json", f"*.{suffix}*", "*.pt"]
        )

    local = fetch("safetensors")
    return local if any(Path(local).glob("*.safetensors")) else fetch("bin")
