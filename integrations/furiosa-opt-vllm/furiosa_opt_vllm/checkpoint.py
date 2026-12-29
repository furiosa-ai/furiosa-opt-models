"""Resolve a framework model's checkpoint, map it for the engine and refuse one it cannot load."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import huggingface_hub

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import LoadConfig, ModelConfig

Stored = TypeVar("Stored")


def checkout(model: str, revision: str | None, download_dir: str | None) -> str:
    """The local directory of checkpoint `model`: its path, or its config and safetensors, else
    binary weights, downloaded from the Hub into `download_dir`."""
    if Path(model).is_dir():
        return model

    def fetch(suffix: str) -> str:
        return huggingface_hub.snapshot_download(
            model,
            revision=revision,
            cache_dir=download_dir,
            allow_patterns=["config.json", f"*.{suffix}*", "*.pt"],
        )

    directory = fetch("safetensors")
    return directory if any(Path(directory).glob("*.safetensors")) else fetch("bin")


@dataclass(frozen=True, slots=True)
class Location:
    """A checkpoint's local directory and the `config.json` it loads under, which every map of it
    keeps, as vLLM keeps the config it resolved at startup."""

    directory: str
    config: dict[str, object]

    def mapped(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now."""
        checkpoint = engine.Checkpoint.open(self.directory)
        checkpoint.configs["config.json"] = self.config
        return checkpoint


def configured(model: ModelConfig, download_dir: str | None) -> engine.Checkpoint:
    """The checkpoint of `model` as its config alone, from its directory or the Hub, with the
    user's Hugging Face overrides: no weight is mapped or downloaded."""
    path = Path(model.model) / "config.json"
    if not path.parent.is_dir():
        path = Path(
            huggingface_hub.hf_hub_download(
                model.model, "config.json", revision=model.revision, cache_dir=download_dir
            )
        )
    config = json.loads(path.read_bytes()) | overrides(model)
    return engine.Checkpoint({"config.json": config}, {})


def located(model: ModelConfig, download_dir: str | None) -> Location:
    """Where the checkpoint of `model` is, in its directory or downloaded into `download_dir`,
    under its own config with the user's Hugging Face overrides."""
    directory = checkout(model.model, model.revision, download_dir)
    config = json.loads((Path(directory) / "config.json").read_bytes())
    return Location(directory, config | overrides(model))


def overrides(model: ModelConfig) -> dict[str, object]:
    """The user's Hugging Face overrides of `model`'s own config, which vLLM's resolved config
    renames; a callable override rewrites it for vLLM's model classes alone."""
    return {} if callable(model.hf_overrides) else model.hf_overrides


def online_quantization(model: ModelConfig, scope: str = "") -> str | None:
    """The method vLLM's options ask a load to quantize the checkpoint of `model` by, or none; a
    quantized checkpoint refuses one, naming the option within `scope`."""
    if model.model_arch_config.quantization_config is None:
        return model.quantization
    # vLLM itself refuses a --quantization other than the checkpoint's own method.
    if model.quantization_config is not None:
        raise Refused(
            f"{scope}quantization_config",
            "quantizes no layer a quantized checkpoint leaves unquantized",
        )
    return None


def verify(
    model: ModelConfig,
    load: LoadConfig,
    option: str,
    build: Callable[[engine.Checkpoint], Stored],
) -> Stored:
    """The stored engine model `build` constructs from the checkpoint of `model`, where `load`
    finds it, refused under `option` if it cannot. The config alone decides first, so a refused
    checkpoint downloads no weight."""
    try:
        _ = build(configured(model, load.download_dir))
        return build(located(model, load.download_dir).mapped())
    except (NotImplementedError, ValueError) as error:
        raise Refused(option, str(error)) from None
