"""A framework model's checkpoint, opened from the `Source` that the framework names."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Self

import huggingface_hub
from pydantic import JsonValue, TypeAdapter

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sglang.srt.configs.model_config import ModelConfig


@dataclass(frozen=True, slots=True)
class Source:
    """A checkpoint as SGLang names it: a directory, or a Hub repository at `revision` that
    downloads into `cache`. `overrides` replace fields of its own config."""

    model: str
    revision: str | None
    overrides: Mapping[str, JsonValue]
    cache: str | None = None

    @classmethod
    def of(cls, model: ModelConfig, cache: str | None = None) -> Self:
        """The checkpoint of `model` under the user's overrides."""
        # The checkpoint's own config retains head geometry that SGLang rewrites for its kernels.
        return cls(model.model_path, model.revision, model.model_override_args or {}, cache)

    def stored(self) -> engine.Checkpoint:
        """The checkpoint as its config alone: no weight is mapped or downloaded."""
        path = Path(self.model) / "config.json"
        if not Path(self.model).is_dir():
            path = Path(
                huggingface_hub.hf_hub_download(
                    self.model, "config.json", revision=self.revision, cache_dir=self.cache
                )
            )
        return engine.Checkpoint({"config.json": self._config(path)}, {})

    def fetch(self) -> Self:
        """This checkpoint as the directory of its files, downloading its safetensors, else binary
        weights. Every open of it keeps the config fields it has now, as SGLang keeps the config it
        resolved at startup."""

        def download(suffix: str) -> str:
            return huggingface_hub.snapshot_download(
                self.model,
                revision=self.revision,
                cache_dir=self.cache,
                allow_patterns=["config.json", f"*.{suffix}*", "*.pt"],
            )

        directory = Path(self.model)
        if not directory.is_dir():
            directory = Path(download("safetensors"))
            if not any(directory.glob("*.safetensors")):
                directory = Path(download("bin"))
        config = self._config(directory / "config.json")
        return replace(self, model=str(directory.resolve()), revision=None, overrides=config)

    def open(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now, fetching them first."""
        source = self.fetch()
        checkpoint = engine.Checkpoint.open(source.model)
        checkpoint.configs["config.json"] = dict(source.overrides)
        return checkpoint

    def _config(self, path: Path) -> dict[str, JsonValue]:
        own = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
        return own | dict(self.overrides)
