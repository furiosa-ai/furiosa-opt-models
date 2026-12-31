"""A framework model's checkpoint, opened from the `Source` that the framework names."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Self, TypeVar

import huggingface_hub
from pydantic import JsonValue, TypeAdapter

import furiosa_opt_models as engine
from furiosa_opt_vllm import refusing

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from vllm.config import ModelConfig

Stored = TypeVar("Stored")


@dataclass(frozen=True, slots=True)
class Source:
    """A checkpoint as vLLM names it: a directory, or a Hub repository at `revision` that downloads
    into `cache`. `overrides` replace fields of its own config."""

    model: str
    revision: str | None
    overrides: Mapping[str, JsonValue]
    cache: str | None = None

    @classmethod
    def of(cls, model: ModelConfig, cache: str | None = None) -> Self:
        """The checkpoint of `model` under the user's Hugging Face overrides."""
        # vLLM's resolved config renames fields, and a callable rewrites it for its own classes.
        overrides = {} if callable(model.hf_overrides) else model.hf_overrides
        return cls(model.model, model.revision, overrides, cache)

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
        weights. Every open of it keeps the config fields it has now, as vLLM keeps the config it
        resolved at startup."""

        def download(suffix: str) -> str:
            return huggingface_hub.snapshot_download(
                self.model,
                revision=self.revision,
                cache_dir=self.cache,
                allow_patterns=["config.json", f"*.{suffix}*", "*.pt"],
            )

        directory = self.model
        if not Path(directory).is_dir():
            directory = download("safetensors")
            if not any(Path(directory).glob("*.safetensors")):
                directory = download("bin")
        config = self._config(Path(directory) / "config.json")
        return replace(self, model=directory, revision=None, overrides=config)

    def open(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now, fetching them first."""
        source = self.fetch()
        checkpoint = engine.Checkpoint.open(source.model)
        checkpoint.configs["config.json"] = dict(source.overrides)
        return checkpoint

    def verify(self, option: str, build: Callable[[engine.Checkpoint], Stored]) -> Stored:
        """What `build` constructs from the checkpoint, refused under `option` if it cannot. The
        config alone decides first, so a refused checkpoint downloads no weight."""
        with refusing(option):
            _ = build(self.stored())
            return build(self.open())

    def _config(self, path: Path) -> dict[str, JsonValue]:
        own = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
        return own | dict(self.overrides)
