"""A framework model's checkpoint: its `Source`, and the `Location` of its files once fetched."""

from __future__ import annotations

from dataclasses import dataclass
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

    def fetch(self) -> Location:
        """Where the checkpoint's files are, downloading its safetensors, else binary weights."""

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
        return Location(directory, self._config(Path(directory) / "config.json"))

    def verify(self, option: str, build: Callable[[engine.Checkpoint], Stored]) -> Stored:
        """What `build` constructs from the checkpoint, refused under `option` if it cannot. The
        config alone decides first, so a refused checkpoint downloads no weight."""
        with refusing(option):
            _ = build(self.stored())
            return build(self.fetch().open())

    def _config(self, path: Path) -> dict[str, JsonValue]:
        own = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
        return own | dict(self.overrides)


@dataclass(frozen=True, slots=True)
class Location:
    """A checkpoint's local directory and the `config.json` it loads under, which every map of it
    keeps, as vLLM keeps the config it resolved at startup."""

    directory: str
    config: dict[str, JsonValue]

    def open(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now."""
        checkpoint = engine.Checkpoint.open(self.directory)
        checkpoint.configs["config.json"] = self.config
        return checkpoint
