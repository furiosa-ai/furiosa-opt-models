"""A framework model's checkpoint, opened from the `Source` that the framework names."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Self

import huggingface_hub
from pydantic import JsonValue, TypeAdapter

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.config import ModelConfig


@dataclass(slots=True)
class Source:
    """A checkpoint as vLLM names it: a directory, or a Hub repository at `revision` that downloads
    into `cache`. `overrides` replace fields of its own config.

    `config` decides whether a model serves it before `open` fetches a weight.
    """

    model: str
    revision: str | None
    overrides: Mapping[str, JsonValue]
    cache: str | None = None
    # The directory and the configs of the first `open`, which every later one keeps, as vLLM keeps
    # the config it resolved at startup.
    pinned: tuple[Path, dict[str, JsonValue]] | None = field(default=None, init=False)

    @classmethod
    def of(cls, model: ModelConfig, cache: str | None = None) -> Self:
        """The checkpoint of `model` under the user's Hugging Face overrides."""
        # vLLM's resolved config renames fields, and a callable rewrites it for its own classes.
        overrides = {} if callable(model.hf_overrides) else model.hf_overrides
        return cls(model.model, model.revision, overrides, cache)

    def config(self) -> engine.Checkpoint:
        """The checkpoint as its configs alone: no weight is mapped or downloaded."""
        configs = self._configs() if self.pinned is None else self.pinned[1]
        return engine.Checkpoint(dict(configs), {})

    def open(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now. The first call downloads
        them; a directory gone since then is an `OSError`."""
        if self.pinned is None:
            self.pinned = self._fetch()
        directory, configs = self.pinned
        return engine.Checkpoint(
            engine.checkpoint.configs(directory) | configs, engine.checkpoint.tensors(directory)
        )

    def _configs(self) -> dict[str, JsonValue]:
        path = Path(self.model) / "config.json"
        if not Path(self.model).is_dir():
            path = Path(
                huggingface_hub.hf_hub_download(
                    self.model, "config.json", revision=self.revision, cache_dir=self.cache
                )
            )
        return self._parse(path)

    def _fetch(self) -> tuple[Path, dict[str, JsonValue]]:
        """The directory of the files, downloading safetensors, else binary weights."""
        directory = Path(self.model)
        if not directory.is_dir():
            for suffix in ("safetensors", "bin"):
                directory = Path(
                    huggingface_hub.snapshot_download(
                        self.model,
                        revision=self.revision,
                        cache_dir=self.cache,
                        allow_patterns=["config.json", f"*.{suffix}*", "*.pt"],
                    )
                )
                if any(directory.glob("*.safetensors")):
                    break
        return directory.resolve(), self._parse(directory / "config.json")

    def _parse(self, path: Path) -> dict[str, JsonValue]:
        own = TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())
        return {"config.json": own | dict(self.overrides)}
