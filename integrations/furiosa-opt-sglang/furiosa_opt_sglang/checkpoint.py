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

    from sglang.srt.configs.model_config import ModelConfig


@dataclass(slots=True)
class Source:
    """A checkpoint as SGLang names it: a directory, or a Hub repository at `revision` that
    downloads into `cache`. `overrides` replace fields of its own config.

    Its config stays as first read and its files where they were first found, as SGLang keeps the
    config it resolved at startup, so a decoder that wakes or reloads opens the same checkpoint."""

    model: str
    revision: str | None
    overrides: Mapping[str, JsonValue]
    cache: str | None = None
    # The directory of its files: a repository has none until it is opened.
    directory: Path | None = field(init=False)
    _config: dict[str, JsonValue] | None = field(default=None, init=False, repr=False)

    @classmethod
    def of(cls, model: ModelConfig, cache: str | None = None) -> Self:
        """The checkpoint of `model` under the user's overrides."""
        # The checkpoint's own config retains head geometry that SGLang rewrites for its kernels.
        return cls(model.model_path, model.revision, model.model_override_args or {}, cache)

    def __post_init__(self) -> None:
        path = Path(self.model)
        self.directory = path.resolve() if path.is_dir() else None

    def config(self) -> engine.Checkpoint:
        """The checkpoint as its config alone: no weight is mapped or downloaded."""
        if self._config is None:
            path = (
                huggingface_hub.hf_hub_download(
                    self.model, "config.json", revision=self.revision, cache_dir=self.cache
                )
                if self.directory is None
                else self.directory / "config.json"
            )
            own = TypeAdapter(dict[str, JsonValue]).validate_json(Path(path).read_bytes())
            self._config = own | dict(self.overrides)
        return engine.Checkpoint({"config.json": dict(self._config)}, {})

    def open(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now. The first open of a
        repository downloads its safetensors, else its binary weights."""
        if self.directory is None:

            def download(suffix: str) -> Path:
                patterns = ["config.json", f"*.{suffix}*", "*.pt"]
                return Path(
                    huggingface_hub.snapshot_download(
                        self.model,
                        revision=self.revision,
                        cache_dir=self.cache,
                        allow_patterns=patterns,
                    )
                )

            directory = download("safetensors")
            if not any(directory.glob("*.safetensors")):
                directory = download("bin")
            self.directory = directory.resolve()
        checkpoint = engine.Checkpoint.open(str(self.directory))
        checkpoint.configs |= self.config().configs
        return checkpoint
