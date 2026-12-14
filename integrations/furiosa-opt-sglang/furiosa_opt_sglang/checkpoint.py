"""Resolve a checkpoint and bind the text model it serves to SGLang's pooling."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pydantic import JsonValue, TypeAdapter

if TYPE_CHECKING:
    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.decoder import Decoder
    from furiosa_opt_sglang.generation.model import Model


def config_json(directory: str, revision: str | None) -> dict[str, JsonValue]:
    """The config of the checkpoint at `directory`, local or on the Hub: no weight is downloaded."""
    import huggingface_hub

    path = Path(directory) / "config.json"
    if not path.parent.is_dir():
        path = Path(huggingface_hub.hf_hub_download(directory, "config.json", revision=revision))
    return TypeAdapter(dict[str, JsonValue]).validate_json(path.read_bytes())


def configured(config: Mapping[str, JsonValue]) -> engine.Checkpoint:
    """A checkpoint of `config` alone: no weight is mapped or downloaded."""
    import furiosa_opt_engine as engine

    with tempfile.TemporaryDirectory() as empty:
        return engine.Checkpoint(empty, config=dict(config))


def quantization_file(directory: str, revision: str | None) -> bool:
    """Whether the checkpoint at `directory` has an `hf_quant_config.json`, from which SGLang reads
    a quantization its config.json does not declare; a failed Hub lookup reads as none, as in
    SGLang."""
    import huggingface_hub

    if Path(directory).is_dir():
        return (Path(directory) / "hf_quant_config.json").is_file()
    try:
        return huggingface_hub.file_exists(directory, "hf_quant_config.json", revision=revision)
    except Exception:  # noqa: BLE001
        return False


def checkout(directory: str, revision: str | None) -> str:
    """A local checkpoint directory, downloading safetensors, else binary weights, when remote."""
    import huggingface_hub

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


def text(core: Decoder) -> Model:
    """A text model over `core`, pooling the last row of each sequence."""
    from sglang.srt.layers.pooler import Pooler, PoolingType

    from furiosa_opt_sglang.generation.model import Model

    return Model(core, Pooler(PoolingType.LAST, normalize=True))
