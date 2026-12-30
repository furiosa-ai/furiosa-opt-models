"""Refuse an encoder-only instance the engine cannot serve, before the engine core starts,
and open the encoders of one it can."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, refusing
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.decoder.config.online import online_quantization
from furiosa_opt_vllm.encoder.inputs import adapter_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig

T = TypeVar("T")


def stored(
    checkpoint: engine.Checkpoint,
) -> tuple[engine.Vision[engine.host.Storage] | None, engine.Audio[engine.host.Storage] | None]:
    """The vision and audio encoders `checkpoint` serves on one chip, reading no weight."""
    refusals: list[NotImplementedError] = []

    def served(model: Callable[..., T]) -> T | None:
        try:
            return model(checkpoint, chips=1)
        except NotImplementedError as error:
            refusals.append(error)
            return None

    vision, audio = served(engine.Vision), served(engine.Audio)
    if vision is None and audio is None:
        raise refusals[0]
    return vision, audio


def verify(config: VllmConfig) -> None:
    """Refuse `config` unless an adapter reads its processor and the engine serves its encoders, on
    the one chip and with the BF16 weights they run with."""
    # The architecture decides before verification may access or download weights.
    with refusing("model"):
        _ = adapter_for(config.model_config.architectures)
    if config.parallel_config.tensor_parallel_size != 1:
        raise Refused(
            "tensor_parallel_size",
            "loads the encoder-only model on one chip, which requires tensor_parallel_size=1",
        )
    if online_quantization(config.model_config) is not None:
        raise Refused("quantization", "quantizes no media encoder at load")
    source = Source.of(config.model_config, config.load_config.download_dir)
    _ = source.verify("model", stored)
