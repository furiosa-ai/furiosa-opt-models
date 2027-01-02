"""Refuse an encoder-only instance the engine cannot serve, before the engine core starts,
and open the encoders of one it can."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, refusing
from furiosa_opt_vllm.bindings import POSITIONED
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.decoder.config.online import online_quantization

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig

T = TypeVar("T")


def verify(config: VllmConfig) -> None:
    """Refuse `config` unless the plugin reads its processor and the engine serves its encoders, on
    the one chip and with the BF16 weights they run with."""
    model = config.model_config
    if POSITIONED not in model.architectures:
        raise Refused(
            "model",
            "no vLLM encoder input adapter is registered for architectures "
            + str(tuple(model.architectures)),
        )
    if config.parallel_config.tensor_parallel_size != 1:
        raise Refused(
            "tensor_parallel_size",
            "loads the encoder-only model on one chip, which requires tensor_parallel_size=1",
        )
    if online_quantization(model) is not None:
        raise Refused("quantization", "quantizes no media encoder at load")
    with refusing("model"):
        _ = encoders(Source.of(model, config.load_config.download_dir).config())


def encoders(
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
