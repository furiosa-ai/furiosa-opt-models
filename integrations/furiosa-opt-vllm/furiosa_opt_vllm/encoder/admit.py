"""Refuse an encoder-only instance the engine cannot serve, before the engine core starts,
and open the encoders of one it can."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.encoder.adapt import adapter_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig

Stored = TypeVar("Stored")


def stored(
    checkpoint: engine.Checkpoint,
) -> tuple[engine.Vision[engine.host.Storage] | None, engine.Audio[engine.host.Storage] | None]:
    """The vision and audio encoders `checkpoint` serves on one chip, reading no weight."""
    refusals: list[NotImplementedError] = []

    def served(root: Callable[..., Stored]) -> Stored | None:
        try:
            return root(checkpoint, chips=1)
        except NotImplementedError as error:
            refusals.append(error)
            return None

    vision, audio = served(engine.Vision), served(engine.Audio)
    if vision is None and audio is None:
        raise refusals[0]
    return vision, audio


def options(config: VllmConfig) -> None:
    """Refuse `config`'s load options past the one chip and BF16 weights an encoder runs with."""
    if config.parallel_config.tensor_parallel_size != 1:
        raise Refused(
            "tensor_parallel_size",
            "loads the encoder-only model on one chip, which requires tensor_parallel_size=1",
        )
    if checkpoint.online_quantization(config.model_config) is not None:
        raise Refused("quantization", "quantizes no media encoder at load")


def verify(config: VllmConfig) -> None:
    """Refuse `config` unless an adapter reads its processor and the engine serves its encoders."""
    # The architecture decides before verification may access or download weights.
    try:
        _ = adapter_for(config.model_config.architectures)
    except NotImplementedError as error:
        raise Refused("model", str(error)) from None
    options(config)
    _ = checkpoint.verify(config.model_config, config.load_config, "model", stored)
