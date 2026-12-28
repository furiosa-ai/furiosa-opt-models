"""Refuse an encoder-only instance the engine cannot serve, before the engine core starts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder.admit import quantization
from furiosa_opt_vllm.encoder.adapt import adapter_for
from furiosa_opt_vllm.encoder.runner import stored

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def options(config: VllmConfig) -> None:
    """Refuse `config`'s load options past the one chip and BF16 weights an encoder runs with."""
    if config.parallel_config.tensor_parallel_size != 1:
        raise Refused(
            "tensor_parallel_size",
            "loads the encoder-only model on one chip, which requires tensor_parallel_size=1",
        )
    if quantization(config.model_config) is not None:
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
