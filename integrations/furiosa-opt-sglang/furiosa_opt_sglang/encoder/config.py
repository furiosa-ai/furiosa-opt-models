"""Refuse an encoder-only server the engine cannot serve, before a scheduler starts, and
open the encoders of one it can."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, TypeVar

import furiosa_opt_models as engine
from furiosa_opt_sglang import refusing
from furiosa_opt_sglang.bindings import POSITIONED
from furiosa_opt_sglang.checkpoint import Source
from furiosa_opt_sglang.config import Contract
from furiosa_opt_sglang.encoder.inputs import admit

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

T = TypeVar("T")

UNCACHED: Final = "uses no KV cache in --encoder-only mode"


# The decoder options an encoder would ignore, at the values that describe it: one chip, its own
# BF16 weights and no cache.
ENCODER_ONLY: Final = (
    Contract(
        "tp_size",
        Contract.one_of(1),
        "loads the encoder-only model on one chip, which requires tp_size=1",
    ),
    Contract("kv_cache_dtype", Contract.one_of("auto"), UNCACHED),
    Contract.off("enable_deterministic_inference", "applies to decoder attention only"),
    Contract.off("enable_hierarchical_cache", UNCACHED),
    Contract.absent(
        "speculative_algorithm", "serves no speculative decoding in --encoder-only mode"
    ),
    Contract.absent("quantization", "loads the encoder's own BF16 weights; omit --quantization"),
)


def verify(model_config: ModelConfig) -> None:
    """Refuse `model_config` unless the plugin reads its processor and the engine serves its
    encoders, from its config alone."""
    with refusing("model_path"):
        admit(model_config.hf_config.architectures or ())
        # The encoder reads no weight the language model's quantization covers.
        _ = encoders(Source.of(model_config).config())


def allow(original: Callable[..., object], server_args: ServerArgs) -> object:
    """Admit registered engine encoder adapters through SGLang's EPD architecture allowlist."""
    from sglang.srt.arg_groups.pd_disaggregation_hook import model_config_of, resolving_view

    config = resolving_view(server_args)
    if not config.encoder_only:
        return original(server_args)
    model_config = model_config_of(server_args)
    try:
        admit(model_config.hf_config.architectures or ())
    except NotImplementedError:
        return original(server_args)

    try:
        return original(server_args)
    except ValueError as error:
        # SGLang 0.5.22 raises this ValueError last in handle_encoder_disaggregation, after all
        # flag and transfer checks, and exposes no allowlist hook.
        if str(error).startswith(
            f"Model type {POSITIONED} is not supported for encoder disaggregation. "
            + "Supported architectures: "
        ):
            return None
        raise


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
