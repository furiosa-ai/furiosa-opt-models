"""Refuse an encoder-only server the engine cannot serve, before a scheduler starts, and
open the encoders of one it can."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.checkpoint import configured
from furiosa_opt_sglang.encoder.adapt import adapter_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

    from furiosa_opt_sglang.platform import Resolved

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


def options(resolved: Resolved, tensor: int, *, speculative: bool) -> None:
    """Refuse the options an encoder on one chip, with BF16 weights and no cache, would ignore."""
    for unserved, option, requirement in (
        (
            tensor != 1,
            "tp_size",
            "loads the encoder-only model on one chip, which requires tp_size=1",
        ),
        (
            resolved.kv_cache_dtype != "auto",
            "kv_cache_dtype",
            "uses no KV cache in --encoder-only mode",
        ),
        (
            resolved.enable_deterministic_inference,
            "enable_deterministic_inference",
            "applies to decoder attention only",
        ),
        (
            resolved.enable_hierarchical_cache,
            "enable_hierarchical_cache",
            "uses no KV cache in --encoder-only mode",
        ),
        (
            speculative,
            "speculative_algorithm",
            "serves no speculative decoding in --encoder-only mode",
        ),
        (
            resolved.quantization is not None,
            "quantization",
            "loads the encoder's own BF16 weights; omit --quantization",
        ),
    ):
        if unserved:
            raise Refused(option, requirement)


def verify(model_config: ModelConfig) -> None:
    """Refuse `model_config` unless an adapter reads its processor and the engine serves its
    encoders, from its config alone."""
    try:
        _ = adapter_for(getattr(model_config.hf_config, "architectures", None) or ())
        # The encoder reads no weight the language model's quantization covers.
        _ = stored(configured(model_config))
    except (NotImplementedError, ValueError) as error:
        raise Refused("model_path", str(error)) from None


def allow(original: Callable[..., object], server_args: ServerArgs) -> object:
    """Admit registered engine encoder adapters through SGLang's EPD architecture allowlist."""
    from sglang.srt.arg_groups.pd_disaggregation_hook import model_config_of, resolving_view

    config = resolving_view(server_args)
    if not config.encoder_only:
        return original(server_args)
    model_config = model_config_of(server_args)
    try:
        adapter = adapter_for(getattr(model_config.hf_config, "architectures", None) or ())
    except NotImplementedError:
        return original(server_args)

    try:
        return original(server_args)
    except ValueError as error:
        # SGLang 0.5.22 raises this ValueError last in handle_encoder_disaggregation, after all
        # flag and transfer checks, and exposes no allowlist hook.
        if any(
            str(error).startswith(
                f"Model type {arch} is not supported for encoder disaggregation. "
                + "Supported architectures: "
            )
            for arch in adapter.architectures
        ):
            return None
        raise
