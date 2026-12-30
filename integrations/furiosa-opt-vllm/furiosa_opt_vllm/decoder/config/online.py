"""The quantization vLLM asks a load of a BF16 checkpoint for."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.config import Contract, refuse

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.config.quantization import QuantizationConfigArgs


QUANTIZATION: Final = (
    "quantizes a BF16 checkpoint at load only with --quantization fp8_per_tensor: E4M3 weights "
    "under one scale per tensor, which the projections restore to BF16"
)


def online_quantization(model: ModelConfig, scope: str = "") -> str | None:
    """The method vLLM's options ask a load to quantize the checkpoint of `model` by, or none; a
    quantized checkpoint refuses one, naming the option within `scope`."""
    if model.model_arch_config.quantization_config is None:
        return model.quantization
    # vLLM itself refuses a --quantization other than the checkpoint's own method.
    if model.quantization_config is not None:
        raise Refused(
            f"{scope}quantization_config",
            "quantizes no layer a quantized checkpoint leaves unquantized",
        )
    return None


def quantization(config: ModelConfig) -> engine.Quantization | None:
    """The quantization vLLM's `--quantization` and `--quantization-config` ask a load of
    `config`'s BF16 checkpoint for, or none to load the checkpoint's own weights; refuses what the
    engine does not apply."""
    from vllm.config.quantization import ONLINE_QUANT_SHORTHAND_NAMES, resolve_quantization_config
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticChannelSym,
        kFp8StaticTensorSym,
    )

    method = online_quantization(config)
    if method is None:
        return None
    settings = (
        resolve_quantization_config(method, config.quantization_config)
        if method in ONLINE_QUANT_SHORTHAND_NAMES
        else None
    )
    if settings is None:
        raise Refused("quantization", QUANTIZATION)
    contracts: tuple[Contract[QuantizationConfigArgs], ...] = (
        Contract(
            "quantization_config.ignore",
            lambda q: not q.ignore,
            "quantizes every projection at load",
        ),
        Contract(
            "quantization_config.targets",
            lambda q: q.targets is None,
            "quantizes every projection at load",
        ),
        # vLLM serves per-channel FP8 only with activations quantized per token (no BF16 inputs).
        Contract(
            "quantization",
            lambda q: q.linear is None or q.linear.weight != kFp8StaticChannelSym,
            "keeps activations in BF16, which vLLM's fp8_per_channel quantizes per token; "
            + "use --quantization fp8_per_tensor",
        ),
        Contract(
            "quantization",
            lambda q: q.linear is not None and q.linear.weight == kFp8StaticTensorSym,
            QUANTIZATION,
        ),
        # vLLM picks each online method's activation quantization itself; an override asks for FP8.
        Contract(
            "quantization_config.linear.activation",
            lambda q: q.linear is None or q.linear.activation is None,
            "takes no activation quantization; the projections take BF16 activations",
        ),
        Contract(
            "quantization",
            lambda q: not config.is_moe or q.moe is None,
            "quantizes no routed experts at load",
        ),
    )
    refuse(contracts, settings)
    return engine.Quantization.FP8_PER_TENSOR
