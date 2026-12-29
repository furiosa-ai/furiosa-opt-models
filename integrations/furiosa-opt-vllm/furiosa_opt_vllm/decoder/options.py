"""How a decoder loads: the engine root that serves a checkpoint and its keyword options.

- `options` builds them from vLLM's config, and `quantization` the one a load gives a BF16
  checkpoint, so the engine alone decides which chips, cache dtypes, models and LoRA adapters load.
- `verify` refuses a checkpoint the engine cannot load, or LoRA settings past the adapter terms it
  compiles, before the engine core starts, whose startup error vLLM reports without its reason.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Required, TypeAlias, TypedDict, TypeVar

from vllm import envs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder.contracts import CACHE_DTYPES

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]


class Options(TypedDict, total=False):
    """Keyword options of the engine's decoder roots."""

    chips: Required[int]
    kv_cache: str | None
    architecture: str
    batch_invariant: bool
    quantization: engine.Quantization | None
    adapters: bool


QUANTIZATION: Final = (
    "quantizes a BF16 checkpoint at load only with --quantization fp8_per_tensor: E4M3 weights "
    "under one scale per tensor, which the projections restore to BF16"
)


def quantization(config: ModelConfig) -> engine.Quantization | None:
    """The quantization vLLM's `--quantization` and `--quantization-config` ask a load of
    `config`'s BF16 checkpoint for, or none to load the checkpoint's own weights; refuses what the
    engine does not apply."""
    from vllm.config.quantization import ONLINE_QUANT_SHORTHAND_NAMES, resolve_quantization_config
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticChannelSym,
        kFp8StaticTensorSym,
    )

    method = checkpoint.online_quantization(config)
    if method is None:
        return None
    if method not in ONLINE_QUANT_SHORTHAND_NAMES:
        raise Refused("quantization", QUANTIZATION)
    settings = resolve_quantization_config(method, config.quantization_config)
    if settings is not None and settings.ignore:
        raise Refused("quantization_config.ignore", "quantizes every projection at load")
    if settings is not None and settings.targets is not None:
        raise Refused("quantization_config.targets", "quantizes every projection at load")
    weight = None if settings is None or settings.linear is None else settings.linear.weight
    if weight == kFp8StaticChannelSym:
        # vLLM serves per-channel FP8 only with activations quantized per token (no BF16 inputs).
        raise Refused(
            "quantization",
            (
                "keeps activations in BF16, which vLLM's fp8_per_channel quantizes per token; "
                "use --quantization fp8_per_tensor"
            ),
        )
    if settings is None or settings.linear is None or weight != kFp8StaticTensorSym:
        raise Refused("quantization", QUANTIZATION)
    # vLLM picks each online method's activation quantization itself; an override asks for FP8 ones.
    if settings.linear.activation is not None:
        raise Refused(
            "quantization_config.linear.activation",
            "takes no activation quantization; the projections take BF16 activations",
        )
    if config.is_moe and settings.moe is not None:
        raise Refused("quantization", "quantizes no routed experts at load")
    return engine.Quantization.FP8_PER_TENSOR


def shared(parallel: ParallelConfig, cache_dtype: str | None) -> Options:
    """The keyword options a target and a draft model both load with."""
    return {
        "chips": parallel.tensor_parallel_size,
        "kv_cache": cache_dtype,
        "batch_invariant": bool(envs.VLLM_BATCH_INVARIANT),
    }


def options(config: VllmConfig) -> Options:
    """Keyword options of the engine's decoder roots from `config`: chips, cache dtype, batch
    invariance, the base architecture when vLLM pools the hidden rows of a causal model, LoRA
    adapters, and the quantization vLLM asks of a BF16 checkpoint."""
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES
    from vllm.model_executor.models import ModelRegistry

    model = config.model_config
    stored = getattr(model.hf_text_config, "quantization_config", None) or {}
    if (
        model.hf_text_config.model_type == "llama"
        and stored.get("format") == "naive-quantized"
        and config.cache_config.enable_prefix_caching
    ):
        raise Refused(
            "enable_prefix_caching",
            "requires --no-enable-prefix-caching for Llama 3.1 FP8 dynamic",
        )
    loads = shared(config.parallel_config, CACHE_DTYPES[config.cache_config.cache_dtype])
    if model.convert_type == "embed" and not ModelRegistry.is_pooling_model(
        model.architectures, model
    ):
        base = MODEL_MAPPING_NAMES.get(model.hf_text_config.model_type)
        if base is None:
            raise Refused(
                "convert", f"finds no base model of {model.hf_text_config.model_type} to embed"
            )
        loads["architecture"] = base
    loads["adapters"] = config.lora_config is not None
    loads["quantization"] = quantization(model)
    return loads


def root(stored: engine.Checkpoint, options: Options) -> Root[engine.host.Storage]:
    """The engine root that serves `stored` under `options`, reading no weight: its causal model,
    whose calls return greedy tokens, its base model, which returns hidden rows, or its sequence
    classifier; a checkpoint none serves is refused with the first root's reason."""
    refusals: list[NotImplementedError] = []
    for candidate in (engine.CausalLM, engine.Decoder, engine.Classifier):
        try:
            return candidate(stored, **options)
        except NotImplementedError as error:
            refusals.append(error)
    raise refusals[0]


def verify(config: VllmConfig) -> None:
    """Refuse the checkpoint of `config` unless the engine loads it, and LoRA settings past its
    limits: a rank above theirs, or more adapters in a batch than a call runs."""
    loads = options(config)
    model = checkpoint.verify(
        config.model_config, config.load_config, "model", lambda stored: root(stored, loads)
    )
    lora, limits = config.lora_config, model.spec.adapters
    if lora is None:
        return
    assert limits is not None, "options for LoRA select a model that runs adapters"
    if lora.max_lora_rank > limits.rank:
        raise Refused("max_lora_rank", f"supports max_lora_rank up to {limits.rank}")
    if lora.max_loras > limits.slots:
        raise Refused("max_loras", f"supports max_loras up to {limits.slots}")
