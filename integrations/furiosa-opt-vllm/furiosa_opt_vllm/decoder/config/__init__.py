"""The options a decoder serves and loads with.

- `refuse_unserved` applies the contracts of adapters, speculative decoding and cache offloading.
- `verify` selects the engine root of the checkpoint from its config alone, so that a refusal
  reaches the user before the engine core starts or a weight is downloaded.
- `options` builds the keyword options that `root` opens the checkpoint with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Required, TypeAlias, TypedDict, TypeVar

from vllm import envs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, refusing
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.config import CACHE_DTYPES, refuse
from furiosa_opt_vllm.decoder.config.drafting import DRAFT_MODEL, SPECULATION
from furiosa_opt_vllm.decoder.config.lora import LORA
from furiosa_opt_vllm.decoder.config.offloading import CONNECTORS, OFFLOADING, TRANSFER
from furiosa_opt_vllm.decoder.config.online import quantization

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]


def refuse_unserved(config: VllmConfig) -> None:
    """Refuse the first option of a decoder, its adapters, drafts or cache the plugin does not
    serve."""
    if config.lora_config is not None:
        refuse(LORA, config.lora_config)
    if (speculation := config.speculative_config) is not None:
        refuse(SPECULATION, speculation)
        if speculation.method == "draft_model":
            refuse(DRAFT_MODEL, speculation)
    refuse(CONNECTORS, config)
    if (transfer := config.kv_transfer_config) is not None:
        refuse(TRANSFER, transfer)
        refuse(OFFLOADING, config)


def verify(config: VllmConfig) -> engine.decoder.Spec:
    """What the checkpoint of `config` runs with. Refuses one the engine does not load, and LoRA
    settings past its limits: a rank above theirs, or more adapters in a batch than a call runs."""
    loads = options(config)
    source = Source.of(config.model_config, config.load_config.download_dir)
    with refusing("model"):
        spec = root(source.config(), loads).spec
    lora, limits = config.lora_config, spec.adapters
    if lora is None:
        return spec
    assert limits is not None, "options for LoRA select a model that runs adapters"
    if lora.max_lora_rank > limits.rank:
        raise Refused("max_lora_rank", f"supports max_lora_rank up to {limits.rank}")
    if lora.max_loras > limits.slots:
        raise Refused("max_loras", f"supports max_loras up to {limits.slots}")
    return spec


def chunk(config: VllmConfig, rows: int) -> None:
    """Schedule each prompt in whole chunks of a call's `rows`, by a scheduler of `schedule`, unless
    the operator chose a scheduler."""
    scheduler = config.scheduler_config
    if scheduler.scheduler_cls is not None:
        return
    name = "AsyncScheduler" if scheduler.async_scheduling else "Scheduler"
    scheduler.scheduler_cls = f"furiosa_opt_vllm.decoder.schedule.{name}"
    scheduler.long_prefill_token_threshold = min(
        scheduler.long_prefill_token_threshold or rows, rows, config.model_config.max_model_len
    )


def options(config: VllmConfig) -> Options:
    """Keyword options of the engine's decoder roots from `config`: chips, cache dtype, batch
    invariance, the base architecture when vLLM pools the hidden rows of a causal model, LoRA
    adapters, and the quantization vLLM asks of a BF16 checkpoint."""
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES
    from vllm.model_executor.models import ModelRegistry

    model = config.model_config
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


def shared(parallel: ParallelConfig, cache_dtype: str | None) -> Options:
    """The keyword options a target and a draft model both load with."""
    return {
        "chips": parallel.tensor_parallel_size,
        "kv_cache": cache_dtype,
        "batch_invariant": bool(envs.VLLM_BATCH_INVARIANT),
    }


class Options(TypedDict, total=False):
    """Keyword options of the engine's decoder roots."""

    chips: Required[int]
    kv_cache: str | None
    architecture: str
    batch_invariant: bool
    quantization: engine.Quantization | None
    adapters: bool
