"""The vLLM options the plugin serves, each with the requirement the platform's refusal names.

- `CONTRACTS` checks one option each, after `offload` makes `--kv-offloading-size` select the
  plugin's KV connector, `CONNECTOR`.
- `speculative` parses vLLM's speculative config into the method the plugin drafts with and its
  settings; the platform and the runner, which run in different processes, both parse it.
- `quantization` parses vLLM's quantization options into the quantization a load gives a BF16
  checkpoint, which the platform and the runner both parse too.
- `decoder_options` and `encoder_options` build the keyword options for `engine.Decoder` and
  `engine.Encoder` from vLLM's config, so the engine alone decides which chips, cache dtypes,
  models and LoRA adapters load.
- `verify_checkpoint` refuses a checkpoint the engine cannot load, before the engine core starts,
  whose startup error vLLM reports without its reason; `adapters` refuses LoRA settings past the
  adapter terms the engine compiles.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypedDict, assert_never, final

import torch
from typing_extensions import override
from vllm import envs

if TYPE_CHECKING:
    from vllm.config import (
        LoadConfig,
        LoRAConfig,
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
    )
    from vllm.sampling_params import SamplingParams

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.additional import Placement, Section

# The engine's name of the quantization a load gives a BF16 checkpoint's projections.
Quantization: TypeAlias = Literal["fp8_per_tensor"]


class DecoderOptions(TypedDict, total=False):
    """Keyword options passed to `engine.Decoder`."""

    chips: int
    kv_cache: str
    architecture: str
    layers: range
    batch_invariant: bool
    quantization: Quantization
    adapters: bool


class EncoderOptions(TypedDict, total=False):
    """Keyword options passed to `engine.Encoder`."""

    chips: int
    architecture: str


# vLLM's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[str, str | None]] = MappingProxyType(
    {
        "auto": None,
        "bfloat16": "bfloat16",
        "fp8": "float8_e4m3fn",
        "fp8_e4m3": "float8_e4m3fn",
    }
)


# The KV connector `--kv-offloading-size` selects, by the class and module vLLM's factory loads.
CONNECTOR: Final = "RNGDOffloadingConnector"
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.offload"


@final
class Refused(ValueError):
    """A server option the plugin cannot honor, and the requirement it violates."""

    # A plain exception: context managers and pickling set and read exception attributes.
    def __init__(self, option: str, requirement: str) -> None:
        super().__init__(option, requirement)
        self.option = option
        self.requirement = requirement

    @override
    def __str__(self) -> str:
        return f"furiosa-opt-vllm {self.requirement}"


@dataclass(frozen=True, slots=True)
class Contract:
    option: str
    accepts: Callable[[VllmConfig], bool]
    requirement: str


def offload(config: VllmConfig) -> None:
    """Turn `--kv-offloading-size` into the transfer config vLLM derives from it for its own
    connector, naming `CONNECTOR` instead, and take the size: vLLM derives its config after the
    platform's check, from a size it still sees."""
    from vllm.config import KVTransferConfig

    cache = config.cache_config
    if (
        cache.kv_offloading_size is None
        or cache.kv_offloading_backend != "native"
        or envs.VLLM_USE_SIMPLE_KV_OFFLOAD
    ):
        return
    transfer = config.kv_transfer_config or KVTransferConfig()
    transfer.kv_connector = CONNECTOR
    transfer.kv_connector_module_path = CONNECTOR_MODULE
    transfer.kv_role = "kv_both"
    transfer.kv_connector_extra_config["cpu_bytes_to_use"] = cache.kv_offloading_size * (1 << 30)
    config.kv_transfer_config = transfer
    cache.kv_offloading_size = None


@dataclass(frozen=True, slots=True)
class Offloading:
    """What the contracts check of an offloading transfer config through `CONNECTOR`, with its
    `kv_connector_extra_config` keys read as vLLM's offloading reads them."""

    # No spec_name but vLLM's CPUOffloadingSpec, and no spec_module_path.
    cpu_spec: bool
    canonical_layout: bool
    load_failure_policy: Literal["recompute", "fail"]


def offloading(config: VllmConfig) -> Offloading | None:
    """The offloading settings of `config` when it runs through `CONNECTOR`, or none without it."""
    transfer = config.kv_transfer_config
    if transfer is None or transfer.kv_connector != CONNECTOR:
        return None
    extra: Mapping[str, object] = transfer.kv_connector_extra_config
    return Offloading(
        extra.get("spec_name", "CPUOffloadingSpec") == "CPUOffloadingSpec"
        and "spec_module_path" not in extra,
        bool(extra.get("canonical_layout")),
        transfer.kv_load_failure_policy,
    )


def engine_cache(model: ModelConfig | None) -> bool:
    """Whether the engine holds `model`'s cache: the paged attention cache of a generating decoder
    with no recurrent state or encoder memory."""
    return model is None or (
        model.runner_type == "generate" and not (model.has_inner_state or model.is_encoder_decoder)
    )


# The projections the engine adds an adapter's updates to, in BF16, and the packed projections
# vLLM names instead of some of them.
PROJECTIONS: Final = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)
PACKED: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}
)

LORA: Final[tuple[tuple[str, Callable[[LoRAConfig], bool], str], ...]] = (
    (
        "lora_target_modules",
        lambda c: (
            c.target_modules is None
            or PROJECTIONS
            <= {name for target in c.target_modules for name in PACKED.get(target, (target,))}
        ),
        "applies LoRA to every attention and MLP projection together",
    ),
    (
        "lora_dtype",
        lambda c: c.lora_dtype in ("auto", "bfloat16", torch.bfloat16),
        "keeps LoRA weights in bfloat16",
    ),
    ("fully_sharded_loras", lambda c: not c.fully_sharded_loras, "shards no LoRA computation"),
    ("default_mm_loras", lambda c: not c.default_mm_loras, "applies no LoRA per modality"),
    (
        "enable_tower_connector_lora",
        lambda c: not c.enable_tower_connector_lora,
        "applies no LoRA to vision towers or connectors",
    ),
    (
        "enable_mixed_moe_lora_format",
        lambda c: not c.enable_mixed_moe_lora_format,
        "applies no LoRA to experts",
    ),
    (
        "enable_moe_shared_loras",
        lambda c: not c.enable_moe_shared_loras,
        "applies no LoRA to experts",
    ),
    (
        "max_lora_cls_labels",
        lambda c: c.max_lora_cls_labels is None,
        "applies no LoRA to classification heads",
    ),
)


CONTRACTS: Final = (
    Contract(
        "data_parallel_size",
        lambda c: (
            c.parallel_config.data_parallel_size == 1
            or c.model_config is None
            or not c.model_config.is_moe
        ),
        "requires data_parallel_size=1 for a mixture-of-experts model",
    ),
    Contract(
        "data_parallel_backend",
        lambda c: c.parallel_config.data_parallel_backend == "mp",
        "requires data_parallel_backend=mp",
    ),
    Contract(
        "data_parallel_size",
        lambda c: c.parallel_config.data_parallel_size == 1 or c.speculative_config is None,
        "requires data_parallel_size=1 with speculative decoding",
    ),
    Contract(
        "pipeline_parallel_size",
        lambda c: c.parallel_config.pipeline_parallel_size == 1,
        "requires pipeline_parallel_size=1",
    ),
    Contract(
        "prefill_context_parallel_size",
        lambda c: c.parallel_config.prefill_context_parallel_size == 1,
        "requires prefill_context_parallel_size=1",
    ),
    Contract(
        "decode_context_parallel_size",
        lambda c: c.parallel_config.decode_context_parallel_size == 1,
        "requires decode_context_parallel_size=1",
    ),
    Contract("nnodes", lambda c: c.parallel_config.nnodes == 1, "requires nnodes=1"),
    Contract(
        "enable_expert_parallel",
        lambda c: not c.parallel_config.enable_expert_parallel,
        "serves no expert parallelism",
    ),
    Contract(
        "enable_lora",
        lambda c: not c.is_mm_encoder_only or c.lora_config is None,
        "applies LoRA only to a decoder, which an encoder-only instance does not run",
    ),
    *(
        Contract(
            option,
            lambda c, accepts=accepts: c.lora_config is None or accepts(c.lora_config),
            requirement,
        )
        for option, accepts, requirement in LORA
    ),
    Contract(
        "enable_return_routed_experts",
        lambda c: not c.aux_output_config.enable_return_routed_experts,
        "returns no routed experts",
    ),
    Contract(
        "kv_offloading_backend",
        lambda c: (
            c.cache_config.kv_offloading_size is None
            or c.cache_config.kv_offloading_backend == "native"
        ),
        "offloads the KV cache with kv_offloading_backend=native",
    ),
    Contract(
        "VLLM_USE_SIMPLE_KV_OFFLOAD",
        lambda c: c.cache_config.kv_offloading_size is None or not envs.VLLM_USE_SIMPLE_KV_OFFLOAD,
        f"offloads through {CONNECTOR}, so it serves no VLLM_USE_SIMPLE_KV_OFFLOAD=1",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: (
            c.kv_transfer_config is None
            or c.kv_transfer_config.kv_connector != "OffloadingConnector"
        ),
        f"offloads through {CONNECTOR}, which --kv-offloading-size selects: vLLM's "
        + "OffloadingConnector copies through CUDA streams",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: (
            c.kv_transfer_config is None
            or (
                c.kv_transfer_config.kv_connector == CONNECTOR
                and c.kv_transfer_config.kv_connector_module_path == CONNECTOR_MODULE
            )
        ),
        f"serves no KV connector but {CONNECTOR}, which --kv-offloading-size selects",
    ),
    Contract(
        "kv_connector_extra_config",
        lambda c: (settings := offloading(c)) is None or settings.cpu_spec,
        "keeps offloaded blocks in host memory by vLLM's CPUOffloadingSpec, so it takes no other "
        + "spec_name or spec_module_path",
    ),
    Contract(
        "kv_connector_extra_config",
        lambda c: (settings := offloading(c)) is None or not settings.canonical_layout,
        "keeps offloaded blocks in the device's order, so it takes no canonical_layout",
    ),
    # A failed copy poisons the blocks and host rows it touched, so no request reruns on them.
    Contract(
        "kv_load_failure_policy",
        lambda c: (settings := offloading(c)) is None or settings.load_failure_policy == "fail",
        "stops the engine when an offloaded block fails to copy: kv_load_failure_policy=fail",
    ),
    # vLLM's offloading scheduler ends a job once each of its ranks' workers reports it, and one
    # worker drives every chip of the replica.
    Contract(
        "tensor_parallel_size",
        lambda c: offloading(c) is None or c.parallel_config.tensor_parallel_size == 1,
        "offloads at tensor_parallel_size=1: vLLM awaits each rank; one worker drives all chips",
    ),
    Contract(
        "pipeline_parallel_size",
        lambda c: offloading(c) is None or c.parallel_config.pipeline_parallel_size == 1,
        "offloads at pipeline_parallel_size=1: vLLM awaits each rank; one worker drives all chips",
    ),
    # The worker joins vLLM's process groups as rank 0 of 1, which data parallelism renumbers.
    Contract(
        "data_parallel_size",
        lambda c: offloading(c) is None or c.parallel_config.data_parallel_size == 1,
        "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
    ),
    Contract(
        "kv_offloading_size",
        lambda c: offloading(c) is None or engine_cache(c.model_config),
        "offloads the attention cache of a decoder, not recurrent state or encoder memory",
    ),
    Contract(
        "kv_offloading_size",
        lambda c: offloading(c) is None or not c.is_mm_encoder_only,
        "offloads the attention cache of a decoder, which an encoder-only instance does not run",
    ),
    # Sleep mode frees the cache storage and allocates new storage on waking, while the host tier
    # keeps copying the storage it was built over.
    Contract(
        "enable_sleep_mode",
        lambda c: (
            offloading(c) is None or not (c.model_config and c.model_config.enable_sleep_mode)
        ),
        "offloads the KV cache without sleep mode, which frees the cache its host tier copies",
    ),
    # A consumer needs the checkpoint's language model, which the engine does not serve; of vLLM's
    # connectors, the example one saves a producer's host rows as they are.
    Contract(
        "ec_transfer_config",
        lambda c: (
            c.ec_transfer_config is None
            or (
                c.ec_transfer_config.is_encode_only
                and c.ec_transfer_config.ec_connector == "ECExampleConnector"
            )
        ),
        "serves an encoder cache connector only as an encoder-only ECExampleConnector producer",
    ),
    Contract(
        "VLLM_BATCH_INVARIANT",
        lambda c: not c.is_mm_encoder_only or not envs.VLLM_BATCH_INVARIANT,
        "serves VLLM_BATCH_INVARIANT=1 only for a decoder, which an encoder-only instance does not "
        + "run",
    ),
    Contract(
        "speculative_config",
        lambda c: not c.is_mm_encoder_only or c.speculative_config is None,
        "runs speculative decoding only for a decoder, which an encoder-only instance does not run",
    ),
    Contract(
        "cpu_offload_gb",
        lambda c: c.offload_config.uva.cpu_offload_gb == 0,
        "keeps every weight on the device, so it takes no --cpu-offload-gb",
    ),
    Contract(
        "offload_group_size",
        lambda c: c.offload_config.prefetch.offload_group_size == 0,
        "keeps every weight on the device, so it takes no --offload-group-size",
    ),
    Contract(
        "load_format",
        lambda c: c.load_config.load_format == "auto",
        "finds the checkpoint's weight files itself, so it takes only --load-format auto",
    ),
    Contract(
        "dtype",
        lambda c: not c.model_config or c.model_config.dtype == torch.bfloat16,
        "uses bfloat16 activations",
    ),
    Contract(
        "cache_dtype",
        lambda c: not c.is_mm_encoder_only or c.cache_config.cache_dtype == "auto",
        "takes --kv-cache-dtype only for a decoder, which an encoder-only instance does not run",
    ),
    Contract(
        "cache_dtype",
        lambda c: c.cache_config.cache_dtype in CACHE_DTYPES,
        "names the engine a cache dtype only for --kv-cache-dtype auto, bfloat16, fp8 or fp8_e4m3",
    ),
    Contract(
        "kv_cache_dtype_skip_layers",
        lambda c: not c.cache_config.kv_cache_dtype_skip_layers,
        "does not support --kv-cache-dtype-skip-layers",
    ),
    # Under Model Runner V2 vLLM admits only V2's processors, which read per-request buffers that
    # vLLM allocates on a torch device; the runner's batch holds V1's on the host.
    Contract(
        "logits_processors",
        lambda c: (
            not c.model_config or not c.model_config.logits_processors or not c.use_v2_model_runner
        ),
        "serves custom logits processors only under VLLM_USE_V2_MODEL_RUNNER=0",
    ),
    # A hybrid prefix hit at a match unit finer than the block asks the runner to copy the block;
    # the block size is aligned only after this check, so every explicit unit is refused.
    Contract(
        "prefix_match_unit",
        lambda c: (
            c.cache_config.prefix_match_unit is None
            or c.cache_config.mamba_cache_mode != "align"
            or not c.model_config
            or not c.model_config.is_hybrid
        ),
        "copies no cache blocks, so hybrid prefix caching takes no --prefix-match-unit",
    ),
)


QUANTIZATION: Final = (
    "quantizes a BF16 checkpoint at load only with --quantization fp8_per_tensor: E4M3 weights "
    "under one scale per tensor, which the projections restore to BF16"
)


def quantization(config: ModelConfig, scope: str = "") -> Quantization | None:
    """The quantization vLLM's `--quantization` and `--quantization-config` ask a load of
    `config`'s BF16 checkpoint for, or none to load the checkpoint's own weights; refuses what the
    engine does not apply, naming the option within `scope`."""
    from vllm.config.quantization import ONLINE_QUANT_SHORTHAND_NAMES, resolve_quantization_config
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticChannelSym,
        kFp8StaticTensorSym,
    )

    if config.model_arch_config.quantization_config is not None:
        # vLLM itself refuses a --quantization other than the checkpoint's own method.
        if config.quantization_config is not None:
            raise Refused(
                f"{scope}quantization_config",
                "quantizes no layer a quantized checkpoint leaves unquantized",
            )
        return None
    if config.quantization is None:
        return None
    if config.quantization not in ONLINE_QUANT_SHORTHAND_NAMES:
        raise Refused(f"{scope}quantization", QUANTIZATION)
    settings = resolve_quantization_config(config.quantization, config.quantization_config)
    if settings is not None and settings.ignore:
        raise Refused(f"{scope}quantization_config.ignore", "quantizes every projection at load")
    if settings is not None and settings.targets is not None:
        raise Refused(f"{scope}quantization_config.targets", "quantizes every projection at load")
    weight = None if settings is None or settings.linear is None else settings.linear.weight
    if weight == kFp8StaticChannelSym:
        # vLLM serves per-channel FP8 only with activations quantized per token (no BF16 inputs).
        raise Refused(
            f"{scope}quantization",
            (
                "keeps activations in BF16, which vLLM's fp8_per_channel quantizes per token; "
                "use --quantization fp8_per_tensor"
            ),
        )
    if settings is None or settings.linear is None or weight != kFp8StaticTensorSym:
        raise Refused(f"{scope}quantization", QUANTIZATION)
    # vLLM picks each online method's activation quantization itself; an override asks for FP8 ones.
    if settings.linear.activation is not None:
        raise Refused(
            f"{scope}quantization_config.linear.activation",
            "takes no activation quantization; the projections take BF16 activations",
        )
    if config.is_moe and settings.moe is not None:
        raise Refused(f"{scope}quantization", "quantizes no routed experts at load")
    return "fp8_per_tensor"


ROLLBACK: Final = (
    "speculative decoding requires an attention-cache rollback path; recurrent-state rollback "
    "is unsupported"
)


def recurrent(model: ModelConfig) -> bool:
    """Whether `model` keeps recurrent state the speculative path cannot restore."""
    return model.is_hybrid or model.hf_text_config.model_type in ("mamba", "mamba2", "bamba")


class Method(StrEnum):
    """A speculative method the plugin serves, under its vLLM name."""

    NGRAM = "ngram"
    SUFFIX = "suffix"
    MODEL = "draft_model"

    @classmethod
    def parse(cls, name: str | None) -> Method:
        """The method `name` names, refused unless the plugin serves it."""
        try:
            return cls(name)
        except ValueError:
            raise Refused(
                "speculative_config.method",
                "supports only the ngram, suffix and draft_model speculative methods",
            ) from None


@dataclass(frozen=True, slots=True)
class Draft:
    """A draft model beside its target: checkpoint, placement, cache budget and context."""

    model: ModelConfig
    parallel: ParallelConfig
    # By default the draft model loads on the target's chips.
    placement: Placement | None
    download_dir: str | None
    # The engine's dtype name; `None` keeps the engine's.
    cache_dtype: str | None
    # The target's context length, to which drafting extends a request.
    max_model_len: int
    # Disjoint draft cache fraction; a colocated draft uses the target's resolved block budget.
    memory_utilization: float
    # Under parallel drafting, the token the draft model reads at each draft position after the
    # first; `None` drafts each position from the draft before it.
    mask: int | None

    @classmethod
    def parse(cls, config: VllmConfig, settings: SpeculativeConfig, section: Section) -> Draft:
        """The draft model of `config`'s speculative `settings`, whose load config and cache dtype
        default to the target's; refuses a setting the drafter would not honor, naming its
        option."""
        # This proposer rewrites attention blocks after rejection; it does not manage recurrent
        # state snapshots. Refuse before the engine reads the draft checkpoint.
        if recurrent(settings.draft_model_config):
            raise Refused("speculative_config.model", ROLLBACK)
        if settings.draft_sample_method != "greedy":
            raise Refused(
                "speculative_config.draft_sample_method",
                "speculative_config.draft_sample_method requires greedy drafting",
            )
        if settings.use_heterogeneous_vocab:
            raise Refused(
                "speculative_config.use_heterogeneous_vocab",
                "takes no use_heterogeneous_vocab; a draft model needs the target vocabulary",
            )
        # vLLM's model loader imports the platform, which imports this module.
        from vllm.model_executor.model_loader.utils import get_draft_load_config

        load = get_draft_load_config(config)
        if load.load_format != "auto":
            raise Refused(
                "speculative_config.draft_load_config",
                "speculative_config.draft_load_config requires load_format auto",
            )
        dtype = settings.kv_cache_dtype or config.cache_config.cache_dtype
        if dtype not in CACHE_DTYPES:
            raise Refused(
                "speculative_config.kv_cache_dtype",
                "names the engine a draft cache dtype only for auto, bfloat16, fp8 or fp8_e4m3",
            )
        if quantization(settings.draft_model_config, "speculative_config.") is not None:
            raise Refused("speculative_config.quantization", "quantizes no draft model at load")
        mask = None
        if settings.parallel_drafting:
            # The engine reads no token ID, so one past the vocabulary would read other memory.
            from furiosa_opt_engine.speculative import resolve_mask_token

            vocabulary = settings.draft_model_config.get_vocab_size()
            try:
                config_dict = settings.draft_model_config.hf_config.to_dict()
                mask = resolve_mask_token(config_dict, vocabulary)
                reason = "the config names none"
            except ValueError as error:
                reason = str(error)
            if mask is None:
                raise Refused(
                    "speculative_config.parallel_drafting",
                    "requires a draft config whose mask token (dflash_config.mask_token_id, "
                    "mask_token_id, dspark_noise_token_id, pard_token or ptd_token_id) lies in "
                    f"the draft vocabulary of {vocabulary} tokens: {reason}",
                )
        # The engine loads once vLLM checks a configuration, not when vLLM imports the platform.
        import furiosa_opt_engine as engine

        cache_dtype = CACHE_DTYPES[dtype]
        loads: DecoderOptions = {"chips": settings.draft_parallel_config.tensor_parallel_size}
        if cache_dtype is not None:
            loads["kv_cache"] = cache_dtype
        if envs.VLLM_BATCH_INVARIANT:
            loads["batch_invariant"] = True
        verify_checkpoint(
            settings.draft_model_config,
            load,
            "speculative_config.model",
            lambda ckpt: engine.Decoder(ckpt, **loads),
        )
        return cls(
            settings.draft_model_config,
            settings.draft_parallel_config,
            section.draft_placement,
            load.download_dir,
            cache_dtype,
            config.model_config.max_model_len,
            config.cache_config.gpu_memory_utilization,
            mask,
        )


def decoder_options(config: VllmConfig) -> DecoderOptions:
    """Keyword options for `engine.Decoder` from `config`: chips, cache dtype, batch invariance,
    the base architecture when vLLM pools the hidden rows of a causal model, LoRA adapters, and
    the quantization vLLM asks of a BF16 checkpoint."""
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES
    from vllm import envs
    from vllm.model_executor.models import ModelRegistry

    model = config.model_config
    quantization_config = getattr(model.hf_text_config, "quantization_config", None) or {}
    if (
        model.hf_text_config.model_type == "llama"
        and quantization_config.get("format") == "naive-quantized"
        and config.cache_config.enable_prefix_caching
    ):
        raise Refused(
            "enable_prefix_caching",
            "requires --no-enable-prefix-caching for Llama 3.1 FP8 dynamic",
        )
    loads: DecoderOptions = {"chips": config.parallel_config.tensor_parallel_size}
    if (dtype := CACHE_DTYPES[config.cache_config.cache_dtype]) is not None:
        loads["kv_cache"] = dtype
    if envs.VLLM_BATCH_INVARIANT:
        loads["batch_invariant"] = True
    if model.convert_type == "embed" and not ModelRegistry.is_pooling_model(
        model.architectures, model
    ):
        base = MODEL_MAPPING_NAMES.get(model.hf_text_config.model_type)
        if base is None:
            raise Refused(
                "convert", f"finds no base model of {model.hf_text_config.model_type} to embed"
            )
        loads["architecture"] = base
    if config.lora_config is not None:
        loads["adapters"] = True
    if (quantized := quantization(model)) is not None:
        loads["quantization"] = quantized
    return loads


def encoder_options(config: VllmConfig) -> EncoderOptions:
    """Keyword options for `engine.Encoder` on vLLM's encoder-only cache producer."""
    if config.parallel_config.tensor_parallel_size != 1:
        raise Refused(
            "tensor_parallel_size",
            "loads the encoder-only model on one chip, which requires tensor_parallel_size=1",
        )
    if quantization(config.model_config) is not None:
        raise Refused("quantization", "quantizes no media encoder at load")
    return {"chips": 1}


def verify_checkpoint(
    model: ModelConfig,
    load: LoadConfig,
    option: str,
    build: Callable[[engine.Checkpoint], object],
) -> None:
    """Refuse under `option` the checkpoint of `model`, where `load` finds it, if `build` cannot
    construct a stateless engine model from it. The config alone decides first, so a refused
    checkpoint downloads no weight."""
    from furiosa_opt_vllm import checkpoint

    try:
        _ = build(checkpoint.configured(model, load.download_dir))
        _ = build(checkpoint.located(model, load.download_dir).mapped())
    except (NotImplementedError, ValueError) as error:
        raise Refused(option, str(error)) from None


def adapters(config: VllmConfig) -> None:
    """Refuse LoRA settings past the adapter terms the engine compiles: a rank above theirs, or
    more adapters in a batch than a call runs."""
    lora = config.lora_config
    if lora is None:
        return
    # The engine loads once vLLM checks a configuration, not when vLLM imports the platform.
    import furiosa_opt_engine as engine

    spec = engine.decoder.AdapterSpec
    if lora.max_lora_rank > spec.RANK:
        raise Refused("max_lora_rank", f"supports max_lora_rank up to {spec.RANK}")
    if lora.max_loras > spec.SLOTS:
        raise Refused("max_loras", f"supports max_loras up to {spec.SLOTS}")


# vLLM's ngram or suffix proposer, or a draft model.
Speculative: TypeAlias = Literal[Method.NGRAM, Method.SUFFIX] | Draft


def speculative(config: VllmConfig, section: Section) -> Speculative | None:
    """The speculative method `config` asks for, with the settings it drafts with, or `None`
    without speculation; refuses a setting the plugin would not honor, naming its option."""
    settings = config.speculative_config
    if settings is None:
        if section.draft_placement is not None:
            raise Refused(
                "additional_config.furiosa.draft_placement",
                "requires speculative_config.method=draft_model",
            )
        return None
    method = Method.parse(settings.method)
    if section.draft_placement is not None and method != Method.MODEL:
        raise Refused(
            "additional_config.furiosa.draft_placement",
            "requires speculative_config.method=draft_model",
        )
    if settings.rejection_sample_method != "standard":
        raise Refused(
            "speculative_config.rejection_sample_method",
            "requires speculative_config.rejection_sample_method=standard",
        )
    if config.model_config and recurrent(config.model_config):
        raise Refused("speculative_config", ROLLBACK)
    match method:
        case Method.NGRAM:
            return method
        case Method.SUFFIX:
            # vLLM's suffix proposer drafts its configured count, which the schedule would shrink.
            if settings.uses_dynamic_speculative_decoding():
                raise Refused(
                    "speculative_config.num_speculative_tokens_per_batch_size",
                    "takes no num_speculative_tokens_per_batch_size for suffix decoding",
                )
            return method
        case Method.MODEL:
            return Draft.parse(config, settings, section)
        case _:
            assert_never(method)


# Imported here, not with the samplers, so a request's check imports no proposer.
def _common_sampling_options(
    params: SamplingParams, *, metadata: Mapping[str, object] | None = None
) -> bool:
    """Whether `params` avoid logprobs and logit changes neither host sampler can implement."""
    return (
        params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and (not params.extra_args or params.extra_args == metadata)
    )


def sampled(params: SamplingParams) -> bool:
    """Whether `params` ask only for the supported temperature/top-k/top-p sampler, repetition
    penalty, minimum tokens and seed, without logprobs or other logit changes."""
    # Omni copies a speech request's seed into its stage metadata. The talker already reads
    # SamplingParams.seed; admit only that same seed, without allowing any extra logit controls.
    metadata = {"tts_local_seed": params.seed} if params.seed is not None else None
    return _common_sampling_options(params, metadata=metadata) and params.min_p == 0


def greedy(params: SamplingParams) -> bool:
    """Whether `params` ask for the greedy token alone, which an engine call selects."""
    from vllm.sampling_params import SamplingType

    return (
        params.sampling_type == SamplingType.GREEDY
        and _common_sampling_options(params)
        and params.repetition_penalty == 1
        and params.min_tokens == 0
    )
