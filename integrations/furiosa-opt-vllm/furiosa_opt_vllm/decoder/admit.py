"""The vLLM options the plugin serves, each with the requirement the platform's refusal names.

- `Section` is the plugin's part of vLLM's `additional_config`: the options under its `furiosa` key.
- `CONTRACTS` checks one option each, after `offload` makes `--kv-offloading-size` select the
  plugin's KV connector, `CONNECTOR`.
- `speculative` parses vLLM's speculative config into the method the plugin drafts with and its
  settings; the platform and the runner, which run in different processes, both parse it.
- `options` builds the keyword options of the engine's decoder roots from vLLM's config, and
  `quantization` the one a load gives a BF16 checkpoint, so the engine alone decides which chips,
  cache dtypes, models and LoRA adapters load.
- `verify` refuses a checkpoint the engine cannot load, or LoRA settings past the adapter terms it
  compiles, before the engine core starts, whose startup error vLLM reports without its reason.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Literal,
    TypeAlias,
    TypedDict,
    TypeVar,
    assert_never,
    cast,
)

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError
from vllm import envs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint

if TYPE_CHECKING:
    from vllm.config import (
        KVTransferConfig,
        LoRAConfig,
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
    )
    from vllm.sampling_params import SamplingParams

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]

# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]


class Placement(BaseModel):
    """Physical chips, in rank order, and the half-open range `pes` of the PEs used on each."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chips: tuple[Index, ...]
    pes: tuple[Index, Index]

    @model_validator(mode="after")
    def placed(self) -> Placement:
        """The engine's placement decides which chips and PEs place a model."""
        try:
            _ = self.engine()
        except (ValueError, OverflowError) as error:
            raise PydanticCustomError("placement", str(error)) from None
        return self

    def engine(self) -> engine.Placement:
        """These chips and PEs as the engine's placement."""
        return engine.Placement(list(self.chips), range(*self.pes))


class Section(BaseModel):
    """The plugin's options, each at its default unless `additional_config["furiosa"]` sets it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    # Where the draft model loads; by default on the target's chips.
    draft_placement: Placement | None = None

    @classmethod
    def parse(cls, config: VllmConfig) -> Section:
        """The section of `config`'s `additional_config`, at its defaults without a `furiosa`
        key."""
        return Config.model_validate(config.additional_config).furiosa


class Config(BaseModel):
    """vLLM's `additional_config`, of which the plugin reads only the `furiosa` key."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    furiosa: Section = Section()


class Options(TypedDict, total=False):
    """Keyword options of the engine's decoder roots."""

    chips: int
    kv_cache: str | None
    architecture: str
    batch_invariant: bool
    quantization: engine.Quantization | None
    adapters: bool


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
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.decoder.offload"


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


def offloading(config: VllmConfig) -> KVTransferConfig | None:
    """The transfer config of `config` when it offloads through `CONNECTOR`, or none without it."""
    transfer = config.kv_transfer_config
    return None if transfer is None or transfer.kv_connector != CONNECTOR else transfer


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


# What offloading through `CONNECTOR` asks of the config and its transfer config, whose
# `kv_connector_extra_config` keys are read as vLLM's offloading reads them.
OFFLOADING: Final[tuple[tuple[str, Callable[[VllmConfig, KVTransferConfig], bool], str], ...]] = (
    (
        "kv_connector_extra_config",
        lambda _, t: (
            t.kv_connector_extra_config.get("spec_name", "CPUOffloadingSpec") == "CPUOffloadingSpec"
            and "spec_module_path" not in t.kv_connector_extra_config
        ),
        "keeps offloaded blocks in host memory by vLLM's CPUOffloadingSpec, so it takes no other "
        "spec_name or spec_module_path",
    ),
    (
        "kv_connector_extra_config",
        lambda _, t: not t.kv_connector_extra_config.get("canonical_layout"),
        "keeps offloaded blocks in the device's order, so it takes no canonical_layout",
    ),
    # A failed copy poisons the blocks and host rows it touched, so no request reruns on them.
    (
        "kv_load_failure_policy",
        lambda _, t: t.kv_load_failure_policy == "fail",
        "stops the engine when an offloaded block fails to copy: kv_load_failure_policy=fail",
    ),
    # vLLM's offloading scheduler ends a job once each of its ranks' workers reports it, and one
    # worker drives every chip of the replica.
    (
        "tensor_parallel_size",
        lambda c, _: c.parallel_config.tensor_parallel_size == 1,
        "offloads at tensor_parallel_size=1: vLLM awaits each rank; one worker drives all chips",
    ),
    (
        "pipeline_parallel_size",
        lambda c, _: c.parallel_config.pipeline_parallel_size == 1,
        "offloads at pipeline_parallel_size=1: vLLM awaits each rank; one worker drives all chips",
    ),
    # The worker joins vLLM's process groups as rank 0 of 1, which data parallelism renumbers.
    (
        "data_parallel_size",
        lambda c, _: c.parallel_config.data_parallel_size == 1,
        "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
    ),
    (
        "kv_offloading_size",
        lambda c, _: engine_cache(c.model_config),
        "offloads the attention cache of a decoder, not recurrent state or encoder memory",
    ),
    (
        "kv_offloading_size",
        lambda c, _: not c.is_mm_encoder_only,
        "offloads the attention cache of a decoder, which an encoder-only instance does not run",
    ),
    # Sleep mode frees the cache storage and allocates new storage on waking, while the host tier
    # keeps copying the storage it was built over.
    (
        "enable_sleep_mode",
        lambda c, _: not (c.model_config and c.model_config.enable_sleep_mode),
        "offloads the KV cache without sleep mode, which frees the cache its host tier copies",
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
    *(
        Contract(
            option,
            lambda c, option=option: getattr(c.parallel_config, option) == 1,
            f"requires {option}=1",
        )
        for option in (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
            "nnodes",
        )
    ),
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
    *(
        Contract(
            option,
            lambda c, accepts=accepts: (t := offloading(c)) is None or accepts(c, t),
            requirement,
        )
        for option, accepts, requirement in OFFLOADING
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


def quantization(config: ModelConfig, scope: str = "") -> engine.Quantization | None:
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
    return engine.Quantization.FP8_PER_TENSOR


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


def resolve_mask_token(config: Mapping[str, object], vocabulary: int) -> int | None:
    """The mask token a parallel draft model's config names, read as vLLM's proposer reads it:
    `dflash_config.mask_token_id` if present, a set `mask_token_id`, else the first present of
    `dspark_noise_token_id`, `pard_token` and `ptd_token_id`; none if that names none, and refused
    unless in `vocabulary`."""
    dflash = config.get("dflash_config")
    if isinstance(dflash, Mapping) and "mask_token_id" in dflash:
        token = cast("Mapping[str, object]", dflash)["mask_token_id"]
    elif config.get("mask_token_id") is not None:
        token = config["mask_token_id"]
    else:
        names = ("dspark_noise_token_id", "pard_token", "ptd_token_id")
        token = next((config[name] for name in names if name in config), None)
    if token is None:
        return None
    # JSON's `true` is a Python int too, which names no token.
    if type(token) is not int or not 0 <= token < vocabulary:
        raise ValueError(
            f"mask token ID {token!r} must lie in the vocabulary of {vocabulary} tokens"
        )
    return token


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
        draft = cls(
            settings.draft_model_config,
            settings.draft_parallel_config,
            section.draft_placement,
            load.download_dir,
            CACHE_DTYPES[dtype],
            config.model_config.max_model_len,
            config.cache_config.gpu_memory_utilization,
            mask,
        )
        _ = checkpoint.verify(
            draft.model,
            load,
            "speculative_config.model",
            lambda stored: engine.CausalLM(stored, **draft.options),
        )
        return draft

    @property
    def options(self) -> Options:
        """Keyword options of the draft model's engine root."""
        return shared(self.parallel, self.cache_dtype)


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


def greedy(params: SamplingParams) -> bool:
    """Whether a request takes the unmodified greedy tokens a decoder call returns, whose calls
    return no scores."""
    from vllm.sampling_params import SamplingType

    return (
        params.sampling_type == SamplingType.GREEDY
        and params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and params.min_tokens == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and not params.extra_args
    )
