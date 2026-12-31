"""What the plugin serves of vLLM's options and requests, the requirement each refusal names, and
the options a decoder loads with.

- `Section` parses the plugin's own options from vLLM's `additional_config`.
- A `Contract` table holds what each vLLM option must be; `refuse_unserved` applies the tables.
- `options` builds the keyword options of the engine root that serves a checkpoint, and `verify`
  loads its config alone, so that a refusal reaches the user before the engine core starts.
- `offloading_transfer` turns `--kv-offloading-size` into the plugin's KV connector.
- `validate_request` admits token IDs decoded greedily, which `greedy` recognizes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Generic,
    Required,
    Self,
    TypeAlias,
    TypedDict,
    TypeVar,
)

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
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
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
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
    def check(self) -> Self:
        """The engine's placement decides which chips and PEs place a model."""
        try:
            _ = self.engine()
        except (ValueError, OverflowError) as error:
            raise PydanticCustomError("placement", "{reason}", {"reason": str(error)}) from None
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
        """The section of `config`'s `additional_config`, refused if malformed or if it places a
        draft model `config` does not name."""
        option, settings = "additional_config.furiosa", config.additional_config
        try:
            section = cls.model_validate(
                settings.get("furiosa", {}) if isinstance(settings, dict) else settings
            )
        except ValidationError as error:
            raise Refused(
                option,
                "; ".join(
                    ".".join(map(str, (option, *detail["loc"]))) + f": {detail['msg']}"
                    for detail in error.errors()
                ),
            ) from None
        speculation = config.speculative_config
        if section.draft_placement is not None and (
            speculation is None or speculation.method != "draft_model"
        ):
            raise Refused(
                "additional_config.furiosa.draft_placement",
                "requires speculative_config.method=draft_model",
            )
        return section


Subject = TypeVar("Subject")

# vLLM's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[str, str | None]] = {
    "auto": None,
    "bfloat16": "bfloat16",
    "fp8": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
}

# The projections the engine adds an adapter's updates to, in BF16, and the packed projections
# vLLM names instead of some of them.
PROJECTIONS: Final = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
PACKED: Final[Mapping[str, tuple[str, ...]]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}

# The model types that keep recurrent state in vLLM's Mamba caches.
RECURRENT: Final = ("mamba", "mamba2", "bamba")

ROLLBACK: Final = (
    "speculative decoding requires an attention-cache rollback path; recurrent-state rollback "
    "is unsupported"
)

QUANTIZATION: Final = (
    "quantizes a BF16 checkpoint at load only with --quantization fp8_per_tensor: E4M3 weights "
    "under one scale per tensor, which the projections restore to BF16"
)


@dataclass(frozen=True, slots=True)
class Contract(Generic[Subject]):
    """An option the plugin serves only where `accepts` holds, and what a refusal says it does."""

    option: str
    accepts: Callable[[Subject], bool]
    requirement: str


def refuse(contracts: tuple[Contract[Subject], ...], subject: Subject, reason: str = "") -> None:
    """Refuse `subject` by the first of `contracts` it breaks, for `reason` past the requirement."""
    for contract in contracts:
        if not contract.accepts(subject):
            raise Refused(contract.option, contract.requirement + reason)


LORA: Final[tuple[Contract[LoRAConfig], ...]] = (
    Contract(
        "lora_target_modules",
        lambda c: (
            c.target_modules is None
            or {name for target in c.target_modules for name in PACKED.get(target, (target,))}
            >= PROJECTIONS
        ),
        "applies LoRA to every attention and MLP projection together",
    ),
    Contract(
        "lora_dtype",
        lambda c: c.lora_dtype in ("auto", "bfloat16", torch.bfloat16),
        "keeps LoRA weights in bfloat16",
    ),
    *(
        Contract(option, lambda c, option=option: not getattr(c, option), requirement)
        for option, requirement in (
            ("fully_sharded_loras", "shards no LoRA computation"),
            ("default_mm_loras", "applies no LoRA per modality"),
            (
                "enable_tower_connector_lora",
                "applies no LoRA to vision towers or connectors",
            ),
            ("enable_mixed_moe_lora_format", "applies no LoRA to experts"),
            ("enable_moe_shared_loras", "applies no LoRA to experts"),
        )
    ),
    Contract(
        "max_lora_cls_labels",
        lambda c: c.max_lora_cls_labels is None,
        "applies no LoRA to classification heads",
    ),
)

SERVED: Final[tuple[Contract[VllmConfig], ...]] = (
    Contract(
        "data_parallel_size",
        lambda c: (
            c.parallel_config.data_parallel_size == 1
            or not (c.model_config and c.model_config.is_moe)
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
        "enable_return_routed_experts",
        lambda c: not c.aux_output_config.enable_return_routed_experts,
        "returns no routed experts",
    ),
    # A consumer needs the checkpoint's language model, which the engine does not serve; of vLLM's
    # connectors, the example one saves a producer's host rows as they are.
    Contract(
        "ec_transfer_config",
        lambda c: (
            not (t := c.ec_transfer_config)
            or (t.is_encode_only and t.ec_connector == "ECExampleConnector")
        ),
        "serves an encoder cache connector only as an encoder-only ECExampleConnector producer",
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
            not (c.model_config and c.model_config.logits_processors) or not c.use_v2_model_runner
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
            or not (c.model_config and c.model_config.is_hybrid)
        ),
        "copies no cache blocks, so hybrid prefix caching takes no --prefix-match-unit",
    ),
    Contract(
        "enable_prefix_caching",
        lambda c: (
            not (c.model_config and c.cache_config.enable_prefix_caching)
            or (text := c.model_config.hf_text_config.to_dict())["model_type"] != "llama"
            or (text.get("quantization_config") or {}).get("format") != "naive-quantized"
        ),
        "requires --no-enable-prefix-caching for Llama 3.1 FP8 dynamic",
    ),
    Contract(
        "VLLM_SSM_CONV_STATE_LAYOUT",
        lambda c: (
            not (m := c.model_config)
            or m.hf_text_config.model_type not in ("mamba2", "bamba")
            or envs.VLLM_SSM_CONV_STATE_LAYOUT != "DS"
        ),
        "reads recurrent state only in the SD convolution layout",
    ),
    *(
        Contract(
            option,
            lambda c, option=option: (
                not (m := c.model_config)
                or m.hf_text_config.model_type not in RECURRENT
                or getattr(c.cache_config, option) in ("auto", "float32")
            ),
            "keeps recurrent state in float32",
        )
        for option in ("mamba_cache_dtype", "mamba_ssm_cache_dtype")
    ),
)

SPECULATION: Final[tuple[Contract[SpeculativeConfig], ...]] = (
    Contract(
        "speculative_config.rejection_sample_method",
        lambda s: s.rejection_sample_method == "standard",
        "requires speculative_config.rejection_sample_method=standard",
    ),
    Contract("speculative_config", lambda s: not recurrent(s.target_model_config), ROLLBACK),
    # vLLM's suffix proposer drafts its configured count, which the schedule would shrink.
    Contract(
        "speculative_config.num_speculative_tokens_per_batch_size",
        lambda s: s.method != "suffix" or not s.uses_dynamic_speculative_decoding(),
        "takes no num_speculative_tokens_per_batch_size for suffix decoding",
    ),
)

# What a draft model beside the target asks past `SPECULATION`; a setting left unset is the
# target's, which `SERVED` admits.
DRAFT_MODEL: Final[tuple[Contract[SpeculativeConfig], ...]] = (
    Contract("speculative_config.model", lambda s: not recurrent(s.draft_model_config), ROLLBACK),
    Contract(
        "speculative_config.draft_sample_method",
        lambda s: s.draft_sample_method == "greedy",
        "speculative_config.draft_sample_method requires greedy drafting",
    ),
    Contract(
        "speculative_config.use_heterogeneous_vocab",
        lambda s: not s.use_heterogeneous_vocab,
        "takes no use_heterogeneous_vocab; a draft model needs the target vocabulary",
    ),
    Contract(
        "speculative_config.draft_load_config",
        lambda s: s.draft_load_config is None or s.draft_load_config.load_format == "auto",
        "speculative_config.draft_load_config requires load_format auto",
    ),
    Contract(
        "speculative_config.kv_cache_dtype",
        lambda s: not s.kv_cache_dtype or s.kv_cache_dtype in CACHE_DTYPES,
        "names the engine a draft cache dtype only for auto, bfloat16, fp8 or fp8_e4m3",
    ),
    Contract(
        "speculative_config.quantization",
        lambda s: (
            checkpoint.online_quantization(s.draft_model_config, "speculative_config.") is None
        ),
        "quantizes no draft model at load",
    ),
)

# An encoder-only instance runs no decoder, which each of these configures.
ENCODER_ONLY: Final[tuple[Contract[VllmConfig], ...]] = (
    Contract("enable_lora", lambda c: c.lora_config is None, "applies LoRA only to a decoder"),
    Contract(
        "VLLM_BATCH_INVARIANT",
        lambda _: not envs.VLLM_BATCH_INVARIANT,
        "serves VLLM_BATCH_INVARIANT=1 only for a decoder",
    ),
    Contract(
        "speculative_config",
        lambda c: c.speculative_config is None,
        "runs speculative decoding only for a decoder",
    ),
    Contract(
        "cache_dtype",
        lambda c: c.cache_config.cache_dtype == "auto",
        "takes --kv-cache-dtype only for a decoder",
    ),
)

# The KV connector `--kv-offloading-size` selects, by the class and module vLLM's factory loads.
CONNECTOR: Final = "RNGDOffloadingConnector"
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.decoder.cache.offload"
# The KV connector of a disaggregated prefill, which `--kv-transfer-config` names.
PREFILL: Final = "RNGDTransferConnector"
PREFILL_MODULE: Final = "furiosa_opt_vllm.kvlink"


def transferring(config: VllmConfig) -> bool:
    """Whether `config` moves prefilled prompts through `PREFILL`."""
    transfer = config.kv_transfer_config
    return transfer is not None and (transfer.kv_connector, transfer.kv_connector_module_path) == (
        PREFILL,
        PREFILL_MODULE,
    )


CONNECTORS: Final[tuple[Contract[VllmConfig], ...]] = (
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
        lambda c: not (t := c.kv_transfer_config) or t.kv_connector != "OffloadingConnector",
        f"offloads through {CONNECTOR}, which --kv-offloading-size selects: vLLM's "
        + "OffloadingConnector copies through CUDA streams",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: (
            not (t := c.kv_transfer_config)
            or (t.kv_connector, t.kv_connector_module_path) == (CONNECTOR, CONNECTOR_MODULE)
            or transferring(c)
        ),
        f"serves no KV connector but {CONNECTOR}, which --kv-offloading-size selects, and "
        + f"{PREFILL} of {PREFILL_MODULE}, a disaggregated prefill's consumer",
    ),
)

# What a disaggregated prefill through `PREFILL` asks of the instance.
DISAGGREGATED: Final[tuple[Contract[VllmConfig], ...]] = (
    # The instance receives prompts a GPU prefilled, hands the ones it prefilled to a GPU, or both.
    Contract(
        "kv_role",
        lambda c: (
            (t := c.kv_transfer_config) is not None
            and t.kv_role in ("kv_consumer", "kv_producer", "kv_both")
        ),
        f"moves prompts through {PREFILL} as kv_consumer, kv_producer or kv_both",
    ),
    # A producer writes into the cache storage of one chip, which one worker exports.
    Contract(
        "tensor_parallel_size",
        lambda c: c.parallel_config.tensor_parallel_size == 1,
        "receives prefilled prompts at tensor_parallel_size=1: a producer fills one chip's cache",
    ),
    Contract(
        "pipeline_parallel_size",
        lambda c: c.parallel_config.pipeline_parallel_size == 1,
        "receives prefilled prompts at pipeline_parallel_size=1: one worker exports the cache",
    ),
    Contract(
        "data_parallel_size",
        lambda c: c.parallel_config.data_parallel_size == 1,
        "receives prefilled prompts at data_parallel_size=1: one worker exports the cache",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: (
            not (m := c.model_config)
            or (m.runner_type == "generate" and not (m.has_inner_state or m.is_encoder_decoder))
        ),
        "receives the attention cache of a decoder, not recurrent state or encoder memory",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: not c.is_mm_encoder_only,
        "receives the attention cache of a decoder, which an encoder-only instance does not run",
    ),
    # Sleep mode frees the cache storage whose export the NIC holds.
    Contract(
        "enable_sleep_mode",
        lambda c: not (c.model_config and c.model_config.enable_sleep_mode),
        "receives prefilled prompts without sleep mode, which frees the cache a producer fills",
    ),
)

# What offloading through `CONNECTOR` asks of its transfer config, whose `kv_connector_extra_config`
# keys are read as vLLM's offloading reads them.
TRANSFER: Final[tuple[Contract[KVTransferConfig], ...]] = (
    Contract(
        "kv_connector_extra_config",
        lambda t: (
            t.kv_connector_extra_config.get("spec_name", "CPUOffloadingSpec") == "CPUOffloadingSpec"
            and "spec_module_path" not in t.kv_connector_extra_config
        ),
        "keeps offloaded blocks in host memory by vLLM's CPUOffloadingSpec, so it takes no other "
        + "spec_name or spec_module_path",
    ),
    Contract(
        "kv_connector_extra_config",
        lambda t: not t.kv_connector_extra_config.get("canonical_layout"),
        "keeps offloaded blocks in the device's order, so it takes no canonical_layout",
    ),
    # A failed copy poisons the blocks and host rows it touched, so no request reruns on them.
    Contract(
        "kv_load_failure_policy",
        lambda t: t.kv_load_failure_policy == "fail",
        "stops the engine when an offloaded block fails to copy: kv_load_failure_policy=fail",
    ),
)

OFFLOADING: Final[tuple[Contract[VllmConfig], ...]] = (
    # vLLM's offloading scheduler ends a job once each of its ranks' workers reports it, and one
    # worker drives every chip of the replica.
    *(
        Contract(
            option,
            lambda c, option=option: getattr(c.parallel_config, option) == 1,
            f"offloads at {option}=1: vLLM awaits each rank; one worker drives all chips",
        )
        for option in ("tensor_parallel_size", "pipeline_parallel_size")
    ),
    # The worker joins vLLM's process groups as rank 0 of 1, which data parallelism renumbers.
    Contract(
        "data_parallel_size",
        lambda c: c.parallel_config.data_parallel_size == 1,
        "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
    ),
    Contract(
        "kv_offloading_size",
        lambda c: (
            not (m := c.model_config)
            or (m.runner_type == "generate" and not (m.has_inner_state or m.is_encoder_decoder))
        ),
        "offloads the attention cache of a decoder, not recurrent state or encoder memory",
    ),
    Contract(
        "kv_offloading_size",
        lambda c: not c.is_mm_encoder_only,
        "offloads the attention cache of a decoder, which an encoder-only instance does not run",
    ),
    # Sleep mode frees the cache storage and allocates new storage on waking, while the host tier
    # keeps copying the storage it was built over.
    Contract(
        "enable_sleep_mode",
        lambda c: not (c.model_config and c.model_config.enable_sleep_mode),
        "offloads the KV cache without sleep mode, which frees the cache its host tier copies",
    ),
)


def recurrent(model: ModelConfig) -> bool:
    """Whether `model` keeps recurrent state, which no speculative method can roll back."""
    return model.is_hybrid or model.hf_text_config.model_type in RECURRENT


def refuse_unserved(config: VllmConfig) -> None:
    """Refuse the first option of `config` the plugin does not serve."""
    refuse(SERVED, config)
    if config.is_mm_encoder_only:
        refuse(ENCODER_ONLY, config, ", which an encoder-only instance does not run")
    if config.lora_config is not None:
        refuse(LORA, config.lora_config)
    if (speculation := config.speculative_config) is not None:
        refuse(SPECULATION, speculation)
        if speculation.method == "draft_model":
            refuse(DRAFT_MODEL, speculation)
    refuse(CONNECTORS, config)
    if transferring(config):
        refuse(DISAGGREGATED, config)
    elif (transfer := config.kv_transfer_config) is not None:
        refuse(TRANSFER, transfer)
        refuse(OFFLOADING, config)


class Options(TypedDict, total=False):
    """Keyword options of the engine's decoder roots."""

    chips: Required[int]
    kv_cache: str | None
    architecture: str
    batch_invariant: bool
    quantization: engine.Quantization | None
    adapters: bool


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


def offloading_transfer(config: VllmConfig) -> KVTransferConfig | None:
    """The transfer config `--kv-offloading-size` asks for, as vLLM derives one for its own
    connector but naming `CONNECTOR`, or none without that size or for another connector."""
    # The platform imports this module while vLLM's config package still loads.
    from vllm.config import KVTransferConfig

    size = config.cache_config.kv_offloading_size
    backend = config.cache_config.kv_offloading_backend
    if transferring(config) and size is not None:
        raise Refused(
            "kv_offloading_size",
            f"receives prefilled prompts through {PREFILL} without --kv-offloading-size: one "
            + "connector serves the cache",
        )
    if size is None or backend != "native" or envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
        return None
    transfer = config.kv_transfer_config or KVTransferConfig()
    return replace(
        transfer,
        kv_connector=CONNECTOR,
        kv_connector_module_path=CONNECTOR_MODULE,
        kv_role="kv_both",
        kv_connector_extra_config={
            **transfer.kv_connector_extra_config,
            "cpu_bytes_to_use": size * (1 << 30),
        },
    )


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
        # A producer's transfer parameters say where a prompt's cache comes from, not how its
        # tokens are chosen.
        and not (params.extra_args or {}).keys() - {"kv_transfer_params"}
    )


def validate_request(inputs: EngineInput, params: SamplingParams | PoolingParams) -> None:
    """Refuse a request before the engine core schedules it when the plugin does not serve it."""
    from vllm.sampling_params import SamplingParams

    if isinstance(params, SamplingParams) and not greedy(params):
        raise Refused(
            "sampling_params", "serves only greedy decoding, without logprobs or logit changes"
        )
    if inputs["type"] == "embeds":
        raise Refused("prompt_embeds", "takes token IDs, not prompt embeddings")
